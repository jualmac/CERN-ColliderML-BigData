"""Distributed Spark SQL ETL (Catalyst / Tungsten, zero Python UDFs)."""

from __future__ import annotations

import shutil
from itertools import chain
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from cern_colliderml_bigdata.common.config import PipelineConfig, effective_total_cpus
from cern_colliderml_bigdata.common.constants import (
    EVENT_COL,
    FEATURE_COLS,
    LABEL_COL,
    NUM_CLASSES,
    PARTICLE_INPUT_COLS,
    PDG_TO_LABEL,
    PI,
    SPLIT_BOUNDS,
    SPLIT_COL,
    SPLIT_NAMES,
    TRACK_INPUT_COLS,
)
from cern_colliderml_bigdata.common.paths import split_dir


def transform_tables(tracks_df: DataFrame, particles_df: DataFrame) -> DataFrame:
    """Explode, join, clean, engineer 9 float32 features, map label, and assign split."""
    pdg_keys = list(PDG_TO_LABEL.keys())

    # Stream-explode tracks via posexplode instead of arrays_zip to avoid
    # materializing large per-event struct arrays (including nested hit_ids) on heap.
    t_idx = F.col("_tpos") + F.lit(1)
    tracks_exp = tracks_df.select(
        F.col(EVENT_COL),
        F.posexplode("majority_particle_id").alias("_tpos", "majority_particle_id"),
        F.col("d0").alias("_d0"),
        F.col("z0").alias("_z0"),
        F.col("phi").alias("_phi"),
        F.col("theta").alias("_theta"),
        F.col("qop").alias("_qop"),
        F.col("hit_ids").alias("_hit_ids"),
    ).select(
        F.col(EVENT_COL),
        F.col("majority_particle_id"),
        F.try_element_at(F.col("_d0"), t_idx).alias("d0"),
        F.try_element_at(F.col("_z0"), t_idx).alias("z0"),
        F.try_element_at(F.col("_phi"), t_idx).alias("phi"),
        F.try_element_at(F.col("_theta"), t_idx).alias("theta"),
        F.try_element_at(F.col("_qop"), t_idx).alias("qop"),
        F.size(F.try_element_at(F.col("_hit_ids"), t_idx)).cast("float").alias("n_hits"),
    )

    # Stream-explode particles on primitive pdg_id and filter to target species
    # before indexing DecimalType(20,0) particle_id, avoiding 180k-element arrays_zip
    # allocations per PU200 event.
    p_idx = F.col("_ppos") + F.lit(1)
    particles_exp = (
        particles_df.select(
            F.col(EVENT_COL).alias("p_event_id"),
            F.col("particle_id").alias("_pids"),
            F.posexplode("pdg_id").alias("_ppos", "pdg_id"),
        )
        .filter(F.col("pdg_id").isin(pdg_keys))
        .select(
            F.col("p_event_id"),
            F.try_element_at(F.col("_pids"), p_idx).alias("particle_id"),
            F.col("pdg_id"),
        )
    )

    # Join on native types (uint64 -> DecimalType(20,0)) without casting to signed long.
    joined = tracks_exp.join(
        particles_exp,
        (tracks_exp[EVENT_COL] == particles_exp["p_event_id"])
        & (tracks_exp["majority_particle_id"] == particles_exp["particle_id"]),
        how="inner",
    ).drop("p_event_id", "majority_particle_id", "particle_id")

    # Step 4: numeric guards prior to reciprocal and tan(theta / 2).
    guarded = joined.filter(
        (F.col("qop") != 0.0) & (F.col("theta") > 0.0) & (F.col("theta") < F.lit(PI))
    )

    # Step 5: compute derived kinematics in double precision, store as float32.
    qop_d = F.col("qop").cast("double")
    theta_d = F.col("theta").cast("double")
    p_d = F.abs(F.lit(1.0) / qop_d)
    pt_d = p_d * F.sin(theta_d)
    eta_d = -F.log(F.tan(theta_d / F.lit(2.0)))

    featured = (
        guarded.withColumn("d0", F.col("d0").cast("float"))
        .withColumn("z0", F.col("z0").cast("float"))
        .withColumn("phi", F.col("phi").cast("float"))
        .withColumn("theta", F.col("theta").cast("float"))
        .withColumn("qop", F.col("qop").cast("float"))
        .withColumn("n_hits", F.col("n_hits").cast("float"))
        .withColumn("p", p_d.cast("float"))
        .withColumn("pt", pt_d.cast("float"))
        .withColumn("eta", eta_d.cast("float"))
    )

    # Step 6: drop rows with null, NaN, or +/-inf across all 9 features.
    finite_cond = F.lit(True)
    for col_name in FEATURE_COLS:
        col_ref = F.col(col_name)
        finite_cond = finite_cond & (
            col_ref.isNotNull() & ~F.isnan(col_ref) & (F.abs(col_ref) != F.lit(float("inf")))
        )
    cleaned = featured.filter(finite_cond)

    # Step 7: filter signed top-8 PDG codes and map deterministically to 0..7.
    pdg_keys = list(PDG_TO_LABEL.keys())
    mapping_expr = F.create_map(
        *list(chain.from_iterable((F.lit(k), F.lit(v)) for k, v in PDG_TO_LABEL.items()))
    )
    labeled = cleaned.filter(F.col("pdg_id").isin(pdg_keys)).withColumn(
        LABEL_COL, mapping_expr[F.col("pdg_id")].cast("int")
    )

    # Step 8: deterministic event-level split (event_id mod 100).
    bucket = F.pmod(F.col(EVENT_COL).cast("long"), F.lit(100))
    train_hi = SPLIT_BOUNDS["train"][1]
    val_hi = SPLIT_BOUNDS["val"][1]
    split_expr = (
        F.when(bucket < F.lit(train_hi), F.lit("train"))
        .when(bucket < F.lit(val_hi), F.lit("val"))
        .otherwise(F.lit("test"))
    )

    return labeled.withColumn(SPLIT_COL, split_expr).select(
        *FEATURE_COLS, LABEL_COL, EVENT_COL, SPLIT_COL
    )


def _target_partitions(cfg: PipelineConfig) -> int:
    return max(2, int(cfg.etl.partitions_per_core) * effective_total_cpus(cfg))


def run_etl(
    spark: SparkSession,
    cfg: PipelineConfig,
    input_files: dict[str, list[Path]],
    out_dir: Path,
) -> dict[str, Any]:
    """Read Parquet shards, run Spark SQL ETL, and write Hive-partitioned splits."""
    tracks_df = spark.read.parquet(*[str(p) for p in input_files["tracks"]]).select(
        *TRACK_INPUT_COLS
    )
    particles_df = spark.read.parquet(*[str(p) for p in input_files["particles"]]).select(
        *PARTICLE_INPUT_COLS
    )

    debug_counts: dict[str, int] = {}
    if cfg.etl.collect_stats:
        debug_counts["raw_events"] = tracks_df.count()

    processed_df = transform_tables(tracks_df, particles_df)
    if cfg.etl.collect_stats:
        debug_counts["filtered_tracks"] = processed_df.count()

    num_parts = _target_partitions(cfg)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_df.repartition(num_parts).write.mode("overwrite").partitionBy(SPLIT_COL).parquet(
        str(out_dir)
    )

    for split_name in SPLIT_NAMES:
        split_dir(out_dir, split_name).mkdir(parents=True, exist_ok=True)

    return {
        "debug_counts": debug_counts,
        "num_partitions": num_parts,
    }


def compute_stats(spark: SparkSession, out_dir: Path) -> dict[str, Any]:
    """Compute per-split row counts and 8-class counts from materialized splits."""
    rows: dict[str, int] = {name: 0 for name in SPLIT_NAMES}
    class_counts: dict[str, list[int]] = {name: [0] * NUM_CLASSES for name in SPLIT_NAMES}

    df = spark.read.parquet(str(out_dir))
    grouped = df.groupBy(SPLIT_COL, LABEL_COL).count().collect()
    for row in grouped:
        split_name = str(row[SPLIT_COL])
        label_idx = int(row[LABEL_COL])
        cnt = int(row["count"])
        if split_name in rows:
            rows[split_name] += cnt
            if 0 <= label_idx < NUM_CLASSES:
                class_counts[split_name][label_idx] = cnt

    return {"rows": rows, "class_counts": class_counts}
