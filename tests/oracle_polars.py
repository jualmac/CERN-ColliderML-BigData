"""Standalone Polars reference oracle implementing protocol §3.2 for parity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from cern_colliderml_bigdata.common.constants import (
    EVENT_COL,
    FEATURE_COLS,
    LABEL_COL,
    PARTICLE_INPUT_COLS,
    PDG_TO_LABEL,
    PI,
    SPLIT_BOUNDS,
    SPLIT_COL,
    TRACK_INPUT_COLS,
)


def run_polars_oracle(files_by_table: dict[str, list[Path]]) -> pl.DataFrame:
    """Execute the exact protocol §3.2 ETL contract in Polars."""
    tracks_raw = pl.read_parquet(
        [str(p) for p in files_by_table["tracks"]],
        columns=TRACK_INPUT_COLS,
    )
    particles_raw = pl.read_parquet(
        [str(p) for p in files_by_table["particles"]],
        columns=PARTICLE_INPUT_COLS,
    )

    track_list_cols = [c for c in TRACK_INPUT_COLS if c != EVENT_COL]
    tracks = (
        tracks_raw.explode(track_list_cols)
        .with_columns(pl.col("hit_ids").list.len().cast(pl.Float32).alias("n_hits"))
        .drop("hit_ids")
    )
    particles = particles_raw.explode(["particle_id", "pdg_id"])

    joined = tracks.join(
        particles,
        left_on=[EVENT_COL, "majority_particle_id"],
        right_on=[EVENT_COL, "particle_id"],
        how="inner",
    ).drop(["majority_particle_id"])

    guarded = joined.filter(
        (pl.col("qop") != 0.0) & (pl.col("theta") > 0.0) & (pl.col("theta") < PI)
    )

    featured = guarded.with_columns(
        pl.col("d0").cast(pl.Float32),
        pl.col("z0").cast(pl.Float32),
        pl.col("phi").cast(pl.Float32),
        pl.col("theta").cast(pl.Float32),
        pl.col("qop").cast(pl.Float32),
        pl.col("n_hits").cast(pl.Float32),
        (1.0 / pl.col("qop").cast(pl.Float64)).abs().cast(pl.Float32).alias("p"),
        (
            (1.0 / pl.col("qop").cast(pl.Float64)).abs()
            * pl.col("theta").cast(pl.Float64).sin()
        )
        .cast(pl.Float32)
        .alias("pt"),
        (-(pl.col("theta").cast(pl.Float64) / 2.0).tan().log())
        .cast(pl.Float32)
        .alias("eta"),
    )

    finite_expr = pl.all_horizontal(
        [pl.col(c).is_not_null() & pl.col(c).is_finite() for c in FEATURE_COLS]
    )
    cleaned = featured.filter(finite_expr)

    pdg_keys = list(PDG_TO_LABEL.keys())
    train_hi = SPLIT_BOUNDS["train"][1]
    val_hi = SPLIT_BOUNDS["val"][1]
    bucket = pl.col(EVENT_COL) % 100

    return (
        cleaned.filter(pl.col("pdg_id").is_in(pdg_keys))
        .with_columns(
            pl.col("pdg_id")
            .replace_strict(PDG_TO_LABEL, return_dtype=pl.Int32)
            .alias(LABEL_COL),
            pl.when(bucket < train_hi)
            .then(pl.lit("train"))
            .when(bucket < val_hi)
            .then(pl.lit("val"))
            .otherwise(pl.lit("test"))
            .alias(SPLIT_COL),
        )
        .select([*FEATURE_COLS, LABEL_COL, EVENT_COL, SPLIT_COL])
    )
