"""Distributed Ray Data ETL: explode jagged lists, inner join, feature engineering, split."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import ray
import ray.data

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

_TRACK_LIST_COLS: tuple[str, ...] = (
    "majority_particle_id",
    "d0",
    "z0",
    "phi",
    "theta",
    "qop",
    "hit_ids",
)
_PARTICLE_LIST_COLS: tuple[str, ...] = ("particle_id", "pdg_id")

_OUTPUT_SCHEMA = pa.schema(
    [(col, pa.float32()) for col in FEATURE_COLS]
    + [
        (LABEL_COL, pa.int32()),
        (EVENT_COL, pa.uint32()),
        (SPLIT_COL, pa.string()),
    ]
)

_PDG_KEYS = np.array(sorted(PDG_TO_LABEL.keys()), dtype=np.int64)
_PDG_VALS = np.array([PDG_TO_LABEL[int(k)] for k in _PDG_KEYS], dtype=np.int32)


def _validate_aligned_lists(table: pa.Table, list_cols: tuple[str, ...]) -> pa.Array:
    """Verify all list columns in `table` have equal per-row list lengths."""
    ref_col = table[list_cols[0]]
    ref_lengths = pc.list_value_length(ref_col)
    if table.num_rows == 0:
        return ref_lengths

    if pc.any(pc.is_null(ref_lengths)).as_py():
        raise ValueError(f"Null list encountered in column {list_cols[0]!r}.")

    for col in list_cols[1:]:
        lengths = pc.list_value_length(table[col])
        if pc.any(pc.is_null(lengths)).as_py():
            raise ValueError(f"Null list encountered in column {col!r}.")
        if not pc.all(pc.equal(lengths, ref_lengths)).as_py():
            raise ValueError(
                f"Mismatched list lengths between {list_cols[0]!r} and {col!r}."
            )
    return ref_lengths


def explode_tracks_batch(table: pa.Table) -> pa.Table:
    """Flatten one event-level tracks batch into one row per track."""
    _validate_aligned_lists(table, _TRACK_LIST_COLS)
    if table.num_rows == 0:
        return pa.table(
            {
                "event_id": pa.array([], type=pa.uint32()),
                "majority_particle_id": pa.array([], type=pa.uint64()),
                "d0": pa.array([], type=pa.float32()),
                "z0": pa.array([], type=pa.float32()),
                "phi": pa.array([], type=pa.float32()),
                "theta": pa.array([], type=pa.float32()),
                "qop": pa.array([], type=pa.float32()),
                "n_hits": pa.array([], type=pa.int32()),
            }
        )

    parent_idx = pc.list_parent_indices(table["majority_particle_id"])
    event_id = pc.take(table["event_id"], parent_idx)
    flat_hits = pc.list_flatten(table["hit_ids"])
    n_hits = pc.cast(pc.list_value_length(flat_hits), pa.int32())

    return pa.table(
        {
            "event_id": event_id,
            "majority_particle_id": pc.list_flatten(table["majority_particle_id"]),
            "d0": pc.list_flatten(table["d0"]),
            "z0": pc.list_flatten(table["z0"]),
            "phi": pc.list_flatten(table["phi"]),
            "theta": pc.list_flatten(table["theta"]),
            "qop": pc.list_flatten(table["qop"]),
            "n_hits": n_hits,
        }
    )


def explode_particles_batch(table: pa.Table) -> pa.Table:
    """Flatten one event-level particles batch into one row per particle."""
    _validate_aligned_lists(table, _PARTICLE_LIST_COLS)
    if table.num_rows == 0:
        return pa.table(
            {
                "event_id": pa.array([], type=pa.uint32()),
                "particle_id": pa.array([], type=pa.uint64()),
                "pdg_id": pa.array([], type=pa.int64()),
            }
        )

    parent_idx = pc.list_parent_indices(table["particle_id"])
    return pa.table(
        {
            "event_id": pc.take(table["event_id"], parent_idx),
            "particle_id": pc.list_flatten(table["particle_id"]),
            "pdg_id": pc.list_flatten(table["pdg_id"]),
        }
    )


def explode_and_filter_particles_batch(table: pa.Table) -> pa.Table:
    """Flatten particles and push down top-8 PDG filtering before the shuffle join."""
    exploded = explode_particles_batch(table)
    if exploded.num_rows == 0:
        return pa.table(
            {
                "event_id": pa.array([], type=pa.uint32()),
                "particle_id": pa.array([], type=pa.uint64()),
                "pdg_id": pa.array([], type=pa.int16()),
            }
        )

    pdg_col = exploded["pdg_id"]
    pdg_set = pc.cast(pa.array(_PDG_KEYS, type=pa.int64()), pdg_col.type)
    filtered = exploded.filter(pc.is_in(pdg_col, value_set=pdg_set))
    return pa.table(
        {
            "event_id": filtered["event_id"],
            "particle_id": filtered["particle_id"],
            "pdg_id": pc.cast(filtered["pdg_id"], pa.int16()),
        }
    )


def engineer_features_batch(table: pa.Table) -> pa.Table:
    """Apply numerical guards, compute derived features in float64 -> float32, map label, split."""
    if table.num_rows == 0:
        return _OUTPUT_SCHEMA.empty_table()

    qop_raw = table["qop"].to_numpy(zero_copy_only=False)
    theta_raw = table["theta"].to_numpy(zero_copy_only=False)
    qop64 = qop_raw.astype(np.float64)
    theta64 = theta_raw.astype(np.float64)

    # Step 4: numeric guards prior to reciprocal and tan(theta/2)
    guard = (qop64 != 0.0) & (theta64 > 0.0) & (theta64 < PI)
    if not np.any(guard):
        return _OUTPUT_SCHEMA.empty_table()

    d0 = table["d0"].to_numpy(zero_copy_only=False)[guard].astype(np.float32)
    z0 = table["z0"].to_numpy(zero_copy_only=False)[guard].astype(np.float32)
    phi = table["phi"].to_numpy(zero_copy_only=False)[guard].astype(np.float32)
    theta32 = theta_raw[guard].astype(np.float32)
    qop32 = qop_raw[guard].astype(np.float32)
    n_hits = table["n_hits"].to_numpy(zero_copy_only=False)[guard].astype(np.float32)
    pdg_id = table["pdg_id"].to_numpy(zero_copy_only=False)[guard].astype(np.int64)
    event_id = table["event_id"].to_numpy(zero_copy_only=False)[guard].astype(np.uint32)

    qop_g = qop64[guard]
    theta_g = theta64[guard]

    # Step 5: compute derived kinematics in float64, store as float32
    p64 = np.abs(1.0 / qop_g)
    pt64 = p64 * np.sin(theta_g)
    eta64 = -np.log(np.tan(theta_g / 2.0))

    p = p64.astype(np.float32)
    pt = pt64.astype(np.float32)
    eta = eta64.astype(np.float32)

    # Step 6: drop non-finite rows across all 9 features
    finite_mask = (
        np.isfinite(d0)
        & np.isfinite(z0)
        & np.isfinite(phi)
        & np.isfinite(theta32)
        & np.isfinite(qop32)
        & np.isfinite(n_hits)
        & np.isfinite(p)
        & np.isfinite(pt)
        & np.isfinite(eta)
    )

    # Step 7: keep only signed top-8 PDG species
    idx = np.searchsorted(_PDG_KEYS, pdg_id)
    in_bounds = idx < _PDG_KEYS.shape[0]
    safe_idx = np.where(in_bounds, idx, 0)
    pdg_mask = in_bounds & (_PDG_KEYS[safe_idx] == pdg_id)

    keep = finite_mask & pdg_mask
    if not np.any(keep):
        return _OUTPUT_SCHEMA.empty_table()

    labels = _PDG_VALS[safe_idx[keep]]
    ev_kept = event_id[keep]

    # Step 8: deterministic event-level split (event_id mod 100)
    bucket = ev_kept % 100
    train_hi = SPLIT_BOUNDS["train"][1]
    val_hi = SPLIT_BOUNDS["val"][1]
    split_arr = np.where(
        bucket < train_hi,
        "train",
        np.where(bucket < val_hi, "val", "test"),
    )

    arrays = {
        "d0": pa.array(d0[keep], type=pa.float32()),
        "z0": pa.array(z0[keep], type=pa.float32()),
        "phi": pa.array(phi[keep], type=pa.float32()),
        "theta": pa.array(theta32[keep], type=pa.float32()),
        "qop": pa.array(qop32[keep], type=pa.float32()),
        "n_hits": pa.array(n_hits[keep], type=pa.float32()),
        "p": pa.array(p[keep], type=pa.float32()),
        "pt": pa.array(pt[keep], type=pa.float32()),
        "eta": pa.array(eta[keep], type=pa.float32()),
        LABEL_COL: pa.array(labels, type=pa.int32()),
        EVENT_COL: pa.array(ev_kept, type=pa.uint32()),
        SPLIT_COL: pa.array(split_arr, type=pa.string()),
    }
    return pa.table(arrays, schema=_OUTPUT_SCHEMA)


def _target_partitions(cfg: PipelineConfig) -> int:
    if cfg.ray.join_partitions is not None:
        return max(2, int(cfg.ray.join_partitions))
    return max(2, int(cfg.etl.partitions_per_core) * effective_total_cpus(cfg))


def run_etl(
    cfg: PipelineConfig,
    input_files: dict[str, list[Path]],
    out_dir: Path,
) -> dict[str, Any]:
    """Execute distributed Ray Data ETL and write Hive-partitioned splits to `out_dir`."""
    num_parts = _target_partitions(cfg)
    read_concurrency = max(2, effective_total_cpus(cfg))
    tracks_paths = [str(p) for p in input_files["tracks"]]
    particles_paths = [str(p) for p in input_files["particles"]]

    # Push down top-8 PDG filtering before the shuffle join (matching Spark Catalyst)
    # unless raw pre-filter debug counts were explicitly requested.
    particle_fn = (
        explode_particles_batch
        if cfg.etl.collect_stats
        else explode_and_filter_particles_batch
    )

    # Bound concurrent Parquet read/explode tasks to cluster CPU capacity so Ray Data
    # does not queue 1,000+ simultaneous tasks and storm the shared filesystem on PU200.
    tracks_concurrency = read_concurrency if len(tracks_paths) > read_concurrency else None
    particles_concurrency = read_concurrency if len(particles_paths) > read_concurrency else None

    tracks_ds = (
        ray.data.read_parquet(tracks_paths, concurrency=tracks_concurrency)
        .select_columns(TRACK_INPUT_COLS)
        .map_batches(
            explode_tracks_batch,
            batch_format="pyarrow",
            concurrency=tracks_concurrency,
        )
    )
    particles_ds = (
        ray.data.read_parquet(particles_paths, concurrency=particles_concurrency)
        .select_columns(PARTICLE_INPUT_COLS)
        .map_batches(
            particle_fn,
            batch_format="pyarrow",
            concurrency=particles_concurrency,
        )
    )

    debug_counts: dict[str, int] = {}
    if cfg.etl.collect_stats:
        tracks_ds = tracks_ds.materialize()
        particles_ds = particles_ds.materialize()
        debug_counts["exploded_tracks"] = tracks_ds.count()
        debug_counts["exploded_particles"] = particles_ds.count()

    joined_ds = tracks_ds.join(
        particles_ds,
        join_type="inner",
        num_partitions=num_parts,
        on=(EVENT_COL, "majority_particle_id"),
        right_on=(EVENT_COL, "particle_id"),
    )

    # Drop join key immediately after join (keep event_id for splitting and verification)
    joined_ds = joined_ds.drop_columns(["majority_particle_id"])

    if cfg.etl.collect_stats:
        joined_ds = joined_ds.materialize()
        debug_counts["matched_tracks"] = joined_ds.count()

    # JoinShuffleReduce already produces `num_parts` hash partitions; avoid a redundant AllToAll repartition.
    processed_ds = joined_ds.map_batches(
        engineer_features_batch, batch_format="pyarrow"
    )

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_ds.write_parquet(str(out_dir), partition_cols=[SPLIT_COL])

    # Ensure all split folders exist even for tiny synthetic datasets
    for split_name in SPLIT_NAMES:
        split_dir(out_dir, split_name).mkdir(parents=True, exist_ok=True)

    return {
        "stats_text": processed_ds.stats(),
        "debug_counts": debug_counts,
        "num_partitions": num_parts,
    }


def _count_batch_labels(batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    labels = np.asarray(batch[LABEL_COL], dtype=np.int64)
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.int64)
    return {
        "counts": counts.reshape(1, NUM_CLASSES),
        "n": np.array([labels.shape[0]], dtype=np.int64),
    }


def compute_stats(out_dir: Path) -> dict[str, Any]:
    """Compute per-split row counts and 8-class counts from materialized splits."""
    rows: dict[str, int] = {}
    class_counts: dict[str, list[int]] = {}
    stats_texts: list[str] = []

    for split_name in SPLIT_NAMES:
        sdir = split_dir(out_dir, split_name)
        shards = sorted(sdir.glob("*.parquet")) if sdir.exists() else []
        if not shards:
            rows[split_name] = 0
            class_counts[split_name] = [0] * NUM_CLASSES
            continue

        ds = ray.data.read_parquet([str(p) for p in shards]).select_columns([LABEL_COL])
        agg = ds.map_batches(_count_batch_labels, batch_format="numpy")
        batches = agg.take_all()
        counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        total = 0
        for row in batches:
            counts += np.asarray(row["counts"], dtype=np.int64)
            total += int(row["n"])
        rows[split_name] = total
        class_counts[split_name] = [int(x) for x in counts.tolist()]
        stats_texts.append(f"=== stats ({split_name}) ===\n{ds.stats()}")

    return {
        "rows": rows,
        "class_counts": class_counts,
        "stats_text": "\n".join(stats_texts),
    }
