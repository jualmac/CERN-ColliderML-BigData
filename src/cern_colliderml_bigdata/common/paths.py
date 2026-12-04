"""Read-only input discovery, Parquet fingerprinting, and output path helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cern_colliderml_bigdata.common.config import PipelineConfig


def discover_inputs(
    input_dir: str | Path,
    channel: str,
    pileup: str,
) -> dict[str, list[Path]]:
    """Discover tracks and particles Parquet files without downloading anything."""
    base = Path(input_dir)
    if not base.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {base}. "
            "Datasets must be pulled separately before running the pipeline "
            "(see src/cern_colliderml_bigdata/./scripts/sample_ttbar_pu0.sh)."
        )

    files: dict[str, list[Path]] = {}
    for table in ("tracks", "particles"):
        prefix = f"{channel}_{pileup}_{table}"
        table_dir = base / prefix / "data" / prefix
        if not table_dir.exists():
            raise FileNotFoundError(
                f"Expected table directory missing: {table_dir}. "
                "Pull the dataset separately via src/cern_colliderml_bigdata/./scripts/sample_ttbar_pu0.sh."
            )
        shards = sorted(table_dir.glob("*.parquet"))
        if not shards:
            raise FileNotFoundError(
                f"No Parquet shards found under {table_dir}. "
                "Pull the dataset separately via src/cern_colliderml_bigdata/./scripts/sample_ttbar_pu0.sh."
            )
        files[table] = shards
    return files


def fingerprint_inputs(files_by_table: dict[str, list[Path]]) -> dict[str, Any]:
    """Compute file counts, total byte size, and event count from Parquet footers."""
    total_bytes = 0
    row_counts: dict[str, int] = {}
    for table, paths in files_by_table.items():
        table_rows = 0
        for path in paths:
            total_bytes += path.stat().st_size
            meta = pq.read_metadata(path)
            table_rows += meta.num_rows
        row_counts[table] = table_rows

    if row_counts["tracks"] != row_counts["particles"]:
        raise ValueError(
            f"Event count mismatch between tracks ({row_counts['tracks']}) "
            f"and particles ({row_counts['particles']})."
        )

    return {
        "n_files": {
            "tracks": len(files_by_table["tracks"]),
            "particles": len(files_by_table["particles"]),
        },
        "bytes": total_bytes,
        "events": row_counts["tracks"],
    }


def processed_dir(cfg: PipelineConfig, framework: str, run_id: str) -> Path:
    """Return the Hive-partitioned ETL output directory for a run."""
    return (Path(cfg.paths.processed_root) / framework / run_id).resolve()


def split_dir(processed_root: str | Path, split: str) -> Path:
    """Return the directory for one split (`train`, `val`, or `test`)."""
    return (Path(processed_root) / f"split={split}").resolve()


def results_dir(cfg: PipelineConfig, framework: str, run_id: str) -> Path:
    """Return the results/artifacts directory for a run."""
    return (Path(cfg.paths.results_root) / framework / run_id).resolve()
