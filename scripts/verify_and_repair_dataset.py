#!/usr/bin/env python3
"""Scan all Parquet shards for Snappy/page corruption and optionally repair via local /tmp."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from cern_colliderml_bigdata.common.constants import (
    PARTICLE_INPUT_COLS,
    TRACK_INPUT_COLS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "CERN/ColliderML-Release-1"


def _load_dotenv() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _cols_for_shard(path: Path) -> list[str] | None:
    parts = path.as_posix()
    if "_tracks/" in parts:
        return TRACK_INPUT_COLS
    if "_particles/" in parts:
        return PARTICLE_INPUT_COLS
    return None


def _check_one(path_str: str) -> tuple[str, str | None]:
    path = Path(path_str)
    cols = _cols_for_shard(path)
    try:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            pf.read_row_group(rg, columns=cols)
        return (path_str, None)
    except Exception as exc:
        return (path_str, f"{type(exc).__name__}: {exc}")


def _repair_one(base_dir: Path, shard_path: Path) -> None:
    # Shard layout: <base_dir>/<config>/data/<config>/train-XXXXX-of-YYYYY.parquet
    rel = shard_path.relative_to(base_dir)
    config_name = rel.parts[0]
    repo_filename = "/".join(rel.parts[1:])  # data/<config>/train-....parquet

    print(f"[repair] Downloading {repo_filename} to local /tmp first...")
    with tempfile.TemporaryDirectory(prefix="colliderml_repair_") as tmpdir:
        local_tmp = Path(
            hf_hub_download(
                repo_id=DATASET_ID,
                repo_type="dataset",
                filename=repo_filename,
                local_dir=tmpdir,
                force_download=True,
            )
        )
        _, err = _check_one(str(local_tmp))
        if err is not None:
            raise RuntimeError(f"Downloaded file in /tmp failed verification: {err}")

        # Remove corrupted FUSE file first so SeaweedFS allocates fresh chunks, then copy sequentially.
        if shard_path.exists():
            shard_path.unlink()
        shutil.copyfile(local_tmp, shard_path)

    _, err_after = _check_one(str(shard_path))
    if err_after is not None:
        raise RuntimeError(f"Repaired file {shard_path} still failed verification on FUSE: {err_after}")
    print(f"[repair] OK: {shard_path} ({config_name})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify (and optionally repair) ColliderML Parquet shards.")
    parser.add_argument(
        "--input-dir",
        default="/mnt/shared/colliderml_pu200/CERN__ColliderML-Release-1",
        help="Path to CERN__ColliderML-Release-1 directory.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel verification processes.")
    parser.add_argument("--repair", action="store_true", help="Re-download corrupted shards via /tmp.")
    args = parser.parse_args()

    _load_dotenv()
    base = Path(args.input_dir).resolve()
    shards = sorted(base.rglob("*.parquet"))
    if not shards:
        print(f"No .parquet files found under {base}")
        return 1

    print(f"Scanning {len(shards)} Parquet shards under {base} with {args.workers} workers...")
    bad: list[tuple[Path, str]] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_check_one, str(p)): p for p in shards}
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            path_str, err = fut.result()
            if err is not None:
                print(f"[BAD] {path_str} -> {err}")
                bad.append((Path(path_str), err))
            if idx % 100 == 0 or idx == len(shards):
                print(f"[{idx}/{len(shards)}] checked ({len(bad)} bad so far)")

    if not bad:
        print("All shards passed full column decompression check!")
        return 0

    print(f"\nFound {len(bad)} corrupted shard(s).")
    if not args.repair:
        print("Re-run with --repair to automatically re-download and replace them.")
        return 1

    for shard_path, _ in sorted(bad):
        _repair_one(base, shard_path)

    print(f"\nSuccessfully repaired and verified all {len(bad)} shard(s)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
