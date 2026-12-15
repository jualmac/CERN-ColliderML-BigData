#!/usr/bin/env python3
"""Protocol-enforcing benchmark runner launched from thor-01."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from cern_colliderml_bigdata.common.config import load_cluster_config, load_config
from cern_colliderml_bigdata.common.paths import results_dir
from cern_colliderml_bigdata.common.report import make_run_id

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_HOST_DATA_DIR = Path(os.environ.get("HOST_DATA_DIR", "/mnt/shared"))


def _to_host_path(path: str | Path, host_data_dir: Path) -> Path:
    """Map container `/data/...` paths to the host shared mount."""
    p = Path(path)
    try:
        rel = p.relative_to("/data")
    except ValueError:
        return p
    return host_data_dir / rel


@contextmanager
def _exclusive_lock(dry_run: bool) -> Iterator[None]:
    if dry_run:
        print("[DRY-RUN] flock /var/lock/colliderml-benchmark.lock")
        yield
        return

    lock_path = Path("/var/lock/colliderml-benchmark.lock")
    try:
        handle = lock_path.open("w", encoding="utf-8")
    except OSError:
        lock_path = Path("/tmp/colliderml-benchmark.lock")
        handle = lock_path.open("w", encoding="utf-8")

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    except BlockingIOError as exc:
        raise RuntimeError(f"Another benchmark run holds {lock_path}.") from exc
    finally:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def _cluster_cli(args: list[str], *, dry_run: bool, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(SCRIPTS_DIR / "cluster.py")]
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend(args)
    if dry_run:
        print(f"[DRY-RUN] {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.run(cmd, check=check, text=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute one mutual-exclusion benchmark run.")
    parser.add_argument("--framework", choices=["ray", "spark"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--variant", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--idle-sec", type=int, default=60)
    parser.add_argument("--cooldown-sec", type=int, default=30)
    parser.add_argument(
        "--host-data-dir",
        type=Path,
        default=DEFAULT_HOST_DATA_DIR,
        help="Host mount corresponding to container /data (default: $HOST_DATA_DIR or /mnt/shared).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, variant=args.variant)
    cluster = load_cluster_config(cfg.cluster_file)
    run_id = make_run_id(args.framework, cfg.dataset.name, args.variant, args.repetition)

    res_path = _to_host_path(results_dir(cfg, args.framework, run_id), args.host_data_dir)
    telemetry_root = _to_host_path(cfg.paths.telemetry_root, args.host_data_dir)
    driver_container = "ray-head" if args.framework == "ray" else "spark-worker"
    module = (
        "cern_colliderml_bigdata.ray_pipeline.main"
        if args.framework == "ray"
        else "cern_colliderml_bigdata.spark_pipeline.main"
    )
    driver_cmd = [
        "docker",
        "exec",
        driver_container,
        "python",
        "-m",
        module,
        "--config",
        f"/app/{Path(args.config).as_posix()}",
        "--variant",
        args.variant,
        "--run-id",
        run_id,
        "--repetition",
        str(args.repetition),
        "--stage",
        "all",
    ]
    summarize_cmd = [
        sys.executable,
        "-m",
        "cern_colliderml_bigdata.monitor.summarize",
        str(res_path / "report.json"),
        "--telemetry-root",
        str(telemetry_root),
        "--protocol",
        str(res_path / "protocol.json"),
    ]

    with _exclusive_lock(args.dry_run):
        _cluster_cli(
            ["check", "--framework", args.framework, "--variant", args.variant],
            dry_run=args.dry_run,
            check=True,
        )
        _cluster_cli(["up", args.framework], dry_run=args.dry_run, check=True)
        cache_res = _cluster_cli(["drop-caches"], dry_run=args.dry_run, check=False)
        cache_dropped = cache_res.returncode == 0

        if args.dry_run:
            print(f"[DRY-RUN] sleep {args.idle_sec}s (idle baseline)")
            print(f"[DRY-RUN] {' '.join(shlex.quote(c) for c in driver_cmd)}")
            print(f"[DRY-RUN] sleep {args.cooldown_sec}s (cooldown)")
            _cluster_cli(["down", args.framework], dry_run=True, check=True)
            print(f"[DRY-RUN] write {res_path / 'protocol.json'}")
            print(f"[DRY-RUN] {' '.join(shlex.quote(c) for c in summarize_cmd)}")
            return 0

        try:
            res_path.mkdir(parents=True, exist_ok=True)
            idle_start = time.time()
            time.sleep(args.idle_sec)
            idle_end = time.time()

            run_start = time.time()
            subprocess.run(driver_cmd, check=True)
            run_end = time.time()

            time.sleep(args.cooldown_sec)
        finally:
            _cluster_cli(["down", args.framework], dry_run=False, check=False)

        protocol_data: dict[str, Any] = {
            "run_id": run_id,
            "framework": args.framework,
            "variant": args.variant,
            "repetition": args.repetition,
            "head": cluster.head,
            "cache_dropped": cache_dropped,
            "idle_start_ts": idle_start,
            "idle_end_ts": idle_end,
            "run_start_ts": run_start,
            "run_end_ts": run_end,
        }
        (res_path / "protocol.json").write_text(
            json.dumps(protocol_data, indent=2) + "\n", encoding="utf-8"
        )
        subprocess.run(summarize_cmd, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
