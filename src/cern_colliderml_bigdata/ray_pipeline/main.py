"""
CLI entrypoint for the distributed Ray PID benchmark pipeline.
"""

########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import ray

from cern_colliderml_bigdata.common.config import PipelineConfig, load_config
from cern_colliderml_bigdata.common.constants import NUM_CLASSES
from cern_colliderml_bigdata.common.paths import (
    discover_inputs,
    fingerprint_inputs,
    processed_dir,
    results_dir,
    split_dir,
)
from cern_colliderml_bigdata.common.report import (
    build_report,
    make_run_id,
    write_report,
)
from cern_colliderml_bigdata.common.timing import StageTimer
from cern_colliderml_bigdata.ray_pipeline.etl import compute_stats, run_etl
from cern_colliderml_bigdata.ray_pipeline.evaluate import evaluate_split_dir
from cern_colliderml_bigdata.ray_pipeline.train import fit_xgb
from cern_colliderml_bigdata.ray_pipeline.tune import run_tune

########################################################################################################################
#
# FUNCTION
#
########################################################################################################################
def _init_ray(cfg: PipelineConfig, timeout_sec: float = 120.0) -> bool:
    """Connect to Ray cluster or start local Ray; return True if started locally."""
    if ray.is_initialized(): #Check if ray.init has been called yet;
        return False

    if cfg.local: #Mostly for smoke tests;
        num_cpus = max(
            int(cfg.spark.local_cores),
            int(cfg.xgb.num_workers) * int(cfg.xgb.cpus_per_worker),
        )
        num_gpus = 1 if cfg.variant == "gpu" else 0
        ray.init(
            num_cpus=num_cpus,
            num_gpus=num_gpus,
            include_dashboard=False,
            ignore_reinit_error=True,
            _node_ip_address="127.0.0.1",
        )
        return True

    # Connect to an existing Ray cluster or start one and connect to it;
    ray.init(address=cfg.ray.address, ignore_reinit_error=True) 

    # Time keeping;
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        alive = sum(1 for node in ray.nodes() if node.get("Alive"))
        if alive >= cfg.expected_nodes:
            return False
        time.sleep(1.0)
    alive = sum(1 for node in ray.nodes() if node.get("Alive"))
    raise TimeoutError(
        f"Timed out waiting for {cfg.expected_nodes} alive Ray nodes (found {alive})."
    )


def run_pipeline(
    cfg: PipelineConfig,
    *,
    run_id: str | None = None,
    repetition: int = 1,
    stage: str = "all",
) -> dict[str, Any]:
    """
    Execute the Ray benchmark pipeline and write report.json.
    """

    # IDs;
    effective_run_id = run_id or make_run_id("ray", cfg.dataset.name, cfg.variant, repetition)
    input_files = discover_inputs(
        cfg.dataset.input_dir, cfg.dataset.channel, cfg.dataset.pileup
    )
    dataset_fp = fingerprint_inputs(input_files)
    proc_path = processed_dir(cfg, "ray", effective_run_id)
    res_path = results_dir(cfg, "ray", effective_run_id)
    res_path.mkdir(parents=True, exist_ok=True)

    # Custom Class for time keeping. Defined @ src/cern_colliderml_bigdata/common/timing.py;
    timer = StageTimer()
    started_locally = False

    try:
        # Total time is the sum of startup, ETL, and stats;
        with timer.stage("total"): 
            with timer.stage("startup"):
                # Start or connect to a Ray cluster;
                started_locally = _init_ray(cfg) 

            with timer.stage("etl"):
                # Run the ETL pipeline;
                etl_info = run_etl(cfg, input_files, proc_path) 

            with timer.stage("stats"):
                # Compute the statistics of the run;
                stats_res = compute_stats(proc_path)

            data_stats = {
                "rows": stats_res["rows"],
                "class_counts": stats_res["class_counts"],
            }

            (res_path / "ray_data_stats.txt").write_text(
                f"{etl_info['stats_text']}\n{stats_res['stats_text']}\n",
                encoding="utf-8",
            )

            if stage == "etl":
                return {
                    "run_id": effective_run_id,
                    "processed_dir": str(proc_path),
                    "data_stats": data_stats,
                    "stages": timer.to_list(),
                }

            train_counts = data_stats["class_counts"]["train"]
            if len(train_counts) != NUM_CLASSES or any(c <= 0 for c in train_counts):
                raise RuntimeError(
                    f"Train split must contain all {NUM_CLASSES} classes; got {train_counts}."
                )

            # Divides the data by the directory they're in, not by train/val/test split;
            train_split_path = split_dir(proc_path, "train")
            val_split_path = split_dir(proc_path, "val")
            test_split_path = split_dir(proc_path, "test")

            with timer.stage("train_baseline"):
                baseline_res = fit_xgb(
                    cfg=cfg,
                    variant=cfg.variant,
                    train_dir=train_split_path,
                    val_dir=val_split_path,
                    run_id=effective_run_id,
                    name="baseline",
                )

            with timer.stage("tune"):
                tune_res = run_tune(
                    cfg=cfg,
                    variant=cfg.variant,
                    train_dir=train_split_path,
                    val_dir=val_split_path,
                    run_id=effective_run_id,
                )

            with timer.stage("evaluate"):
                base_val, _, _ = evaluate_split_dir(
                    val_split_path, baseline_res.checkpoint_path, cfg, cfg.variant
                )
                base_test, _, _ = evaluate_split_dir(
                    test_split_path, baseline_res.checkpoint_path, cfg, cfg.variant
                )
                tuned_val, _, _ = evaluate_split_dir(
                    val_split_path, tune_res.best_checkpoint_path, cfg, cfg.variant
                )
                tuned_test, test_inf_sec, test_n = evaluate_split_dir(
                    test_split_path, tune_res.best_checkpoint_path, cfg, cfg.variant
                )
    finally:
        if started_locally and ray.is_initialized():
            ray.shutdown()

    stages = timer.to_list()
    etl_sec = next(s["wall_sec"] for s in stages if s["name"] == "etl")
    base_sec = next(s["wall_sec"] for s in stages if s["name"] == "train_baseline")
    total_rows = sum(data_stats["rows"].values())
    train_rows = data_stats["rows"]["train"]

    throughput = {
        "etl_rows_per_sec": float(total_rows / etl_sec) if etl_sec > 0 else 0.0,
        "train_rows_per_sec": float(train_rows / base_sec) if base_sec > 0 else 0.0,
        "inference_rows_per_sec": float(test_n / test_inf_sec) if test_inf_sec > 0 else 0.0,
    }

    models = {
        "baseline": {
            "params": baseline_res.params,
            "best_iteration": baseline_res.best_iteration,
            "metrics": {"val": base_val, "test": base_test},
        },
        "tuned": {
            "params": tune_res.best_params,
            "best_iteration": tune_res.best_iteration,
            "trials": [
                {
                    "params": t["params"],
                    "val_mlogloss": t["val_mlogloss"],
                    "wall_sec": t["wall_sec"],
                }
                for t in tune_res.trials
            ],
            "metrics": {"val": tuned_val, "test": tuned_test},
        },
    }

    extras: dict[str, Any] = {}
    if etl_info.get("debug_counts"):
        extras["debug_counts"] = etl_info["debug_counts"]

    report = build_report(
        framework="ray",
        cfg=cfg,
        run_id=effective_run_id,
        repetition=repetition,
        dataset_fingerprint=dataset_fp,
        data_stats=data_stats,
        stages=stages,
        throughput=throughput,
        models=models,
        extras=extras or None,
    )
    write_report(report, res_path / "report.json")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CERN ColliderML Ray PID pipeline.")
    parser.add_argument("--config", required=True, help="Path to unified YAML config.")
    parser.add_argument("--variant", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--stage", choices=["all", "etl"], default="all")
    parser.add_argument("--collect-stats", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    # Load Configurations;
    args = parse_args(argv)
    cfg = load_config(args.config, variant=args.variant, collect_stats=args.collect_stats)

    # Run Main Pipeline;
    result = run_pipeline(
        cfg,                            # Configurations determined in the .yml files @ ./configs/;
        run_id=args.run_id,             # To more easile track the runs. Can be a timestamp or identifier like 'local-ray';
        repetition=args.repetition,     # Repeates the entire benchmark study. Startup → ETL → training → tuning → evaluation) on the same dataset and config;
        stage=args.stage,               # Performs just a part of the benchmark;
    )
    if args.stage == "all":
        macro_f1 = result["models"]["tuned"]["metrics"]["test"]["macro_f1"]
        print(f"[ray] run_id={result['run_id']} test_macro_f1={macro_f1:.4f}")
    else:
        print(f"[ray] run_id={result['run_id']} etl_rows={result['data_stats']['rows']}")


if __name__ == "__main__":
    main()
