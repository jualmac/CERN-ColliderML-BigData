"""
CLI entrypoint for the distributed Apache Spark PID benchmark pipeline.
"""

########################################################################################################################
#
# LIBRARIES
#
########################################################################################################################
from __future__ import annotations

import argparse
import time
from typing import Any

from cern_colliderml_bigdata.common.config import PipelineConfig, load_config
from cern_colliderml_bigdata.common.constants import NUM_CLASSES
from cern_colliderml_bigdata.common.paths import (
    discover_inputs,
    fingerprint_inputs,
    processed_dir,
    results_dir,
)
from cern_colliderml_bigdata.common.report import (
    build_report,
    make_run_id,
    write_report,
)
from cern_colliderml_bigdata.common.timing import StageTimer
from cern_colliderml_bigdata.spark_pipeline.etl import compute_stats, run_etl
from cern_colliderml_bigdata.spark_pipeline.evaluate import evaluate_saved_model
from cern_colliderml_bigdata.spark_pipeline.session import (
    build_session,
    stop_session,
    wait_for_executors,
)
from cern_colliderml_bigdata.spark_pipeline.train import (
    build_train_val,
    fit_baseline,
    load_splits,
)
from cern_colliderml_bigdata.spark_pipeline.tune import run_tune

########################################################################################################################
#
# FUNCTIONS
#
########################################################################################################################
def run_pipeline(
    cfg: PipelineConfig,
    *,
    run_id: str | None = None,
    repetition: int = 1,
    stage: str = "all",
) -> dict[str, Any]:
    """Execute the Spark benchmark pipeline and write report.json."""
    effective_run_id = run_id or make_run_id("spark", cfg.dataset.name, cfg.variant, repetition)
    input_files = discover_inputs(
        cfg.dataset.input_dir, cfg.dataset.channel, cfg.dataset.pileup
    )
    dataset_fp = fingerprint_inputs(input_files)
    proc_path = processed_dir(cfg, "spark", effective_run_id)
    res_path = results_dir(cfg, "spark", effective_run_id)
    res_path.mkdir(parents=True, exist_ok=True)

    timer = StageTimer()
    spark = None
    session_switch_sec = 0.0

    try:
        with timer.stage("total"):
            with timer.stage("startup"):
                spark = build_session(
                    cfg,
                    kind="etl",
                    variant=cfg.variant,
                    app_name=f"{effective_run_id}-etl",
                )
                if not cfg.local:
                    wait_for_executors(spark, cfg.expected_nodes)

            with timer.stage("etl"):
                etl_info = run_etl(spark, cfg, input_files, proc_path)

            with timer.stage("stats"):
                data_stats = compute_stats(spark, proc_path)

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

            with timer.stage("train_baseline"):
                t_switch = time.perf_counter()
                stop_session(spark)
                spark = build_session(
                    cfg,
                    kind="train",
                    variant=cfg.variant,
                    app_name=f"{effective_run_id}-train",
                )
                if not cfg.local:
                    wait_for_executors(spark, cfg.xgb.num_workers)
                session_switch_sec = time.perf_counter() - t_switch

                splits = load_splits(spark, proc_path)
                train_val_df = build_train_val(splits["train"], splits["val"]).cache()
                train_val_df.count()
                baseline_res = fit_baseline(
                    cfg=cfg,
                    variant=cfg.variant,
                    train_val_df=train_val_df,
                    val_df=splits["val"],
                    model_out_dir=res_path / "models" / "baseline",
                )

            with timer.stage("tune"):
                tune_res = run_tune(
                    cfg=cfg,
                    variant=cfg.variant,
                    train_val_df=train_val_df,
                    val_df=splits["val"],
                    best_model_dir=res_path / "models" / "best",
                )
                train_val_df.unpersist()

            with timer.stage("evaluate"):
                base_val, _, _ = evaluate_saved_model(
                    baseline_res.model_path, splits["val"]
                )
                base_test, _, _ = evaluate_saved_model(
                    baseline_res.model_path, splits["test"]
                )
                tuned_val, _, _ = evaluate_saved_model(
                    tune_res.best_model_path, splits["val"]
                )
                tuned_test, test_inf_sec, test_n = evaluate_saved_model(
                    tune_res.best_model_path, splits["test"]
                )
    finally:
        stop_session(spark)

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

    extras: dict[str, Any] = {"session_switch_sec": session_switch_sec}
    if etl_info.get("debug_counts"):
        extras["debug_counts"] = etl_info["debug_counts"]

    report = build_report(
        framework="spark",
        cfg=cfg,
        run_id=effective_run_id,
        repetition=repetition,
        dataset_fingerprint=dataset_fp,
        data_stats=data_stats,
        stages=stages,
        throughput=throughput,
        models=models,
        extras=extras,
    )
    write_report(report, res_path / "report.json")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CERN ColliderML Spark PID pipeline.")
    parser.add_argument("--config", required=True, help="Path to unified YAML config.")
    parser.add_argument("--variant", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--stage", choices=["all", "etl"], default="all")
    parser.add_argument("--collect-stats", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, variant=args.variant, collect_stats=args.collect_stats)
    result = run_pipeline(
        cfg,
        run_id=args.run_id,
        repetition=args.repetition,
        stage=args.stage,
    )
    if args.stage == "all":
        macro_f1 = result["models"]["tuned"]["metrics"]["test"]["macro_f1"]
        print(f"[spark] run_id={result['run_id']} test_macro_f1={macro_f1:.4f}")
    else:
        print(f"[spark] run_id={result['run_id']} etl_rows={result['data_stats']['rows']}")


if __name__ == "__main__":
    main()
