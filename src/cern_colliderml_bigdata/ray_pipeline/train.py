"""Distributed XGBoost training on Ray Train (V2 API)."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import ray
import ray.data
import ray.train
import xgboost as xgb
from ray.train import Checkpoint, RunConfig, ScalingConfig
from ray.train.xgboost import XGBoostTrainer

from cern_colliderml_bigdata.common.config import PipelineConfig
from cern_colliderml_bigdata.common.constants import (
    FEATURE_COLS,
    LABEL_COL,
    XGB_BASE_PARAMS,
)


@dataclass(frozen=True)
class FitResult:
    """Result summary returned by one Ray Train XGBoost run."""

    params: dict[str, Any]
    best_iteration: int
    val_mlogloss: float
    wall_sec: float
    checkpoint_path: str


def build_xgb_params(
    cfg: PipelineConfig,
    variant: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge locked base params, optional grid overrides, and runtime device/threads."""
    params = dict(XGB_BASE_PARAMS)
    if overrides:
        params.update(overrides)
    params["nthread"] = int(cfg.xgb.cpus_per_worker)
    params["device"] = "cuda" if variant == "gpu" else "cpu"
    return params


def train_loop_per_worker(loop_cfg: dict[str, Any]) -> None:
    """Executed on each Ray Train worker to fit distributed XGBoost with early stopping."""
    train_shard = ray.train.get_dataset_shard("train")
    val_shard = ray.train.get_dataset_shard("val")

    train_df = train_shard.materialize().to_pandas()
    val_df = val_shard.materialize().to_pandas()

    dtrain = xgb.DMatrix(train_df[FEATURE_COLS], label=train_df[LABEL_COL])
    dval = xgb.DMatrix(val_df[FEATURE_COLS], label=val_df[LABEL_COL])

    evals_result: dict[str, dict[str, list[float]]] = {}
    bst = xgb.train(
        params=loop_cfg["xgb_params"],
        dtrain=dtrain,
        num_boost_round=int(loop_cfg["num_boost_round"]),
        evals=[(dval, "val")],
        early_stopping_rounds=int(loop_cfg["early_stopping_rounds"]),
        evals_result=evals_result,
        verbose_eval=False,
    )

    best_iter = int(getattr(bst, "best_iteration", bst.num_boosted_rounds() - 1))
    val_curve = evals_result.get("val", {}).get("mlogloss", [])
    if hasattr(bst, "best_score"):
        best_score = float(bst.best_score)
    elif val_curve and best_iter < len(val_curve):
        best_score = float(val_curve[best_iter])
    else:
        best_score = float("nan")

    metrics = {"val_mlogloss": best_score, "best_iteration": best_iter}
    ctx = ray.train.get_context()
    if ctx.get_world_rank() == 0:
        bst_best = bst[: best_iter + 1]
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            bst_best.save_model(str(ckpt_dir / "model.ubj"))
            (ckpt_dir / "meta.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            ray.train.report(metrics, checkpoint=Checkpoint.from_directory(tmpdir))
    else:
        ray.train.report(metrics, checkpoint=None)


def load_booster(checkpoint_path: str | Path) -> tuple[xgb.Booster, dict[str, Any]]:
    """Load an XGBoost Booster and its metadata from a saved checkpoint directory."""
    ckpt_dir = Path(checkpoint_path)
    booster = xgb.Booster()
    booster.load_model(str(ckpt_dir / "model.ubj"))
    meta_path = ckpt_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return booster, meta


def fit_xgb(
    cfg: PipelineConfig,
    variant: str,
    train_dir: str | Path,
    val_dir: str | Path,
    run_id: str,
    name: str,
    overrides: dict[str, Any] | None = None,
) -> FitResult:
    """Fit one distributed XGBoost model using Ray Train XGBoostTrainer."""
    t0 = time.perf_counter()
    xgb_params = build_xgb_params(cfg, variant, overrides=overrides)
    use_gpu = variant == "gpu"

    resources_per_worker: dict[str, float] = {"CPU": float(cfg.xgb.cpus_per_worker)}
    if use_gpu:
        resources_per_worker["GPU"] = 1.0

    placement = "PACK" if cfg.local else cfg.ray.placement_strategy
    scaling_config = ScalingConfig(
        num_workers=int(cfg.xgb.num_workers),
        use_gpu=use_gpu,
        resources_per_worker=resources_per_worker,
        placement_strategy=placement,
    )

    storage_path = str(Path(cfg.paths.ray_storage).resolve())
    Path(storage_path).mkdir(parents=True, exist_ok=True)
    run_config = RunConfig(storage_path=storage_path, name=f"{run_id}-{name}")

    # Materialize into the object store before XGBoostTrainer locks worker CPUs,
    # avoiding Ray Data ReadFiles starvation when num_workers * cpus == cluster CPUs.
    train_ds = ray.data.read_parquet(str(train_dir)).select_columns([*FEATURE_COLS, LABEL_COL]).materialize()
    val_ds = ray.data.read_parquet(str(val_dir)).select_columns([*FEATURE_COLS, LABEL_COL]).materialize()

    # Define the training loop;
    trainer = XGBoostTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config={
            "xgb_params": xgb_params,
            "num_boost_round": cfg.xgb.num_boost_round,
            "early_stopping_rounds": cfg.xgb.early_stopping_rounds,
        },
        scaling_config=scaling_config,
        run_config=run_config,
        datasets={"train": train_ds, "val": val_ds},
    )
    result = trainer.fit()
    wall_sec = time.perf_counter() - t0

    if result.checkpoint is None:
        raise RuntimeError(f"Ray Train run {name!r} completed without producing a checkpoint.")

    ckpt_path = result.checkpoint.path
    metrics = result.metrics or {}
    return FitResult(
        params=xgb_params,
        best_iteration=int(metrics.get("best_iteration", cfg.xgb.num_boost_round - 1)),
        val_mlogloss=float(metrics["val_mlogloss"]),
        wall_sec=wall_sec,
        checkpoint_path=str(ckpt_path),
    )
