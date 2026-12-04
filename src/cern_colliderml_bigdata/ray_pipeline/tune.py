"""Sequential grid-search tuning with Ray Tune wrapping Ray Train XGBoostTrainer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

from ray import tune

from cern_colliderml_bigdata.common.config import PipelineConfig
from cern_colliderml_bigdata.common.constants import grid_configs
from cern_colliderml_bigdata.ray_pipeline.train import build_xgb_params, fit_xgb


@dataclass(frozen=True)
class TuneResult:
    """Summary of the full hyperparameter grid search."""

    best_params: dict[str, Any]
    best_iteration: int
    best_val_mlogloss: float
    best_checkpoint_path: str
    trials: list[dict[str, Any]]


def run_tune(
    cfg: PipelineConfig,
    variant: str,
    train_dir: str | Path,
    val_dir: str | Path,
    run_id: str,
) -> TuneResult:
    """Run sequential FIFO grid search over PARAM_GRID via Ray Tune."""
    configs = grid_configs(cfg.xgb.grid)
    train_dir_str = str(Path(train_dir).resolve())
    val_dir_str = str(Path(val_dir).resolve())

    def trial_fn(trial_cfg: dict[str, Any]) -> None:
        overrides = trial_cfg["overrides"]
        trial_id = tune.get_context().get_trial_id()
        res = fit_xgb(
            cfg=cfg,
            variant=variant,
            train_dir=train_dir_str,
            val_dir=val_dir_str,
            run_id=run_id,
            name=f"tune-{trial_id}",
            overrides=overrides,
        )
        tune.report(
            {
                "val_mlogloss": res.val_mlogloss,
                "best_iteration": res.best_iteration,
                "checkpoint_path": res.checkpoint_path,
                "wall_sec": res.wall_sec,
            }
        )

    storage_path = str(Path(cfg.paths.ray_storage).resolve())
    Path(storage_path).mkdir(parents=True, exist_ok=True)

    # Zero-CPU head-pinned trial driver so Ray Train workers can claim all CPUs under STRICT_SPREAD.
    trainable = tune.with_resources(
        trial_fn, {"CPU": 0, "node:__internal_head__": 0.001}
    )
    tuner = tune.Tuner(
        trainable,
        param_space={"overrides": tune.grid_search(configs)},
        tune_config=tune.TuneConfig(
            metric="val_mlogloss",
            mode="min",
            max_concurrent_trials=1,
        ),
        run_config=tune.RunConfig(storage_path=storage_path, name=f"{run_id}-tune"),
    )
    results = tuner.fit()

    trials: list[dict[str, Any]] = []
    for res in results:
        overrides = res.config["overrides"]
        metrics = res.metrics or {}
        trials.append(
            {
                "params": build_xgb_params(cfg, variant, overrides=overrides),
                "overrides": overrides,
                "best_iteration": int(metrics.get("best_iteration", 0)),
                "val_mlogloss": float(metrics["val_mlogloss"]),
                "wall_sec": float(metrics["wall_sec"]),
                "checkpoint_path": str(metrics["checkpoint_path"]),
            }
        )

    best_res = results.get_best_result(metric="val_mlogloss", mode="min")
    best_metrics = best_res.metrics
    best_overrides = best_res.config["overrides"]
    return TuneResult(
        best_params=build_xgb_params(cfg, variant, overrides=best_overrides),
        best_iteration=int(best_metrics["best_iteration"]),
        best_val_mlogloss=float(best_metrics["val_mlogloss"]),
        best_checkpoint_path=str(best_metrics["checkpoint_path"]),
        trials=trials,
    )
