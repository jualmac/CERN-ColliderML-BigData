"""Sequential hyperparameter grid search using Spark MLlib ParamGridBuilder + fitMultiple."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import DataFrame

from cern_colliderml_bigdata.common.config import PipelineConfig
from cern_colliderml_bigdata.common.constants import PARAM_GRID
from cern_colliderml_bigdata.spark_pipeline.train import (
    extract_booster_info,
    make_pipeline,
    to_spark_xgb_params,
)


@dataclass(frozen=True)
class SparkTuneResult:
    """Summary of the sequential Spark MLlib hyperparameter grid search."""

    best_params: dict[str, Any]
    best_iteration: int
    best_val_mlogloss: float
    best_model_path: str
    trials: list[dict[str, Any]]


def run_tune(
    cfg: PipelineConfig,
    variant: str,
    train_val_df: DataFrame,
    val_df: DataFrame,
    best_model_dir: Path,
) -> SparkTuneResult:
    """Fit every grid configuration sequentially with ParamGridBuilder + fitMultiple."""
    base_params = to_spark_xgb_params(cfg, variant)
    pipeline, classifier = make_pipeline(base_params)

    grid = cfg.xgb.grid or PARAM_GRID
    grid_builder = ParamGridBuilder()
    sorted_keys = sorted(grid.keys())
    for key in sorted_keys:
        grid_builder = grid_builder.addGrid(classifier.getParam(key), grid[key])
    param_maps = grid_builder.build()

    fit_iter = pipeline.fitMultiple(train_val_df, param_maps)

    trials: list[dict[str, Any]] = []
    best_val_mlogloss = float("inf")
    best_iter = 0
    best_params: dict[str, Any] = dict(base_params)
    best_model_dir.parent.mkdir(parents=True, exist_ok=True)

    while True:
        t0 = time.perf_counter()
        try:
            idx, model = next(fit_iter)
        except StopIteration:
            break
        wall_sec = time.perf_counter() - t0

        pmap = param_maps[idx]
        trial_overrides = {
            key: pmap[classifier.getParam(key)] for key in sorted_keys
        }
        trial_params = dict(base_params) | trial_overrides
        trial_best_iter, val_mlogloss = extract_booster_info(model, val_df=val_df)

        trials.append(
            {
                "params": trial_params,
                "overrides": trial_overrides,
                "best_iteration": trial_best_iter,
                "val_mlogloss": val_mlogloss,
                "wall_sec": wall_sec,
            }
        )

        if val_mlogloss < best_val_mlogloss:
            best_val_mlogloss = val_mlogloss
            best_iter = trial_best_iter
            best_params = trial_params
            model.write().overwrite().save(str(best_model_dir))

    return SparkTuneResult(
        best_params=best_params,
        best_iteration=best_iter,
        best_val_mlogloss=best_val_mlogloss,
        best_model_path=str(best_model_dir),
        trials=trials,
    )
