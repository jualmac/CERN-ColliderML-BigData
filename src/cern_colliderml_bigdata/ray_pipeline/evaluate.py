"""Distributed batch inference and evaluation using Ray Data actors."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import numpy as np
import ray.data
import xgboost as xgb

from cern_colliderml_bigdata.common.config import PipelineConfig
from cern_colliderml_bigdata.common.constants import (
    FEATURE_COLS,
    LABEL_COL,
    NUM_CLASSES,
)
from cern_colliderml_bigdata.common.metrics import (
    confusion_from_arrays,
    logloss_sum_from_arrays,
    metrics_from_confusion,
)
from cern_colliderml_bigdata.ray_pipeline.train import load_booster


class BoosterPredictor:
    """Actor callable loading an XGBoost Booster once and emitting batch aggregates."""

    def __init__(self, checkpoint_path: str, nthread: int, use_gpu: bool) -> None:
        self._booster, _ = load_booster(checkpoint_path)
        self._booster.set_param(
            {
                "nthread": int(nthread),
                "device": "cuda" if use_gpu else "cpu",
            }
        )

    def __call__(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        y_true = np.asarray(batch[LABEL_COL], dtype=np.int64)
        if y_true.shape[0] == 0:
            return {
                "cm": np.zeros((1, NUM_CLASSES * NUM_CLASSES), dtype=np.int64),
                "logloss_sum": np.array([0.0], dtype=np.float64),
                "n": np.array([0], dtype=np.int64),
            }

        x_mat = np.column_stack(
            [np.asarray(batch[col], dtype=np.float32) for col in FEATURE_COLS]
        )
        dmat = xgb.DMatrix(x_mat, feature_names=FEATURE_COLS)
        proba = np.asarray(self._booster.predict(dmat), dtype=np.float64)
        y_pred = np.argmax(proba, axis=1)

        cm = confusion_from_arrays(y_true, y_pred)
        ll_sum = logloss_sum_from_arrays(y_true, proba)
        return {
            "cm": cm.reshape(1, NUM_CLASSES * NUM_CLASSES),
            "logloss_sum": np.array([ll_sum], dtype=np.float64),
            "n": np.array([y_true.shape[0]], dtype=np.int64),
        }


def evaluate_dataset(
    ds: ray.data.Dataset,
    checkpoint_path: str | Path,
    cfg: PipelineConfig,
    variant: str,
) -> tuple[dict[str, Any], float, int]:
    """Score `ds` distributedly and compute locked classification metrics."""
    t0 = time.perf_counter()
    use_gpu = variant == "gpu"
    # Materialize blocks before actor pool grabs worker CPUs to avoid ReadFiles starvation.
    ds = ds.materialize()
    mapped = ds.map_batches(
        BoosterPredictor,
        fn_constructor_args=(
            str(checkpoint_path),
            int(cfg.xgb.cpus_per_worker),
            use_gpu,
        ),
        compute=ray.data.ActorPoolStrategy(size=int(cfg.ray.inference_actors)),
        num_cpus=float(cfg.xgb.cpus_per_worker),
        num_gpus=1.0 if use_gpu else 0.0,
        batch_format="numpy",
    )
    rows = mapped.take_all()
    wall_sec = time.perf_counter() - t0

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    logloss_sum = 0.0
    total = 0
    for row in rows:
        cm += np.asarray(row["cm"], dtype=np.int64).reshape(NUM_CLASSES, NUM_CLASSES)
        logloss_sum += float(row["logloss_sum"])
        total += int(row["n"])

    return metrics_from_confusion(cm, logloss_sum, total), wall_sec, total


def evaluate_split_dir(
    split_path: str | Path,
    checkpoint_path: str | Path,
    cfg: PipelineConfig,
    variant: str,
) -> tuple[dict[str, Any], float, int]:
    """Read a processed split directory and evaluate a saved checkpoint against it."""
    ds = ray.data.read_parquet(str(split_path)).select_columns([*FEATURE_COLS, LABEL_COL])
    return evaluate_dataset(ds, checkpoint_path, cfg, variant)
