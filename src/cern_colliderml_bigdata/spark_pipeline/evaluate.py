"""Distributed Spark SQL evaluation over SparkXGBClassifierModel predictions."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from cern_colliderml_bigdata.common.constants import (
    LABEL_COL,
    LOGLOSS_EPS,
    NUM_CLASSES,
)
from cern_colliderml_bigdata.common.metrics import metrics_from_confusion


def compute_aggregates(pred_df: DataFrame) -> tuple[np.ndarray, float, int]:
    """Compute 8x8 confusion matrix and summed logloss using native Spark SQL only."""
    prob_arr = vector_to_array(F.col("probability"))
    pred_col = (F.array_position(prob_arr, F.array_max(prob_arr)) - F.lit(1)).cast("int")

    scored = pred_df.select(
        F.col(LABEL_COL).cast("int").alias("y_true"),
        pred_col.alias("y_pred"),
        prob_arr.alias("prob"),
    ).persist()

    try:
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for row in scored.groupBy("y_true", "y_pred").count().collect():
            y_t = int(row["y_true"])
            y_p = int(row["y_pred"])
            if 0 <= y_t < NUM_CLASSES and 0 <= y_p < NUM_CLASSES:
                cm[y_t, y_p] = int(row["count"])

        agg_row = scored.select(
            F.sum(
                -F.log(
                    F.greatest(
                        F.element_at(F.col("prob"), F.col("y_true") + F.lit(1)),
                        F.lit(LOGLOSS_EPS),
                    )
                )
            ).alias("logloss_sum"),
            F.count(F.lit(1)).alias("n"),
        ).first()
    finally:
        scored.unpersist()

    n = int(agg_row["n"]) if agg_row is not None else 0
    logloss_sum = float(agg_row["logloss_sum"]) if (agg_row is not None and agg_row["logloss_sum"] is not None) else 0.0
    return cm, logloss_sum, n


def evaluate_dataframe(
    model: PipelineModel,
    df: DataFrame,
) -> tuple[dict[str, Any], float, int]:
    """Run batch transform and compute locked classification metrics."""
    t0 = time.perf_counter()
    pred_df = model.transform(df)
    cm, logloss_sum, n = compute_aggregates(pred_df)
    wall_sec = time.perf_counter() - t0
    return metrics_from_confusion(cm, logloss_sum, n), wall_sec, n


def evaluate_saved_model(
    model_path: str | Path,
    df: DataFrame,
) -> tuple[dict[str, Any], float, int]:
    """Reload a saved PipelineModel and benchmark inference + evaluation."""
    model = PipelineModel.load(str(model_path))
    return evaluate_dataframe(model, df)
