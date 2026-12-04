"""Distributed XGBoost training via PySpark MLlib Pipeline and SparkXGBClassifier."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from xgboost.spark import SparkXGBClassifier

from cern_colliderml_bigdata.common.config import PipelineConfig
from cern_colliderml_bigdata.common.constants import (
    FEATURE_COLS,
    LABEL_COL,
    SPLIT_NAMES,
    XGB_BASE_PARAMS,
)
from cern_colliderml_bigdata.common.paths import split_dir


@dataclass(frozen=True)
class SparkFitResult:
    """Result summary returned by one Spark MLlib Pipeline XGBoost fit."""

    params: dict[str, Any]
    best_iteration: int
    val_mlogloss: float
    wall_sec: float
    model_path: str


def to_spark_xgb_params(
    cfg: PipelineConfig,
    variant: str,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate locked XGB_BASE_PARAMS into SparkXGBClassifier keyword arguments."""
    merged = dict(XGB_BASE_PARAMS)
    if overrides:
        merged.update(overrides)

    # SparkXGBClassifier infers multi:softprob + num_class from data and sets nthread=spark.task.cpus.
    merged.pop("objective", None)
    merged.pop("num_class", None)
    merged.pop("nthread", None)
    seed = merged.pop("seed", 42)

    merged["random_state"] = int(seed)
    merged["n_estimators"] = int(cfg.xgb.num_boost_round)
    merged["early_stopping_rounds"] = int(cfg.xgb.early_stopping_rounds)
    merged["num_workers"] = int(cfg.xgb.num_workers)
    merged["device"] = "cuda" if variant == "gpu" else "cpu"
    return merged


def make_pipeline(xgb_params: dict[str, Any]) -> tuple[Pipeline, SparkXGBClassifier]:
    """Construct the VectorAssembler + SparkXGBClassifier MLlib Pipeline."""
    assembler = VectorAssembler(
        inputCols=FEATURE_COLS,
        outputCol="features",
        handleInvalid="error",
    )
    classifier = SparkXGBClassifier(
        features_col="features",
        label_col=LABEL_COL,
        validation_indicator_col="is_val",
        **xgb_params,
    )
    return Pipeline(stages=[assembler, classifier]), classifier


def load_splits(spark: SparkSession, proc_dir: Path) -> dict[str, DataFrame]:
    """Load materialized train, val, and test DataFrames from Hive split directories."""
    return {
        name: spark.read.parquet(str(split_dir(proc_dir, name))).select(
            *FEATURE_COLS, LABEL_COL
        )
        for name in SPLIT_NAMES
    }


def build_train_val(train_df: DataFrame, val_df: DataFrame) -> DataFrame:
    """Union train and val DataFrames with boolean `is_val` validation indicator."""
    return train_df.withColumn("is_val", F.lit(False)).unionByName(
        val_df.withColumn("is_val", F.lit(True))
    )


def extract_booster_info(
    pipeline_model: PipelineModel,
    val_df: DataFrame | None = None,
) -> tuple[int, float]:
    """Extract best_iteration and validation mlogloss from a fitted SparkXGBClassifierModel."""
    from cern_colliderml_bigdata.spark_pipeline.evaluate import evaluate_dataframe

    xgb_model = pipeline_model.stages[-1]
    booster = xgb_model.get_booster()
    best_iter = int(getattr(booster, "best_iteration", booster.num_boosted_rounds() - 1))
    best_score = getattr(booster, "best_score", None)
    if best_score is not None:
        return best_iter, float(best_score)

    if val_df is None:
        raise ValueError("Booster lacks best_score and val_df was not provided as fallback.")
    metrics, _, _ = evaluate_dataframe(pipeline_model, val_df)
    return best_iter, float(metrics["mlogloss"])


def fit_baseline(
    cfg: PipelineConfig,
    variant: str,
    train_val_df: DataFrame,
    val_df: DataFrame,
    model_out_dir: Path,
    overrides: dict[str, Any] | None = None,
) -> SparkFitResult:
    """Fit a single Spark MLlib XGBoost Pipeline and persist it to `model_out_dir`."""
    xgb_params = to_spark_xgb_params(cfg, variant, overrides=overrides)
    pipeline, _ = make_pipeline(xgb_params)

    t0 = time.perf_counter()
    model = pipeline.fit(train_val_df)
    wall_sec = time.perf_counter() - t0

    best_iter, val_mlogloss = extract_booster_info(model, val_df=val_df)
    model_out_dir.parent.mkdir(parents=True, exist_ok=True)
    model.write().overwrite().save(str(model_out_dir))

    return SparkFitResult(
        params=xgb_params,
        best_iteration=best_iter,
        val_mlogloss=val_mlogloss,
        wall_sec=wall_sec,
        model_path=str(model_out_dir),
    )
