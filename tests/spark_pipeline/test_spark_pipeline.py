"""Unit tests for the Apache Spark pipeline (ETL, Train, Tune, Evaluate)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType

from cern_colliderml_bigdata.common.config import PipelineConfig, load_config
from cern_colliderml_bigdata.common.constants import (
    EVENT_COL,
    FEATURE_COLS,
    LABEL_COL,
    SPLIT_BOUNDS,
    SPLIT_NAMES,
)
from cern_colliderml_bigdata.common.metrics import (
    confusion_from_arrays,
    logloss_sum_from_arrays,
    metrics_from_confusion,
)
from cern_colliderml_bigdata.common.paths import discover_inputs, split_dir
from cern_colliderml_bigdata.spark_pipeline.etl import (
    compute_stats,
    run_etl,
    transform_tables,
)
from cern_colliderml_bigdata.spark_pipeline.evaluate import evaluate_saved_model
from cern_colliderml_bigdata.spark_pipeline.train import (
    build_train_val,
    fit_baseline,
    load_splits,
    to_spark_xgb_params,
)
from cern_colliderml_bigdata.spark_pipeline.tune import run_tune

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_test_cfg(tmp_path: Path, input_dir: Path) -> PipelineConfig:
    cfg_path = tmp_path / "test_spark.yaml"
    cfg_path.write_text(
        f"""
dataset:
  name: ttbar_pu0
  channel: ttbar
  pileup: pu0
  input_dir: {input_dir}
paths:
  processed_root: {tmp_path / 'processed'}
  results_root: {tmp_path / 'results'}
  ray_storage: {tmp_path / 'ray_results'}
  telemetry_root: {tmp_path / 'telemetry'}
cluster_file: {REPO_ROOT / 'configs' / 'cluster.yaml'}
expected_nodes: 1
local: true
etl:
  partitions_per_core: 1
  collect_stats: false
xgb:
  num_workers: 2
  cpus_per_worker: 1
  num_boost_round: 5
  early_stopping_rounds: 3
  grid:
    max_depth: [3, 5]
spark:
  master: local[2]
  driver_host: 127.0.0.1
  shuffle_partitions: 4
  local_cores: 2
""",
        encoding="utf-8",
    )
    return load_config(cfg_path)


def test_spark_param_mapping(tmp_path: Path) -> None:
    cfg = _make_test_cfg(tmp_path, tmp_path)
    params = to_spark_xgb_params(cfg, "cpu", overrides={"max_depth": 8})
    assert "objective" not in params
    assert "num_class" not in params
    assert "nthread" not in params
    assert params["random_state"] == 42
    assert params["n_estimators"] == 5
    assert params["max_depth"] == 8
    assert params["device"] == "cpu"


def test_spark_etl_no_udfs_matches_expected(
    spark_session, synthetic_dataset, tmp_path: Path
) -> None:
    input_dir, expected_rows = synthetic_dataset
    cfg = _make_test_cfg(tmp_path, input_dir)
    files = discover_inputs(input_dir, "ttbar", "pu0")

    tracks_df = spark_session.read.parquet(*[str(p) for p in files["tracks"]])
    particles_df = spark_session.read.parquet(*[str(p) for p in files["particles"]])
    transformed = transform_tables(tracks_df, particles_df)

    # Assert zero Python UDFs in Spark physical execution plan
    plan_str = transformed._jdf.queryExecution().executedPlan().toString()
    assert "BatchEvalPython" not in plan_str
    assert "ArrowEvalPython" not in plan_str
    assert "PythonUDF" not in plan_str

    for f in FEATURE_COLS:
        assert isinstance(transformed.schema[f].dataType, FloatType)
    assert isinstance(transformed.schema[LABEL_COL].dataType, IntegerType)

    out_dir = tmp_path / "processed_spark"
    run_etl(spark_session, cfg, files, out_dir)
    stats = compute_stats(spark_session, out_dir)
    assert stats["rows"] == {"train": 16, "val": 8, "test": 8}

    split_events: dict[str, set[int]] = {}
    actual_rows: list[dict] = []
    for sp in SPLIT_NAMES:
        tbl = pq.read_table(split_dir(out_dir, sp))
        evs = set(tbl[EVENT_COL].to_pylist())
        lo, hi = SPLIT_BOUNDS[sp]
        assert all(lo <= (ev % 100) < hi for ev in evs)
        split_events[sp] = evs
        for row in tbl.to_pylist():
            row["split"] = sp
            actual_rows.append(row)

    assert split_events["train"].isdisjoint(split_events["val"])
    assert split_events["train"].isdisjoint(split_events["test"])
    assert split_events["val"].isdisjoint(split_events["test"])

    key_fn = lambda r: (r["split"], r["event_id"], r["label"], round(r["d0"], 5))
    actual_sorted = sorted(actual_rows, key=key_fn)
    expected_sorted = sorted(expected_rows, key=key_fn)
    assert len(actual_sorted) == len(expected_sorted)
    for act, exp in zip(actual_sorted, expected_sorted, strict=True):
        assert act["label"] == exp["label"]
        assert act["event_id"] == exp["event_id"]
        for f in FEATURE_COLS:
            assert act[f] == pytest.approx(exp[f], rel=1e-6, abs=1e-6)


def test_spark_train_tune_and_evaluate(
    spark_session, synthetic_dataset, tmp_path: Path
) -> None:
    input_dir, _ = synthetic_dataset
    cfg = _make_test_cfg(tmp_path, input_dir)
    files = discover_inputs(input_dir, "ttbar", "pu0")
    out_dir = tmp_path / "processed_spark"
    run_etl(spark_session, cfg, files, out_dir)

    splits = load_splits(spark_session, out_dir)
    train_val = build_train_val(splits["train"], splits["val"]).cache()

    base_dir = tmp_path / "models" / "baseline"
    base_res = fit_baseline(cfg, "cpu", train_val, splits["val"], base_dir)
    reloaded = PipelineModel.load(base_res.model_path)
    assert reloaded.stages[-1].get_booster().num_boosted_rounds() >= 1

    best_dir = tmp_path / "models" / "best"
    tune_res = run_tune(cfg, "cpu", train_val, splits["val"], best_dir)
    assert len(tune_res.trials) == 2
    assert tune_res.best_val_mlogloss == min(t["val_mlogloss"] for t in tune_res.trials)
    train_val.unpersist()

    spark_metrics, _, n_eval = evaluate_saved_model(tune_res.best_model_path, splits["test"])
    assert n_eval == 8

    # Cross-check Spark SQL confusion matrix & logloss against NumPy on collected predictions
    best_model = PipelineModel.load(tune_res.best_model_path)
    pred_rows = best_model.transform(splits["test"]).select(LABEL_COL, "probability").collect()
    y_true = np.array([int(r[LABEL_COL]) for r in pred_rows], dtype=np.int64)
    proba = np.array([r["probability"].toArray() for r in pred_rows], dtype=np.float64)
    y_pred = np.argmax(proba, axis=1)
    np_metrics = metrics_from_confusion(
        confusion_from_arrays(y_true, y_pred),
        logloss_sum_from_arrays(y_true, proba),
        len(y_true),
    )
    assert spark_metrics["accuracy"] == pytest.approx(np_metrics["accuracy"])
    assert spark_metrics["macro_f1"] == pytest.approx(np_metrics["macro_f1"])
    assert spark_metrics["mlogloss"] == pytest.approx(np_metrics["mlogloss"])
    assert spark_metrics["confusion_matrix"] == np_metrics["confusion_matrix"]


def test_spark_missing_input_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_inputs(tmp_path / "missing_data", "ttbar", "pu0")
