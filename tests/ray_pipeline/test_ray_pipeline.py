"""Unit tests for the Ray pipeline (ETL, Train, Tune, Evaluate)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray.data

from cern_colliderml_bigdata.common.config import PipelineConfig, load_config
from cern_colliderml_bigdata.common.constants import (
    EVENT_COL,
    FEATURE_COLS,
    LABEL_COL,
    NUM_CLASSES,
    SPLIT_BOUNDS,
    SPLIT_NAMES,
)
from cern_colliderml_bigdata.common.metrics import (
    confusion_from_arrays,
    logloss_sum_from_arrays,
    metrics_from_confusion,
)
from cern_colliderml_bigdata.common.paths import discover_inputs, split_dir
from cern_colliderml_bigdata.ray_pipeline.etl import (
    compute_stats,
    engineer_features_batch,
    explode_and_filter_particles_batch,
    explode_particles_batch,
    explode_tracks_batch,
    run_etl,
)
from cern_colliderml_bigdata.ray_pipeline.evaluate import evaluate_split_dir
from cern_colliderml_bigdata.ray_pipeline.train import fit_xgb, load_booster
from cern_colliderml_bigdata.ray_pipeline.tune import run_tune

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_test_cfg(tmp_path: Path, input_dir: Path) -> PipelineConfig:
    base = load_config(REPO_ROOT / "configs" / "local_smoke.yaml")
    # Build an isolated copy under tmp_path with fast 5-round XGBoost
    cfg_path = tmp_path / "test_ray.yaml"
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
ray:
  address: local
  placement_strategy: PACK
  inference_actors: 1
  join_partitions: 2
spark:
  local_cores: 2
""",
        encoding="utf-8",
    )
    return load_config(cfg_path)


def test_explode_alignment_raises_on_mismatch() -> None:
    bad_tracks = pa.table(
        {
            "event_id": pa.array([1], type=pa.uint32()),
            "majority_particle_id": pa.array([[10, 11]], type=pa.list_(pa.uint64())),
            "d0": pa.array([[0.1]], type=pa.list_(pa.float32())),  # mismatched length
            "z0": pa.array([[0.1, 0.2]], type=pa.list_(pa.float32())),
            "phi": pa.array([[0.1, 0.2]], type=pa.list_(pa.float32())),
            "theta": pa.array([[1.0, 1.0]], type=pa.list_(pa.float32())),
            "qop": pa.array([[0.2, 0.2]], type=pa.list_(pa.float32())),
            "hit_ids": pa.array([[[1, 2], [3]]], type=pa.list_(pa.list_(pa.uint32()))),
        }
    )
    with pytest.raises(ValueError, match="Mismatched list lengths"):
        explode_tracks_batch(bad_tracks)

    good_particles = pa.table(
        {
            "event_id": pa.array([1], type=pa.uint32()),
            "particle_id": pa.array([[10, 11]], type=pa.list_(pa.uint64())),
            "pdg_id": pa.array([[211, -211]], type=pa.list_(pa.int64())),
        }
    )
    exp_p = explode_particles_batch(good_particles)
    assert exp_p.num_rows == 2

    mixed_particles = pa.table(
        {
            "event_id": pa.array([1], type=pa.uint32()),
            "particle_id": pa.array([[10, 11, 12]], type=pa.list_(pa.uint64())),
            "pdg_id": pa.array([[211, 22, -2212]], type=pa.list_(pa.int64())),
        }
    )
    filt_p = explode_and_filter_particles_batch(mixed_particles)
    assert filt_p.num_rows == 2
    assert filt_p.schema.field("pdg_id").type == pa.int16()
    assert filt_p["pdg_id"].to_pylist() == [211, -2212]


def test_ray_etl_matches_expected_and_schema(
    ray_session, synthetic_dataset, tmp_path: Path
) -> None:
    input_dir, expected_rows = synthetic_dataset
    cfg = _make_test_cfg(tmp_path, input_dir)
    files = discover_inputs(input_dir, "ttbar", "pu0")
    out_dir = tmp_path / "processed_ray"

    run_etl(cfg, files, out_dir)
    stats = compute_stats(out_dir)
    assert sum(stats["rows"].values()) == len(expected_rows)
    assert stats["rows"] == {"train": 16, "val": 8, "test": 8}

    split_events: dict[str, set[int]] = {}
    actual_rows: list[dict] = []
    for sp in SPLIT_NAMES:
        tbl = pq.read_table(split_dir(out_dir, sp))
        assert tbl.column_names == [*FEATURE_COLS, LABEL_COL, EVENT_COL]
        for f in FEATURE_COLS:
            assert tbl.schema.field(f).type == pa.float32()
        assert tbl.schema.field(LABEL_COL).type == pa.int32()
        assert "majority_particle_id" not in tbl.column_names
        assert "particle_id" not in tbl.column_names
        assert "pdg_id" not in tbl.column_names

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


def test_ray_train_tune_and_evaluate(
    ray_session, synthetic_dataset, tmp_path: Path
) -> None:
    input_dir, _ = synthetic_dataset
    cfg = _make_test_cfg(tmp_path, input_dir)
    files = discover_inputs(input_dir, "ttbar", "pu0")
    out_dir = tmp_path / "processed_ray"
    run_etl(cfg, files, out_dir)

    train_s = split_dir(out_dir, "train")
    val_s = split_dir(out_dir, "val")
    test_s = split_dir(out_dir, "test")

    fit_res = fit_xgb(cfg, "cpu", train_s, val_s, "unit-run", "baseline")
    booster, meta = load_booster(fit_res.checkpoint_path)
    assert booster.num_boosted_rounds() >= 1
    assert meta["best_iteration"] == fit_res.best_iteration

    # Tune 2-config grid on 2-CPU ray_session (proves {"CPU": 0} trial driver doesn't deadlock)
    tune_res = run_tune(cfg, "cpu", train_s, val_s, "unit-run")
    assert len(tune_res.trials) == 2
    assert tune_res.best_val_mlogloss == min(t["val_mlogloss"] for t in tune_res.trials)

    # Evaluate and cross-check distributed aggregates against direct booster prediction
    ray_metrics, _, n_eval = evaluate_split_dir(test_s, tune_res.best_checkpoint_path, cfg, "cpu")
    assert n_eval == 8

    import xgboost as xgb

    test_df = pq.read_table(test_s).to_pandas()
    best_bst, _ = load_booster(tune_res.best_checkpoint_path)
    proba = best_bst.predict(xgb.DMatrix(test_df[FEATURE_COLS], feature_names=FEATURE_COLS))
    y_true = test_df[LABEL_COL].to_numpy(dtype=np.int64)
    y_pred = np.argmax(proba, axis=1)
    np_metrics = metrics_from_confusion(
        confusion_from_arrays(y_true, y_pred),
        logloss_sum_from_arrays(y_true, proba),
        len(y_true),
    )
    assert ray_metrics["accuracy"] == pytest.approx(np_metrics["accuracy"])
    assert ray_metrics["macro_f1"] == pytest.approx(np_metrics["macro_f1"])
    assert ray_metrics["mlogloss"] == pytest.approx(np_metrics["mlogloss"])
    assert ray_metrics["confusion_matrix"] == np_metrics["confusion_matrix"]


def test_ray_missing_input_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_inputs(tmp_path / "missing_data", "ttbar", "pu0")
