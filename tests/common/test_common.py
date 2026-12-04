"""Unit tests for shared contract modules and no-pull static guard."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from jsonschema import ValidationError
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score

from cern_colliderml_bigdata.common.config import load_cluster_config, load_config
from cern_colliderml_bigdata.common.constants import (
    FEATURE_COLS,
    LABEL_TO_PDG,
    NUM_CLASSES,
    PDG_TO_LABEL,
    grid_configs,
)
from cern_colliderml_bigdata.common.metrics import (
    confusion_from_arrays,
    logloss_sum_from_arrays,
    metrics_from_confusion,
)
from cern_colliderml_bigdata.common.paths import discover_inputs, fingerprint_inputs
from cern_colliderml_bigdata.common.report import (
    REQUIRED_STAGE_NAMES,
    build_report,
    validate_report,
)
from cern_colliderml_bigdata.common.timing import StageTimer

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_constants_locked() -> None:
    assert FEATURE_COLS == ["d0", "z0", "phi", "theta", "qop", "n_hits", "p", "pt", "eta"]
    assert len(PDG_TO_LABEL) == NUM_CLASSES == 8
    assert sorted(PDG_TO_LABEL.values()) == list(range(8))
    for pdg, label in PDG_TO_LABEL.items():
        assert LABEL_TO_PDG[label] == pdg
    assert len(grid_configs()) == 8


def test_metrics_match_sklearn_and_edge_cases() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, NUM_CLASSES, size=200)
    # Leave class 3 absent from predictions and class 6 absent from truth
    y_true[y_true == 6] = 0
    logits = rng.normal(size=(200, NUM_CLASSES))
    logits[:, 3] = -20.0
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    proba = exp_l / exp_l.sum(axis=1, keepdims=True)
    y_pred = np.argmax(proba, axis=1)

    cm = confusion_from_arrays(y_true, y_pred)
    ll_sum = logloss_sum_from_arrays(y_true, proba)
    res = metrics_from_confusion(cm, ll_sum, len(y_true))

    labels = list(range(NUM_CLASSES))
    assert res["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert res["macro_f1"] == pytest.approx(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert res["weighted_f1"] == pytest.approx(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )
    assert res["macro_precision"] == pytest.approx(
        precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert res["macro_recall"] == pytest.approx(
        recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    assert res["mlogloss"] == pytest.approx(log_loss(y_true, proba, labels=labels))
    assert res["per_class"]["-11"]["support"] == 0
    assert res["per_class"]["-321"]["f1"] == 0.0

    # Perfect predictions
    eye_cm = np.eye(NUM_CLASSES, dtype=np.int64) * 5
    perfect = metrics_from_confusion(eye_cm, 0.0, 40)
    assert perfect["accuracy"] == 1.0
    assert perfect["macro_f1"] == 1.0

    # All-wrong predictions
    wrong_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    wrong_cm[0, 1] = 10
    wrong = metrics_from_confusion(wrong_cm, 25.0, 10)
    assert wrong["accuracy"] == 0.0
    assert wrong["macro_f1"] == 0.0


def test_timing_records_and_exception_safety() -> None:
    timer = StageTimer()
    with timer.stage("startup"):
        pass
    with pytest.raises(RuntimeError):
        with timer.stage("etl"):
            raise RuntimeError("boom")
    records = timer.to_list()
    assert [r["name"] for r in records] == ["startup", "etl"]
    assert records[0]["start_ts"] <= records[0]["end_ts"]
    assert records[1]["wall_sec"] >= 0.0


def test_report_schema_validation(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "local_smoke.yaml")
    cm = np.eye(NUM_CLASSES, dtype=np.int64) * 2
    m = metrics_from_confusion(cm, 1.6, 16)
    stages = [
        {"name": name, "start_ts": float(i), "end_ts": float(i) + 0.5, "wall_sec": 0.5}
        for i, name in enumerate(REQUIRED_STAGE_NAMES)
    ]
    report = build_report(
        framework="ray",
        cfg=cfg,
        run_id="ray-test-r1",
        repetition=1,
        dataset_fingerprint={"n_files": {"tracks": 1, "particles": 1}, "bytes": 100, "events": 10},
        data_stats={
            "rows": {"train": 16, "val": 8, "test": 8},
            "class_counts": {"train": [2] * 8, "val": [1] * 8, "test": [1] * 8},
        },
        stages=stages,
        throughput={"etl_rows_per_sec": 10.0, "train_rows_per_sec": 10.0, "inference_rows_per_sec": 10.0},
        models={
            "baseline": {"params": {}, "best_iteration": 5, "metrics": {"val": m, "test": m}},
            "tuned": {
                "params": {},
                "best_iteration": 5,
                "trials": [{"params": {}, "val_mlogloss": 0.1, "wall_sec": 1.0}],
                "metrics": {"val": m, "test": m},
            },
        },
    )
    validate_report(report)

    broken = dict(report)
    broken["stages"] = stages[:-1]
    with pytest.raises(ValueError, match="missing required stage"):
        validate_report(broken)

    bad_schema = dict(report)
    bad_schema["framework"] = "dask"
    with pytest.raises(ValidationError):
        validate_report(bad_schema)


def test_paths_discovery_and_fingerprint(synthetic_dataset, tmp_path: Path) -> None:
    root, _ = synthetic_dataset
    files = discover_inputs(root, "ttbar", "pu0")
    assert len(files["tracks"]) == 1
    assert len(files["particles"]) == 1
    fp = fingerprint_inputs(files)
    assert fp["events"] == 8
    assert fp["bytes"] > 0

    with pytest.raises(FileNotFoundError, match="./scripts/sample_ttbar_pu0.sh"):
        discover_inputs(tmp_path / "does_not_exist", "ttbar", "pu0")


def test_cluster_config_multiples_of_three() -> None:
    cluster = load_cluster_config(REPO_ROOT / "configs" / "cluster.yaml")
    assert len(cluster.nodes) == 7
    assert cluster.total_cpus == 63
    assert all(n.cpus % 3 == 0 for n in cluster.nodes)


def test_no_colliderml_pull_in_pipelines() -> None:
    src_pkg = REPO_ROOT / "src" / "cern_colliderml_bigdata"
    for sub in ("common", "ray_pipeline", "spark_pipeline", "monitor"):
        for py_file in (src_pkg / sub).rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("colliderml"), f"{py_file} imports colliderml"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("colliderml"), f"{py_file} imports colliderml"
            assert "colliderml download" not in source
