"""Framework-agnostic classification metrics computed from distributed aggregates."""

from __future__ import annotations

from typing import Any

import numpy as np

from cern_colliderml_bigdata.common.constants import (
    LABEL_TO_PDG,
    LOGLOSS_EPS,
    NUM_CLASSES,
)


def confusion_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Build a (num_classes, num_classes) integer confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)
    encoded = y_t * num_classes + y_p
    counts = np.bincount(encoded, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes).astype(np.int64)


def logloss_sum_from_arrays(
    y_true: np.ndarray,
    proba: np.ndarray,
    eps: float = LOGLOSS_EPS,
) -> float:
    """Return summed negative log-likelihood over a batch of probabilities."""
    y_t = np.asarray(y_true, dtype=np.int64)
    if y_t.size == 0:
        return 0.0
    probs = np.asarray(proba, dtype=np.float64)
    p_true = probs[np.arange(y_t.shape[0]), y_t]
    p_clipped = np.clip(p_true, eps, 1.0)
    return float(-np.log(p_clipped).sum())


def metrics_from_confusion(
    cm: np.ndarray,
    logloss_sum: float,
    n: int,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted F1, precision/recall, per-class stats, and logloss."""
    mat = np.asarray(cm, dtype=np.int64)
    if mat.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(f"Expected {(NUM_CLASSES, NUM_CLASSES)} confusion matrix, got {mat.shape}.")

    tp = np.diag(mat).astype(np.float64)
    fp = mat.sum(axis=0).astype(np.float64) - tp
    fn = mat.sum(axis=1).astype(np.float64) - tp
    support = mat.sum(axis=1).astype(np.int64)

    precision = np.divide(tp, tp + fp, out=np.zeros(NUM_CLASSES, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(NUM_CLASSES, dtype=np.float64), where=(tp + fn) > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros(NUM_CLASSES, dtype=np.float64), where=denom > 0)

    total = int(n)
    accuracy = float(tp.sum() / total) if total > 0 else 0.0
    weighted_f1 = float(np.sum(f1 * support) / total) if total > 0 else 0.0
    mlogloss = float(logloss_sum / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, float | int]] = {}
    for label_idx in range(NUM_CLASSES):
        pdg_key = str(LABEL_TO_PDG[label_idx])
        per_class[pdg_key] = {
            "precision": float(precision[label_idx]),
            "recall": float(recall[label_idx]),
            "f1": float(f1[label_idx]),
            "support": int(support[label_idx]),
        }

    return {
        "accuracy": accuracy,
        "macro_f1": float(f1.mean()),
        "weighted_f1": weighted_f1,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "per_class": per_class,
        "mlogloss": mlogloss,
        "confusion_matrix": mat.tolist(),
    }
