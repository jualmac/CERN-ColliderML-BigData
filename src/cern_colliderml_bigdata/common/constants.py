"""Locked data contract, feature definitions, and XGBoost parameters."""

from __future__ import annotations

import itertools
import math
from typing import Any

FEATURE_COLS: list[str] = ["d0", "z0", "phi", "theta", "qop", "n_hits", "p", "pt", "eta"]
LABEL_COL: str = "label"
SPLIT_COL: str = "split"
EVENT_COL: str = "event_id"

TRACK_INPUT_COLS: list[str] = [
    "event_id",
    "majority_particle_id",
    "d0",
    "z0",
    "phi",
    "theta",
    "qop",
    "hit_ids",
]
PARTICLE_INPUT_COLS: list[str] = ["event_id", "particle_id", "pdg_id"]

NUM_CLASSES: int = 8
PDG_TO_LABEL: dict[int, int] = {
    211: 0,
    -211: 1,
    321: 2,
    -321: 3,
    2212: 4,
    -2212: 5,
    -11: 6,
    11: 7,
}
LABEL_TO_PDG: dict[int, int] = {v: k for k, v in PDG_TO_LABEL.items()}

SPLIT_BOUNDS: dict[str, tuple[int, int]] = {
    "train": (0, 70),
    "val": (70, 85),
    "test": (85, 100),
}
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

PI: float = math.pi
LOGLOSS_EPS: float = 1e-15

XGB_BASE_PARAMS: dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": NUM_CLASSES,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "max_bin": 256,
    "seed": 42,
}
NUM_BOOST_ROUND: int = 300
EARLY_STOPPING_ROUNDS: int = 20

PARAM_GRID: dict[str, list[Any]] = {
    "max_depth": [6, 8],
    "learning_rate": [0.05, 0.1],
    "min_child_weight": [1.0, 5.0],
}
SELECTION_METRIC: tuple[str, str] = ("val_mlogloss", "min")


def grid_configs(grid: dict[str, list[Any]] | None = None) -> list[dict[str, Any]]:
    """Return a deterministic list of hyperparameter dictionaries for grid search."""
    effective_grid = PARAM_GRID if grid is None else grid
    if not effective_grid:
        return [{}]
    keys = sorted(effective_grid.keys())
    value_lists = [effective_grid[k] for k in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*value_lists)]
