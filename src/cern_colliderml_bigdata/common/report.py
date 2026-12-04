"""Canonical benchmark report schema, builder, and validator."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import jsonschema

from cern_colliderml_bigdata.common.config import PipelineConfig, load_cluster_config

REQUIRED_STAGE_NAMES: tuple[str, ...] = (
    "startup",
    "etl",
    "stats",
    "train_baseline",
    "tune",
    "evaluate",
    "total",
)

_METRICS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "per_class",
        "mlogloss",
        "confusion_matrix",
    ],
    "properties": {
        "accuracy": {"type": "number"},
        "macro_f1": {"type": "number"},
        "weighted_f1": {"type": "number"},
        "macro_precision": {"type": "number"},
        "macro_recall": {"type": "number"},
        "mlogloss": {"type": "number"},
        "per_class": {"type": "object"},
        "confusion_matrix": {
            "type": "array",
            "minItems": 8,
            "maxItems": 8,
            "items": {
                "type": "array",
                "minItems": 8,
                "maxItems": 8,
                "items": {"type": "integer"},
            },
        },
    },
}

REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "schema_version",
        "framework",
        "versions",
        "run_id",
        "repetition",
        "git_commit",
        "config_file",
        "config_sha256",
        "variant",
        "dataset",
        "cluster",
        "data_stats",
        "stages",
        "throughput",
        "models",
    ],
    "properties": {
        "schema_version": {"type": "integer", "const": 1},
        "framework": {"type": "string", "enum": ["ray", "spark"]},
        "versions": {
            "type": "object",
            "required": ["framework", "xgboost", "python", "java"],
            "properties": {
                "framework": {"type": "string"},
                "xgboost": {"type": "string"},
                "python": {"type": "string"},
                "java": {"type": ["string", "null"]},
            },
        },
        "run_id": {"type": "string", "minLength": 1},
        "repetition": {"type": "integer", "minimum": 1},
        "git_commit": {"type": ["string", "null"]},
        "config_file": {"type": "string"},
        "config_sha256": {"type": "string"},
        "variant": {"type": "string", "enum": ["cpu", "gpu"]},
        "dataset": {
            "type": "object",
            "required": ["name", "input_dir", "n_files", "bytes", "events"],
            "properties": {
                "name": {"type": "string"},
                "input_dir": {"type": "string"},
                "n_files": {
                    "type": "object",
                    "required": ["tracks", "particles"],
                    "properties": {
                        "tracks": {"type": "integer", "minimum": 0},
                        "particles": {"type": "integer", "minimum": 0},
                    },
                },
                "bytes": {"type": "integer", "minimum": 0},
                "events": {"type": "integer", "minimum": 0},
            },
        },
        "cluster": {
            "type": "object",
            "required": ["nodes", "xgb_num_workers", "xgb_cpus_per_worker"],
            "properties": {
                "nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["host", "cpus", "memory_gb", "gpus"],
                        "properties": {
                            "host": {"type": "string"},
                            "cpus": {"type": "integer"},
                            "memory_gb": {"type": "number"},
                            "gpus": {"type": "integer"},
                        },
                    },
                },
                "xgb_num_workers": {"type": "integer", "minimum": 1},
                "xgb_cpus_per_worker": {"type": "integer", "minimum": 1},
            },
        },
        "data_stats": {
            "type": "object",
            "required": ["rows", "class_counts"],
            "properties": {
                "rows": {
                    "type": "object",
                    "required": ["train", "val", "test"],
                    "properties": {
                        "train": {"type": "integer", "minimum": 0},
                        "val": {"type": "integer", "minimum": 0},
                        "test": {"type": "integer", "minimum": 0},
                    },
                },
                "class_counts": {
                    "type": "object",
                    "required": ["train", "val", "test"],
                    "properties": {
                        "train": {"type": "array", "minItems": 8, "maxItems": 8, "items": {"type": "integer"}},
                        "val": {"type": "array", "minItems": 8, "maxItems": 8, "items": {"type": "integer"}},
                        "test": {"type": "array", "minItems": 8, "maxItems": 8, "items": {"type": "integer"}},
                    },
                },
            },
        },
        "stages": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "start_ts", "end_ts", "wall_sec"],
                "properties": {
                    "name": {"type": "string"},
                    "start_ts": {"type": "number"},
                    "end_ts": {"type": "number"},
                    "wall_sec": {"type": "number", "minimum": 0},
                },
            },
        },
        "throughput": {
            "type": "object",
            "required": ["etl_rows_per_sec", "train_rows_per_sec", "inference_rows_per_sec"],
            "properties": {
                "etl_rows_per_sec": {"type": "number"},
                "train_rows_per_sec": {"type": "number"},
                "inference_rows_per_sec": {"type": "number"},
            },
        },
        "models": {
            "type": "object",
            "required": ["baseline", "tuned"],
            "properties": {
                "baseline": {
                    "type": "object",
                    "required": ["params", "best_iteration", "metrics"],
                    "properties": {
                        "params": {"type": "object"},
                        "best_iteration": {"type": "integer"},
                        "metrics": {
                            "type": "object",
                            "required": ["val", "test"],
                            "properties": {"val": _METRICS_SCHEMA, "test": _METRICS_SCHEMA},
                        },
                    },
                },
                "tuned": {
                    "type": "object",
                    "required": ["params", "best_iteration", "trials", "metrics"],
                    "properties": {
                        "params": {"type": "object"},
                        "best_iteration": {"type": "integer"},
                        "trials": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["params", "val_mlogloss", "wall_sec"],
                                "properties": {
                                    "params": {"type": "object"},
                                    "val_mlogloss": {"type": "number"},
                                    "wall_sec": {"type": "number"},
                                },
                            },
                        },
                        "metrics": {
                            "type": "object",
                            "required": ["val", "test"],
                            "properties": {"val": _METRICS_SCHEMA, "test": _METRICS_SCHEMA},
                        },
                    },
                },
            },
        },
        "extras": {"type": "object"},
    },
}


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def _java_version() -> str | None:
    try:
        proc = subprocess.run(
            ["java", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        output = (proc.stderr or proc.stdout).strip().splitlines()
        return output[0] if output else None
    except OSError:
        return None


def collect_versions(framework: str) -> dict[str, str | None]:
    """Collect framework, XGBoost, Python, and Java versions."""
    fw_pkg = "ray" if framework == "ray" else "pyspark"
    return {
        "framework": _pkg_version(fw_pkg),
        "xgboost": _pkg_version("xgboost"),
        "python": platform.python_version(),
        "java": _java_version() if framework == "spark" else None,
    }


def get_git_commit() -> str | None:
    """Return current git HEAD commit hash, or None outside a git checkout."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return None


def make_run_id(framework: str, dataset_name: str, variant: str, repetition: int) -> str:
    """Create a deterministic human-readable run identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{framework}-{dataset_name}-{variant}-r{repetition}-{stamp}"


def cluster_metadata(cfg: PipelineConfig) -> dict[str, Any]:
    """Build the cluster block for report.json."""
    if cfg.local:
        nodes = [
            {
                "host": platform.node() or "localhost",
                "cpus": cfg.spark.local_cores,
                "memory_gb": 0.0,
                "gpus": 1 if cfg.variant == "gpu" else 0,
            }
        ]
    else:
        nodes = load_cluster_config(cfg.cluster_file).to_report_nodes()

    return {
        "nodes": nodes,
        "xgb_num_workers": cfg.xgb.num_workers,
        "xgb_cpus_per_worker": cfg.xgb.cpus_per_worker,
    }


def build_report(
    *,
    framework: str,
    cfg: PipelineConfig,
    run_id: str,
    repetition: int,
    dataset_fingerprint: dict[str, Any],
    data_stats: dict[str, Any],
    stages: list[dict[str, Any]],
    throughput: dict[str, float],
    models: dict[str, Any],
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a benchmark report dictionary conforming to REPORT_SCHEMA."""
    report: dict[str, Any] = {
        "schema_version": 1,
        "framework": framework,
        "versions": collect_versions(framework),
        "run_id": run_id,
        "repetition": repetition,
        "git_commit": get_git_commit(),
        "config_file": cfg.config_file,
        "config_sha256": cfg.config_sha256,
        "variant": cfg.variant,
        "dataset": {
            "name": cfg.dataset.name,
            "input_dir": cfg.dataset.input_dir,
            **dataset_fingerprint,
        },
        "cluster": cluster_metadata(cfg),
        "data_stats": data_stats,
        "stages": stages,
        "throughput": throughput,
        "models": models,
    }
    if extras:
        report["extras"] = extras
    return report


def validate_report(report: dict[str, Any], *, require_all_stages: bool = True) -> None:
    """Validate report against JSON schema and required pipeline stages."""
    jsonschema.validate(instance=report, schema=REPORT_SCHEMA)
    if require_all_stages:
        present = {stage["name"] for stage in report["stages"]}
        missing = sorted(set(REQUIRED_STAGE_NAMES) - present)
        if missing:
            raise ValueError(f"Report is missing required stage records: {missing}")


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    """Validate and write report JSON to disk."""
    validate_report(report)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out_path
