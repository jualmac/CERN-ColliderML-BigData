"""Typed YAML configuration loaders for benchmark and cluster configs."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from cern_colliderml_bigdata.common.constants import (
    EARLY_STOPPING_ROUNDS,
    NUM_BOOST_ROUND,
    PARAM_GRID,
)


@dataclass(frozen=True)
class NodeSpec:
    """Hardware and framework cap specification for one cluster node."""

    host: str
    ip: str
    cpus: int
    mem_limit: str
    ray_memory_gb: float
    ray_object_store_gb: float
    ray_shm_size: str
    spark_worker_memory: str
    gpus: int = 0


@dataclass(frozen=True)
class ClusterConfig:
    """Topology and per-node resource limits across the 7-node cluster."""

    head: str
    master_ip: str
    nodes: list[NodeSpec]

    @property
    def total_cpus(self) -> int:
        return sum(node.cpus for node in self.nodes)

    def to_report_nodes(self) -> list[dict[str, Any]]:
        return [
            {
                "host": node.host,
                "cpus": node.cpus,
                "memory_gb": float(node.ray_memory_gb + node.ray_object_store_gb),
                "gpus": node.gpus,
            }
            for node in self.nodes
        ]


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    channel: str
    pileup: str
    input_dir: str


@dataclass(frozen=True)
class PathsConfig:
    processed_root: str = "/data/processed"
    results_root: str = "/data/results"
    ray_storage: str = "/data/ray_results"
    telemetry_root: str = "/data/telemetry"


@dataclass(frozen=True)
class ETLConfig:
    partitions_per_core: int = 3
    collect_stats: bool = False


@dataclass(frozen=True)
class XGBConfig:
    num_workers: int = 7
    cpus_per_worker: int = 3
    num_boost_round: int = NUM_BOOST_ROUND
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS
    grid: dict[str, list[Any]] = field(default_factory=lambda: dict(PARAM_GRID))


@dataclass(frozen=True)
class RayConfig:
    address: str = "auto"
    placement_strategy: str = "STRICT_SPREAD"
    inference_actors: int = 7
    join_partitions: int | None = None


@dataclass(frozen=True)
class SparkConfig:
    master: str = "spark://100.106.57.105:7077"
    driver_host: str = "100.106.57.105"
    driver_port: int = 7078
    blockmanager_port: int = 7079
    driver_memory: str = "4g"
    executor_cores: int = 3
    etl_executor_memory: str = "1g"
    train_executor_memory: str = "768m"
    shuffle_partitions: int = 64
    local_dir: str = "/scratch/spark"
    event_log_dir: str = "/data/spark-events"
    local_cores: int = 4


@dataclass(frozen=True)
class PipelineConfig:
    """Unified runtime configuration shared by both Ray and Spark pipelines."""

    dataset: DatasetConfig
    paths: PathsConfig
    cluster_file: str
    expected_nodes: int
    local: bool
    etl: ETLConfig
    xgb: XGBConfig
    ray: RayConfig
    spark: SparkConfig
    config_file: str
    config_sha256: str
    variant: str = "cpu"


def load_cluster_config(path: str | Path) -> ClusterConfig:
    """Load cluster node specifications from a YAML file."""
    cluster_path = Path(path)
    raw = yaml.safe_load(cluster_path.read_text(encoding="utf-8"))
    nodes = [NodeSpec(**entry) for entry in raw["nodes"]]
    return ClusterConfig(head=raw["head"], master_ip=raw["master_ip"], nodes=nodes)


def load_config(
    path: str | Path,
    *,
    variant: str = "cpu",
    collect_stats: bool = False,
) -> PipelineConfig:
    """Load unified benchmark YAML config and apply CLI overrides."""
    if variant not in ("cpu", "gpu"):
        raise ValueError(f"Unsupported variant {variant!r}; expected 'cpu' or 'gpu'.")

    cfg_path = Path(path)
    raw_bytes = cfg_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = yaml.safe_load(raw_bytes.decode("utf-8"))

    ds_raw = dict(raw["dataset"])
    env_input = os.environ.get("COLLIDERML_INPUT_DIR", "").strip()
    if env_input:
        ds_raw["input_dir"] = env_input
    ds_raw["input_dir"] = os.path.expanduser(str(ds_raw["input_dir"]))

    etl_raw = dict(raw.get("etl", {}))
    if collect_stats:
        etl_raw["collect_stats"] = True

    xgb_raw = dict(raw.get("xgb", {}))
    ray_raw = dict(raw.get("ray", {}))
    spark_raw = dict(raw.get("spark", {}))
    is_local = bool(raw.get("local", False))

    xgb_cfg = XGBConfig(**xgb_raw)
    ray_cfg = RayConfig(**ray_raw)

    if variant == "gpu":
        if is_local:
            gpu_workers = 1
        else:
            cluster_path = Path(str(raw.get("cluster_file", "configs/cluster.yaml")))
            if not cluster_path.is_absolute() and not cluster_path.exists():
                cluster_path = cfg_path.resolve().parent.parent / cluster_path
            if cluster_path.exists():
                gpu_workers = max(1, sum(n.gpus for n in load_cluster_config(cluster_path).nodes))
            else:
                gpu_workers = 2
        xgb_cfg = XGBConfig(
            num_workers=gpu_workers,
            cpus_per_worker=xgb_cfg.cpus_per_worker,
            num_boost_round=xgb_cfg.num_boost_round,
            early_stopping_rounds=xgb_cfg.early_stopping_rounds,
            grid=xgb_cfg.grid,
        )
        ray_cfg = RayConfig(
            address=ray_cfg.address,
            placement_strategy=ray_cfg.placement_strategy,
            inference_actors=min(ray_cfg.inference_actors, gpu_workers),
            join_partitions=ray_cfg.join_partitions,
        )

    return PipelineConfig(
        dataset=DatasetConfig(**ds_raw),
        paths=PathsConfig(**raw.get("paths", {})),
        cluster_file=str(raw.get("cluster_file", "configs/cluster.yaml")),
        expected_nodes=int(raw.get("expected_nodes", 7)),
        local=is_local,
        etl=ETLConfig(**etl_raw),
        xgb=xgb_cfg,
        ray=ray_cfg,
        spark=SparkConfig(**spark_raw),
        config_file=str(cfg_path),
        config_sha256=sha256,
        variant=variant,
    )


def effective_total_cpus(cfg: PipelineConfig) -> int:
    """Return total cluster CPUs (or local core count when running locally)."""
    if cfg.local:
        return max(1, int(cfg.spark.local_cores))
    cluster = load_cluster_config(cfg.cluster_file)
    return max(1, cluster.total_cpus)
