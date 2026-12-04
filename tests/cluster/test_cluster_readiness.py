"""Live 7-node cluster readiness tests (excluded from default pytest runs)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import ray

from cern_colliderml_bigdata.common.config import load_config
from cern_colliderml_bigdata.spark_pipeline.session import build_session, stop_session, wait_for_executors

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.cluster
def test_ray_cluster_has_seven_nodes() -> None:
    os.environ.setdefault("RAY_AUTH_MODE", "disabled")
    ray.init(address="auto", ignore_reinit_error=True)
    alive = [n for n in ray.nodes() if n.get("Alive")]
    assert len(alive) == 7


@pytest.mark.cluster
def test_spark_cluster_has_seven_executors() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "dev_pu0.yaml")
    spark = build_session(cfg, kind="etl")
    try:
        count = wait_for_executors(spark, expected_executors=7, timeout_sec=60.0)
        assert count == 7
    finally:
        stop_session(spark)
