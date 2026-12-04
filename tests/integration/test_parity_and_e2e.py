"""Integration tests: cross-framework ETL parity and local end-to-end smoke runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cern_colliderml_bigdata.common.config import load_config
from cern_colliderml_bigdata.common.constants import EVENT_COL, FEATURE_COLS, LABEL_COL, SPLIT_NAMES
from cern_colliderml_bigdata.common.paths import discover_inputs, split_dir
from cern_colliderml_bigdata.common.report import validate_report
from cern_colliderml_bigdata.ray_pipeline.etl import run_etl as run_ray_etl
from cern_colliderml_bigdata.spark_pipeline.etl import run_etl as run_spark_etl
from tests.oracle_polars import run_polars_oracle

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_etl_cross_framework_and_polars_parity(
    ray_session, spark_session, sample_input_dir: Path, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "parity.yaml"
    cfg_path.write_text(
        f"""
dataset:
  name: ttbar_pu0
  channel: ttbar
  pileup: pu0
  input_dir: {sample_input_dir}
paths:
  processed_root: {tmp_path / 'processed'}
  results_root: {tmp_path / 'results'}
  ray_storage: {tmp_path / 'ray_results'}
  telemetry_root: {tmp_path / 'telemetry'}
cluster_file: {REPO_ROOT / 'configs' / 'cluster.yaml'}
expected_nodes: 1
local: true
etl:
  partitions_per_core: 2
xgb:
  num_workers: 2
  cpus_per_worker: 1
ray:
  join_partitions: 4
spark:
  local_cores: 2
  shuffle_partitions: 4
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    files = discover_inputs(sample_input_dir, "ttbar", "pu0")

    oracle_df = run_polars_oracle(files)
    assert oracle_df.height == 59841

    ray_out = tmp_path / "processed" / "ray" / "parity"
    spark_out = tmp_path / "processed" / "spark" / "parity"
    run_ray_etl(cfg, files, ray_out)
    run_spark_etl(spark_session, cfg, files, spark_out)

    for split_name in SPLIT_NAMES:
        o_sp = oracle_df.filter(pl.col("split") == split_name)
        r_sp = pl.read_parquet(str(split_dir(ray_out, split_name) / "*.parquet"))
        s_sp = pl.read_parquet(str(split_dir(spark_out, split_name) / "*.parquet"))

        assert r_sp.height == o_sp.height
        assert s_sp.height == o_sp.height

        o_events = set(o_sp[EVENT_COL].to_list())
        assert set(r_sp[EVENT_COL].to_list()) == o_events
        assert set(s_sp[EVENT_COL].to_list()) == o_events

        o_counts = o_sp.group_by(LABEL_COL).len().sort(LABEL_COL)["len"].to_list()
        r_counts = r_sp.group_by(LABEL_COL).len().sort(LABEL_COL)["len"].to_list()
        s_counts = s_sp.group_by(LABEL_COL).len().sort(LABEL_COL)["len"].to_list()
        assert r_counts == o_counts
        assert s_counts == o_counts

        sort_cols = [EVENT_COL, LABEL_COL, "d0", "z0", "phi", "theta", "qop"]
        r_mat = r_sp.sort(sort_cols).select(FEATURE_COLS).to_numpy()
        s_mat = s_sp.sort(sort_cols).select(FEATURE_COLS).to_numpy()
        o_mat = o_sp.sort(sort_cols).select(FEATURE_COLS).to_numpy()
        np.testing.assert_allclose(r_mat, o_mat, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(s_mat, o_mat, rtol=1e-5, atol=1e-5)


@pytest.mark.integration
def test_end_to_end_local_smoke(sample_input_dir: Path, tmp_path: Path) -> None:
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(
        f"""
dataset:
  name: ttbar_pu0
  channel: ttbar
  pileup: pu0
  input_dir: {sample_input_dir}
paths:
  processed_root: {tmp_path / 'processed'}
  results_root: {tmp_path / 'results'}
  ray_storage: {tmp_path / 'ray_results'}
  telemetry_root: {tmp_path / 'telemetry'}
cluster_file: {REPO_ROOT / 'configs' / 'cluster.yaml'}
expected_nodes: 1
local: true
etl:
  partitions_per_core: 2
xgb:
  num_workers: 2
  cpus_per_worker: 1
  num_boost_round: 20
  early_stopping_rounds: 5
  grid:
    max_depth: [4, 6]
ray:
  address: local
  placement_strategy: PACK
  inference_actors: 2
  join_partitions: 4
spark:
  master: local[2]
  driver_host: 127.0.0.1
  shuffle_partitions: 8
  local_cores: 2
""",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["RAY_AUTH_MODE"] = "disabled"
    env["COLLIDERML_INPUT_DIR"] = str(sample_input_dir)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "cern_colliderml_bigdata.ray_pipeline.main",
            "--config",
            str(cfg_path),
            "--run-id",
            "smoke-ray-1",
            "--stage",
            "all",
        ],
        check=True,
        env=env,
        cwd=REPO_ROOT,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cern_colliderml_bigdata.spark_pipeline.main",
            "--config",
            str(cfg_path),
            "--run-id",
            "smoke-spark-1",
            "--stage",
            "all",
        ],
        check=True,
        env=env,
        cwd=REPO_ROOT,
    )

    ray_report = json.loads((tmp_path / "results" / "ray" / "smoke-ray-1" / "report.json").read_text())
    spark_report = json.loads((tmp_path / "results" / "spark" / "smoke-spark-1" / "report.json").read_text())
    validate_report(ray_report)
    validate_report(spark_report)

    assert ray_report["data_stats"] == spark_report["data_stats"]
    ray_f1 = ray_report["models"]["tuned"]["metrics"]["test"]["macro_f1"]
    spark_f1 = spark_report["models"]["tuned"]["metrics"]["test"]["macro_f1"]
    assert ray_f1 > 0.20
    assert spark_f1 > 0.20
    assert abs(ray_f1 - spark_f1) < 0.05
