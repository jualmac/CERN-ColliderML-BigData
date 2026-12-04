"""Unit tests for the framework-agnostic monitor agent and summarizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cern_colliderml_bigdata.monitor.agent import (
    TELEMETRY_COLUMNS,
    CsvTelemetryWriter,
    collect_sample,
    parse_cgroup_v2,
)
from cern_colliderml_bigdata.monitor.summarize import summarize_run


class _MockReaders:
    def __init__(self, *, with_gpu: bool, cgroup_dir: Path | None = None) -> None:
        self.host = "thor-01"
        self.with_gpu = with_gpu
        self.cgroup_dir = cgroup_dir

    def now_ts(self) -> float:
        return 1700000000.0

    def cpu_pct_total(self) -> float:
        return 42.5

    def cpu_pct_per_core(self) -> list[float]:
        return [40.0, 45.0]

    def load1(self) -> float:
        return 1.25

    def virtual_memory(self) -> tuple[int, int]:
        return 8_000_000_000, 24_000_000_000

    def swap_used(self) -> int:
        return 0

    def cgroup_stats(self) -> tuple[int | None, int | None, int | None]:
        if self.cgroup_dir is None:
            return None, None, None
        return parse_cgroup_v2(self.cgroup_dir)

    def gpu_stats(self) -> tuple[float | None, int | None, float | None]:
        if not self.with_gpu:
            return None, None, None
        return 77.0, 2_000_000_000, 145.5

    def net_bytes(self) -> tuple[int, int]:
        return 1000, 2000

    def disk_bytes(self) -> tuple[int, int]:
        return 3000, 4000


def test_collect_sample_with_and_without_gpu(tmp_path: Path) -> None:
    cg = tmp_path / "benchmark.slice"
    cg.mkdir()
    (cg / "cpu.stat").write_text("usage_usec 12345678\nuser_usec 10000000\n", encoding="utf-8")
    (cg / "memory.current").write_text("536870912\n", encoding="utf-8")
    (cg / "memory.peak").write_text("1073741824\n", encoding="utf-8")

    row_gpu = collect_sample(_MockReaders(with_gpu=True, cgroup_dir=cg))
    assert tuple(row_gpu.keys()) == TELEMETRY_COLUMNS
    assert row_gpu["ctr_cpu_usage_usec"] == 12345678
    assert row_gpu["ctr_mem_current_bytes"] == 536870912
    assert row_gpu["gpu_util_pct"] == 77.0

    row_nogpu = collect_sample(_MockReaders(with_gpu=False, cgroup_dir=None))
    assert row_nogpu["gpu_util_pct"] is None
    assert row_nogpu["gpu_mem_used_bytes"] is None
    assert row_nogpu["ctr_cpu_usage_usec"] is None


def test_summarize_synthetic_telemetry_and_missing(tmp_path: Path) -> None:
    tel_root = tmp_path / "telemetry"
    writer = CsvTelemetryWriter(tel_root / "raw", host="thor-01", flush_every=10)
    for idx, ts in enumerate((1000.0, 1001.0, 1002.0)):
        writer.add(
            {
                "ts": ts,
                "host": "thor-01",
                "cpu_pct_total": 50.0 + idx * 10.0,
                "cpu_pct_per_core": "50.0;50.0",
                "load1": 1.0,
                "mem_used_bytes": 1_000_000,
                "mem_available_bytes": 9_000_000,
                "swap_used_bytes": 0,
                "ctr_cpu_usage_usec": 1_000_000 + idx * 1_500_000,
                "ctr_mem_current_bytes": 100_000 * (idx + 1),
                "ctr_mem_peak_bytes": 400_000 + idx * 50_000,
                "gpu_util_pct": 20.0 * (idx + 1),
                "gpu_mem_used_bytes": 512_000_000,
                "gpu_power_w": 100.0,
                "net_rx_bytes": 10_000 + idx * 500,
                "net_tx_bytes": 20_000 + idx * 1000,
                "disk_read_bytes": 100 + idx * 50,
                "disk_write_bytes": 200 + idx * 100,
            }
        )
    writer.flush()

    report_path = tmp_path / "run1" / "report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(
        json.dumps(
            {
                "run_id": "ray-test-1",
                "framework": "ray",
                "cluster": {"nodes": [{"host": "thor-01", "cpus": 6, "memory_gb": 50, "gpus": 1}]},
                "stages": [{"name": "etl", "start_ts": 1000.0, "end_ts": 1002.0, "wall_sec": 2.0}],
            }
        ),
        encoding="utf-8",
    )

    res = summarize_run(report_path, telemetry_root=tel_root)
    assert res["telemetry_available"] is True
    etl_thor = res["stages"]["etl"]["per_node"]["thor-01"]
    assert etl_thor["cpu_core_seconds"] == pytest.approx(3.0)
    assert etl_thor["mem_peak_bytes"] == 500_000
    assert etl_thor["net_rx_bytes"] == 1000
    assert etl_thor["gpu_util_peak"] == 60.0

    # Missing telemetry case does not crash and emits nulls
    res_missing = summarize_run(report_path, telemetry_root=tmp_path / "absent_tel")
    assert res_missing["telemetry_available"] is False
    assert res_missing["stages"]["etl"]["cluster_totals"]["cpu_core_seconds"] is None
