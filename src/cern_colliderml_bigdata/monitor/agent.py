"""1 Hz framework-agnostic telemetry agent recording host, container cgroup v2, and GPU usage."""

from __future__ import annotations

import argparse
import csv
import os
import signal
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import psutil

TELEMETRY_COLUMNS: tuple[str, ...] = (
    "ts",
    "host",
    "cpu_pct_total",
    "cpu_pct_per_core",
    "load1",
    "mem_used_bytes",
    "mem_available_bytes",
    "swap_used_bytes",
    "ctr_cpu_usage_usec",
    "ctr_mem_current_bytes",
    "ctr_mem_peak_bytes",
    "gpu_util_pct",
    "gpu_mem_used_bytes",
    "gpu_power_w",
    "net_rx_bytes",
    "net_tx_bytes",
    "disk_read_bytes",
    "disk_write_bytes",
)


class TelemetryReaders(Protocol):
    """Abstract system metric readers to allow deterministic unit testing with mocks."""

    host: str

    def now_ts(self) -> float: ...
    def cpu_pct_total(self) -> float: ...
    def cpu_pct_per_core(self) -> list[float]: ...
    def load1(self) -> float: ...
    def virtual_memory(self) -> tuple[int, int]: ...
    def swap_used(self) -> int: ...
    def cgroup_stats(self) -> tuple[int | None, int | None, int | None]: ...
    def gpu_stats(self) -> tuple[float | None, int | None, float | None]: ...
    def net_bytes(self) -> tuple[int, int]: ...
    def disk_bytes(self) -> tuple[int, int]: ...


def parse_cgroup_v2(cgroup_dir: str | Path) -> tuple[int | None, int | None, int | None]:
    """Read `usage_usec`, `memory.current`, and `memory.peak` from a cgroup v2 directory."""
    cg = Path(cgroup_dir)
    if not cg.exists():
        return None, None, None

    usage_usec: int | None = None
    cpu_stat = cg / "cpu.stat"
    if cpu_stat.exists():
        for line in cpu_stat.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "usage_usec":
                usage_usec = int(parts[1])
                break

    def _read_int(path: Path) -> int | None:
        if not path.exists():
            return None
        txt = path.read_text(encoding="utf-8").strip()
        return int(txt) if txt.isdigit() else None

    return usage_usec, _read_int(cg / "memory.current"), _read_int(cg / "memory.peak")


class SystemReaders:
    """Live psutil + NVML + cgroup v2 metric reader for one cluster node."""

    def __init__(self, cgroup_dir: str | Path, net_iface: str = "tailscale0") -> None:
        self.host = socket.gethostname()
        self.cgroup_dir = Path(cgroup_dir)
        self.net_iface = net_iface
        self._nvml_handle = self._init_nvml()
        # Prime psutil cpu_percent counters so the first sample is non-zero.
        psutil.cpu_percent(interval=None, percpu=False)
        psutil.cpu_percent(interval=None, percpu=True)

    @staticmethod
    def _init_nvml() -> Any | None:
        try:
            import pynvml

            pynvml.nvmlInit()
            if pynvml.nvmlDeviceGetCount() > 0:
                return pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            return None
        return None

    def now_ts(self) -> float:
        return time.time()

    def cpu_pct_total(self) -> float:
        return float(psutil.cpu_percent(interval=None, percpu=False))

    def cpu_pct_per_core(self) -> list[float]:
        return [float(x) for x in psutil.cpu_percent(interval=None, percpu=True)]

    def load1(self) -> float:
        try:
            return float(os.getloadavg()[0])
        except OSError:
            return 0.0

    def virtual_memory(self) -> tuple[int, int]:
        vm = psutil.virtual_memory()
        return int(vm.used), int(vm.available)

    def swap_used(self) -> int:
        return int(psutil.swap_memory().used)

    def cgroup_stats(self) -> tuple[int | None, int | None, int | None]:
        return parse_cgroup_v2(self.cgroup_dir)

    def gpu_stats(self) -> tuple[float | None, int | None, float | None]:
        if self._nvml_handle is None:
            return None, None, None
        try:
            import pynvml

            util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
            power_mw = pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle)
            return float(util.gpu), int(mem.used), float(power_mw) / 1000.0
        except Exception:
            return None, None, None

    def net_bytes(self) -> tuple[int, int]:
        per_nic = psutil.net_io_counters(pernic=True)
        if self.net_iface in per_nic:
            stats = per_nic[self.net_iface]
            return int(stats.bytes_recv), int(stats.bytes_sent)
        totals = psutil.net_io_counters(pernic=False)
        return (int(totals.bytes_recv), int(totals.bytes_sent)) if totals else (0, 0)

    def disk_bytes(self) -> tuple[int, int]:
        io = psutil.disk_io_counters()
        return (int(io.read_bytes), int(io.write_bytes)) if io else (0, 0)


def collect_sample(readers: TelemetryReaders) -> dict[str, Any]:
    """Collect one normalized telemetry row from `readers`."""
    ts = float(readers.now_ts())
    mem_used, mem_avail = readers.virtual_memory()
    ctr_cpu, ctr_mem_cur, ctr_mem_peak = readers.cgroup_stats()
    gpu_util, gpu_mem, gpu_power = readers.gpu_stats()
    net_rx, net_tx = readers.net_bytes()
    disk_r, disk_w = readers.disk_bytes()
    per_core = readers.cpu_pct_per_core()

    return {
        "ts": ts,
        "host": readers.host,
        "cpu_pct_total": float(readers.cpu_pct_total()),
        "cpu_pct_per_core": ";".join(f"{x:.1f}" for x in per_core),
        "load1": float(readers.load1()),
        "mem_used_bytes": int(mem_used),
        "mem_available_bytes": int(mem_avail),
        "swap_used_bytes": int(readers.swap_used()),
        "ctr_cpu_usage_usec": ctr_cpu,
        "ctr_mem_current_bytes": ctr_mem_cur,
        "ctr_mem_peak_bytes": ctr_mem_peak,
        "gpu_util_pct": gpu_util,
        "gpu_mem_used_bytes": gpu_mem,
        "gpu_power_w": gpu_power,
        "net_rx_bytes": int(net_rx),
        "net_tx_bytes": int(net_tx),
        "disk_read_bytes": int(disk_r),
        "disk_write_bytes": int(disk_w),
    }


class CsvTelemetryWriter:
    """Buffers 1 Hz telemetry rows locally and flushes them in batches to daily CSVs."""

    def __init__(self, out_root: str | Path, host: str, flush_every: int = 30) -> None:
        self.out_root = Path(out_root)
        self.host = host
        self.flush_every = max(1, int(flush_every))
        self._buffer: list[dict[str, Any]] = []

    def add(self, row: dict[str, Any]) -> None:
        self._buffer.append(row)
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        by_day: dict[str, list[dict[str, Any]]] = {}
        for row in self._buffer:
            day = datetime.fromtimestamp(float(row["ts"]), tz=timezone.utc).strftime("%Y-%m-%d")
            by_day.setdefault(day, []).append(row)

        host_dir = self.out_root / self.host
        host_dir.mkdir(parents=True, exist_ok=True)

        for day, rows in by_day.items():
            csv_path = host_dir / f"{day}.csv"
            write_header = not csv_path.exists() or csv_path.stat().st_size == 0
            with csv_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(TELEMETRY_COLUMNS))
                if write_header:
                    writer.writeheader()
                for row in rows:
                    writer.writerow({k: "" if row[k] is None else row[k] for k in TELEMETRY_COLUMNS})

        self._buffer.clear()


def run_agent(
    *,
    out_dir: str | Path,
    interval: float = 1.0,
    flush_every: int = 30,
    cgroup_dir: str | Path = "/sys/fs/cgroup/benchmark.slice",
    net_iface: str = "tailscale0",
    max_samples: int | None = None,
) -> None:
    """Run the 1 Hz telemetry loop until signaled or `max_samples` reached."""
    readers = SystemReaders(cgroup_dir=cgroup_dir, net_iface=net_iface)
    writer = CsvTelemetryWriter(out_root=out_dir, host=readers.host, flush_every=flush_every)
    stop_flag = False

    def _handle_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    count = 0
    try:
        while not stop_flag:
            t0 = time.monotonic()
            writer.add(collect_sample(readers))
            count += 1
            if max_samples is not None and count >= max_samples:
                break
            elapsed = time.monotonic() - t0
            sleep_for = max(0.0, interval - elapsed)
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        writer.flush()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Node resource telemetry collector.")
    parser.add_argument("--out", default="/data/telemetry/raw")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--flush-every", type=int, default=30)
    parser.add_argument("--cgroup", default="/sys/fs/cgroup/benchmark.slice")
    parser.add_argument("--net-iface", default="tailscale0")
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_agent(
        out_dir=args.out,
        interval=args.interval,
        flush_every=args.flush_every,
        cgroup_dir=args.cgroup,
        net_iface=args.net_iface,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
