"""Join stage timestamps in report.json with 1 Hz node telemetry CSVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl

_CSV_SCHEMA = {
    "ts": pl.Float64,
    "host": pl.String,
    "cpu_pct_total": pl.Float64,
    "cpu_pct_per_core": pl.String,
    "load1": pl.Float64,
    "mem_used_bytes": pl.Int64,
    "mem_available_bytes": pl.Int64,
    "swap_used_bytes": pl.Int64,
    "ctr_cpu_usage_usec": pl.Int64,
    "ctr_mem_current_bytes": pl.Int64,
    "ctr_mem_peak_bytes": pl.Int64,
    "gpu_util_pct": pl.Float64,
    "gpu_mem_used_bytes": pl.Int64,
    "gpu_power_w": pl.Float64,
    "net_rx_bytes": pl.Int64,
    "net_tx_bytes": pl.Int64,
    "disk_read_bytes": pl.Int64,
    "disk_write_bytes": pl.Int64,
}


def _load_telemetry_frame(telemetry_root: Path) -> pl.DataFrame | None:
    raw_dir = telemetry_root / "raw"
    csv_files = sorted(raw_dir.glob("*/*.csv")) if raw_dir.exists() else []
    if not csv_files:
        return None
    frames = [
        pl.read_csv(path, schema_overrides=_CSV_SCHEMA, null_values=[""])
        for path in csv_files
    ]
    return pl.concat(frames, how="vertical") if frames else None


def _delta_nonneg(series: pl.Series) -> int | None:
    clean = series.drop_nulls()
    if clean.len() < 2:
        return None
    diff = int(clean.max()) - int(clean.min())
    return max(0, diff)


def _summarize_window(
    df: pl.DataFrame,
    *,
    start_ts: float,
    end_ts: float,
    wall_sec: float,
    node_cpus: dict[str, int],
) -> dict[str, Any]:
    window = df.filter((pl.col("ts") >= start_ts) & (pl.col("ts") <= end_ts)).sort("ts")
    if window.height == 0:
        return {
            "per_node": {},
            "cluster_totals": {
                "cpu_core_seconds": None,
                "mem_peak_bytes_sum": None,
                "net_rx_bytes": None,
                "net_tx_bytes": None,
                "disk_read_bytes": None,
                "disk_write_bytes": None,
            },
        }

    per_node: dict[str, dict[str, Any]] = {}
    core_secs_total = 0.0
    have_core_secs = False
    mem_peak_sum = 0
    have_mem_peak = False
    net_rx_sum = 0
    net_tx_sum = 0
    disk_r_sum = 0
    disk_w_sum = 0
    have_net = False
    have_disk = False

    for host_tuple, hdf in window.group_by("host", maintain_order=True):
        host = str(host_tuple[0])
        ctr_cpu_delta = _delta_nonneg(hdf["ctr_cpu_usage_usec"])
        cpu_avg = float(hdf["cpu_pct_total"].mean()) if hdf["cpu_pct_total"].drop_nulls().len() else None
        cpu_peak = float(hdf["cpu_pct_total"].max()) if hdf["cpu_pct_total"].drop_nulls().len() else None

        if ctr_cpu_delta is not None:
            core_secs = float(ctr_cpu_delta) / 1_000_000.0
        elif cpu_avg is not None and host in node_cpus:
            core_secs = (cpu_avg / 100.0) * float(node_cpus[host]) * float(wall_sec)
        else:
            core_secs = None

        if core_secs is not None:
            core_secs_total += core_secs
            have_core_secs = True

        ctr_mem_cur = hdf["ctr_mem_current_bytes"].drop_nulls()
        ctr_mem_pk = hdf["ctr_mem_peak_bytes"].drop_nulls()
        host_mem = hdf["mem_used_bytes"].drop_nulls()
        if ctr_mem_cur.len() > 0:
            mem_avg = float(ctr_mem_cur.mean())
            mem_peak = int(ctr_mem_pk.max()) if ctr_mem_pk.len() > 0 else int(ctr_mem_cur.max())
        elif host_mem.len() > 0:
            mem_avg = float(host_mem.mean())
            mem_peak = int(host_mem.max())
        else:
            mem_avg = None
            mem_peak = None

        if mem_peak is not None:
            mem_peak_sum += mem_peak
            have_mem_peak = True

        gpu_u = hdf["gpu_util_pct"].drop_nulls()
        gpu_m = hdf["gpu_mem_used_bytes"].drop_nulls()
        gpu_util_avg = float(gpu_u.mean()) if gpu_u.len() > 0 else None
        gpu_util_peak = float(gpu_u.max()) if gpu_u.len() > 0 else None
        gpu_mem_peak = int(gpu_m.max()) if gpu_m.len() > 0 else None

        rx_d = _delta_nonneg(hdf["net_rx_bytes"])
        tx_d = _delta_nonneg(hdf["net_tx_bytes"])
        dr_d = _delta_nonneg(hdf["disk_read_bytes"])
        dw_d = _delta_nonneg(hdf["disk_write_bytes"])
        if rx_d is not None and tx_d is not None:
            net_rx_sum += rx_d
            net_tx_sum += tx_d
            have_net = True
        if dr_d is not None and dw_d is not None:
            disk_r_sum += dr_d
            disk_w_sum += dw_d
            have_disk = True

        per_node[host] = {
            "samples": int(hdf.height),
            "cpu_core_seconds": core_secs,
            "cpu_pct_avg": cpu_avg,
            "cpu_pct_peak": cpu_peak,
            "mem_avg_bytes": mem_avg,
            "mem_peak_bytes": mem_peak,
            "gpu_util_avg": gpu_util_avg,
            "gpu_util_peak": gpu_util_peak,
            "gpu_mem_peak_bytes": gpu_mem_peak,
            "net_rx_bytes": rx_d,
            "net_tx_bytes": tx_d,
            "disk_read_bytes": dr_d,
            "disk_write_bytes": dw_d,
        }

    return {
        "per_node": per_node,
        "cluster_totals": {
            "cpu_core_seconds": core_secs_total if have_core_secs else None,
            "mem_peak_bytes_sum": mem_peak_sum if have_mem_peak else None,
            "net_rx_bytes": net_rx_sum if have_net else None,
            "net_tx_bytes": net_tx_sum if have_net else None,
            "disk_read_bytes": disk_r_sum if have_disk else None,
            "disk_write_bytes": disk_w_sum if have_disk else None,
        },
    }


def summarize_run(
    report_path: str | Path,
    *,
    telemetry_root: str | Path | None = None,
    protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    """Produce resources.json beside report.json by joining stages with telemetry CSVs."""
    rpath = Path(report_path)
    report = json.loads(rpath.read_text(encoding="utf-8"))

    t_root = Path(telemetry_root) if telemetry_root else Path("/data/telemetry")
    p_path = Path(protocol_path) if protocol_path else (rpath.parent / "protocol.json")
    protocol = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else None

    node_cpus = {
        str(node["host"]): int(node["cpus"])
        for node in report.get("cluster", {}).get("nodes", [])
    }
    telemetry_df = _load_telemetry_frame(t_root)

    warnings: list[str] = []
    stages_out: dict[str, Any] = {}
    if telemetry_df is None or telemetry_df.height == 0:
        warnings.append(f"No telemetry CSV files found under {t_root / 'raw'}; emitting null metrics.")
        for st in report["stages"]:
            stages_out[st["name"]] = {
                "wall_sec": st["wall_sec"],
                "per_node": {},
                "cluster_totals": {
                    "cpu_core_seconds": None,
                    "mem_peak_bytes_sum": None,
                    "net_rx_bytes": None,
                    "net_tx_bytes": None,
                    "disk_read_bytes": None,
                    "disk_write_bytes": None,
                },
            }
        idle_out = None
        available = False
    else:
        available = True
        for st in report["stages"]:
            summary = _summarize_window(
                telemetry_df,
                start_ts=float(st["start_ts"]),
                end_ts=float(st["end_ts"]),
                wall_sec=float(st["wall_sec"]),
                node_cpus=node_cpus,
            )
            stages_out[st["name"]] = {"wall_sec": st["wall_sec"], **summary}

        idle_out = None
        if protocol and "idle_start_ts" in protocol and "idle_end_ts" in protocol:
            idle_wall = float(protocol["idle_end_ts"]) - float(protocol["idle_start_ts"])
            idle_out = _summarize_window(
                telemetry_df,
                start_ts=float(protocol["idle_start_ts"]),
                end_ts=float(protocol["idle_end_ts"]),
                wall_sec=max(0.0, idle_wall),
                node_cpus=node_cpus,
            )

    resources = {
        "run_id": report["run_id"],
        "framework": report["framework"],
        "telemetry_available": available,
        "warnings": warnings,
        "idle_baseline": idle_out,
        "stages": stages_out,
    }
    out_path = rpath.parent / "resources.json"
    out_path.write_text(json.dumps(resources, indent=2) + "\n", encoding="utf-8")
    return resources


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize node telemetry against report.json stages.")
    parser.add_argument("report", help="Path to report.json")
    parser.add_argument("--telemetry-root", default="/data/telemetry")
    parser.add_argument("--protocol", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    res = summarize_run(
        args.report,
        telemetry_root=args.telemetry_root,
        protocol_path=args.protocol,
    )
    out_path = Path(args.report).parent / "resources.json"
    print(f"Wrote {out_path} (telemetry_available={res['telemetry_available']})")


if __name__ == "__main__":
    main()
