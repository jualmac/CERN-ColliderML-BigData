#!/usr/bin/env python3
"""Aggregate Ray and Spark benchmark reports + resource summaries into Markdown and CSV."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cern_colliderml_bigdata.common.report import REQUIRED_STAGE_NAMES


def _median_iqr(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return med, float(q75 - q25)


def _fmt(med: float | None, iqr: float | None, precision: int = 3) -> str:
    if med is None:
        return "n/a"
    return f"{med:.{precision}f} ({iqr:.{precision}f})"


def collect_runs(results_root: Path) -> list[dict[str, Any]]:
    """Load every report.json under `results_root` paired with optional resources.json."""
    rows: list[dict[str, Any]] = []
    for report_path in sorted(results_root.glob("*/*/report.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        res_path = report_path.parent / "resources.json"
        resources = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
        rows.append({"report": report, "resources": resources, "path": str(report_path)})
    return rows


def build_summary_rows(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group runs by (framework, dataset, variant) and compute median and IQR statistics."""
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        rep = entry["report"]
        key = (rep["framework"], rep["dataset"]["name"], rep["variant"])
        grouped[key].append(entry)

    summary_rows: list[dict[str, Any]] = []
    for (framework, dataset_name, variant), group in sorted(grouped.items()):
        stage_walls: dict[str, list[float]] = defaultdict(list)
        stage_cores: dict[str, list[float]] = defaultdict(list)
        stage_mem_peaks: dict[str, list[float]] = defaultdict(list)
        gpu_avgs: list[float] = []
        macro_f1s: list[float] = []
        weighted_f1s: list[float] = []
        mlogloss_vals: list[float] = []
        accuracies: list[float] = []

        for entry in group:
            rep = entry["report"]
            res = entry["resources"]
            for st in rep["stages"]:
                stage_walls[st["name"]].append(float(st["wall_sec"]))

            if res and res.get("telemetry_available"):
                for st_name, st_res in res.get("stages", {}).items():
                    totals = st_res.get("cluster_totals", {})
                    if totals.get("cpu_core_seconds") is not None:
                        stage_cores[st_name].append(float(totals["cpu_core_seconds"]))
                    if totals.get("mem_peak_bytes_sum") is not None:
                        stage_mem_peaks[st_name].append(float(totals["mem_peak_bytes_sum"]) / (1024**3))
                    for node_stats in st_res.get("per_node", {}).values():
                        if node_stats.get("gpu_util_avg") is not None and st_name in ("train_baseline", "tune"):
                            gpu_avgs.append(float(node_stats["gpu_util_avg"]))

            test_metrics = rep["models"]["tuned"]["metrics"]["test"]
            macro_f1s.append(float(test_metrics["macro_f1"]))
            weighted_f1s.append(float(test_metrics["weighted_f1"]))
            mlogloss_vals.append(float(test_metrics["mlogloss"]))
            accuracies.append(float(test_metrics["accuracy"]))

        row: dict[str, Any] = {
            "framework": framework,
            "dataset": dataset_name,
            "variant": variant,
            "n_runs": len(group),
        }
        for st_name in REQUIRED_STAGE_NAMES:
            med, iqr = _median_iqr(stage_walls[st_name])
            row[f"{st_name}_sec_med"] = med
            row[f"{st_name}_sec_iqr"] = iqr
            c_med, c_iqr = _median_iqr(stage_cores[st_name])
            row[f"{st_name}_core_s_med"] = c_med
            row[f"{st_name}_core_s_iqr"] = c_iqr
            m_med, m_iqr = _median_iqr(stage_mem_peaks[st_name])
            row[f"{st_name}_mem_gib_med"] = m_med
            row[f"{st_name}_mem_gib_iqr"] = m_iqr

        for metric_name, vals in (
            ("macro_f1", macro_f1s),
            ("weighted_f1", weighted_f1s),
            ("mlogloss", mlogloss_vals),
            ("accuracy", accuracies),
            ("gpu_util_avg", gpu_avgs),
        ):
            med, iqr = _median_iqr(vals)
            row[f"{metric_name}_med"] = med
            row[f"{metric_name}_iqr"] = iqr

        summary_rows.append(row)
    return summary_rows


def render_markdown(summary_rows: list[dict[str, Any]]) -> str:
    if not summary_rows:
        return "# Ray vs. Spark Comparison\n\nNo benchmark reports found.\n"

    lines = [
        "# Ray vs. Spark Benchmark Comparison",
        "",
        "Values show `median (IQR)` across repetitions.",
        "",
        "| Framework | Dataset | Variant | Runs | ETL (s) | Baseline (s) | Tune (s) | Eval (s) | Total (s) | Total CPU (core-s) | Peak RAM (GiB) | Test Macro F1 | Test LogLoss | Test Acc |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            "| {fw} | {ds} | {var} | {n} | {etl} | {base} | {tune} | {ev} | {tot} | {cpu} | {mem} | {f1} | {ll} | {acc} |".format(
                fw=r["framework"],
                ds=r["dataset"],
                var=r["variant"],
                n=r["n_runs"],
                etl=_fmt(r["etl_sec_med"], r["etl_sec_iqr"], 2),
                base=_fmt(r["train_baseline_sec_med"], r["train_baseline_sec_iqr"], 2),
                tune=_fmt(r["tune_sec_med"], r["tune_sec_iqr"], 2),
                ev=_fmt(r["evaluate_sec_med"], r["evaluate_sec_iqr"], 2),
                tot=_fmt(r["total_sec_med"], r["total_sec_iqr"], 2),
                cpu=_fmt(r["total_core_s_med"], r["total_core_s_iqr"], 1),
                mem=_fmt(r["total_mem_gib_med"], r["total_mem_gib_iqr"], 2),
                f1=_fmt(r["macro_f1_med"], r["macro_f1_iqr"], 4),
                ll=_fmt(r["mlogloss_med"], r["mlogloss_iqr"], 4),
                acc=_fmt(r["accuracy_med"], r["accuracy_iqr"], 4),
            )
        )
    lines.append("")
    return "\n".join(lines)


def write_outputs(summary_rows: list[dict[str, Any]], out_md: Path) -> Path:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(summary_rows), encoding="utf-8")

    out_csv = out_md.with_suffix(".csv")
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
    else:
        out_csv.write_text("", encoding="utf-8")
    return out_csv


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Ray and Spark benchmark reports.")
    parser.add_argument("--results-root", default="/data/results")
    parser.add_argument("--out", default="comparison.md")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    entries = collect_runs(Path(args.results_root))
    summary = build_summary_rows(entries)
    out_md = Path(args.out)
    out_csv = write_outputs(summary, out_md)
    print(f"Wrote {out_md} and {out_csv} from {len(entries)} run(s).")


if __name__ == "__main__":
    main()
