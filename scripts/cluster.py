#!/usr/bin/env python3
"""Cluster lifecycle and preflight orchestration over SSH + Docker Compose."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

from cern_colliderml_bigdata.common.config import ClusterConfig, NodeSpec, load_cluster_config

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_DIR = "~/colliderml-bench"
GIB = 1024**3


def _node_env(cluster: ClusterConfig, node: NodeSpec) -> dict[str, str]:
    return {
        "MASTER_IP": cluster.master_ip,
        "NODE_IP": node.ip,
        "NODE_CPUS": str(node.cpus),
        "NODE_MEM": node.mem_limit,
        "NODE_GPUS": str(node.gpus),
        "RAY_MEMORY_BYTES": str(int(node.ray_memory_gb * GIB)),
        "RAY_OBJECT_STORE_BYTES": str(int(node.ray_object_store_gb * GIB)),
        "RAY_SHM_SIZE": node.ray_shm_size,
        "SPARK_WORKER_MEMORY": node.spark_worker_memory,
        "BENCH_DIR": REMOTE_DIR,
    }


def _env_prefix(env_map: dict[str, str]) -> str:
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env_map.items())


def _compose_files_flag(node: NodeSpec) -> str:
    if node.gpus > 0:
        return "-f docker/docker-compose.yml -f docker/docker-compose.gpu.yml"
    return "-f docker/docker-compose.yml"


def _run_cmd(cmd: list[str], *, dry_run: bool, capture: bool = False) -> subprocess.CompletedProcess[str]:
    printable = " ".join(shlex.quote(part) for part in cmd)
    if dry_run:
        print(f"[DRY-RUN] {printable}")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return subprocess.run(cmd, check=False, text=True, capture_output=capture)


def _ssh_cmd(host: str, remote_cmd: str, *, dry_run: bool, capture: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote_cmd]
    return _run_cmd(cmd, dry_run=dry_run, capture=capture)


def cmd_sync(cluster: ClusterConfig, *, dry_run: bool) -> int:
    excludes = [
        "--exclude=.git",
        "--exclude=.venv",
        "--exclude=.tools",
        "--exclude=.bench",
        "--exclude=__pycache__",
        "--exclude=.pytest_cache",
    ]
    for node in cluster.nodes:
        _ssh_cmd(node.host, f"mkdir -p {REMOTE_DIR} /var/tmp/bench-scratch", dry_run=dry_run)
        rsync_cmd = [
            "rsync",
            "-az",
            "--delete",
            *excludes,
            f"{REPO_ROOT}/",
            f"{node.host}:{REMOTE_DIR}/",
        ]
        res = _run_cmd(rsync_cmd, dry_run=dry_run)
        if res.returncode != 0:
            return res.returncode
    return 0


def cmd_build(cluster: ClusterConfig, *, dry_run: bool) -> int:
    for node in cluster.nodes:
        env = _env_prefix(_node_env(cluster, node))
        remote = (
            f"cd {REMOTE_DIR} && {env} docker compose -f docker/docker-compose.yml "
            "--profile ray-head build ray-head"
        )
        res = _ssh_cmd(node.host, remote, dry_run=dry_run)
        if res.returncode != 0:
            return res.returncode
    return 0


def _ordered_nodes(cluster: ClusterConfig) -> list[NodeSpec]:
    head = [n for n in cluster.nodes if n.host == cluster.head]
    workers = [n for n in cluster.nodes if n.host != cluster.head]
    return head + workers


def _profiles_for_node(target: str, is_head: bool) -> list[str]:
    if target == "monitor":
        return ["monitor"]
    if target == "ray":
        return ["ray-head"] if is_head else ["ray-worker"]
    if target == "spark":
        return ["spark-master", "spark-worker"] if is_head else ["spark-worker"]
    raise ValueError(f"Unknown target {target!r}")


def cmd_up(cluster: ClusterConfig, target: str, *, dry_run: bool) -> int:
    for node in _ordered_nodes(cluster):
        is_head = node.host == cluster.head
        profiles = _profiles_for_node(target, is_head)
        prof_flags = " ".join(f"--profile {p}" for p in profiles)
        env = _env_prefix(_node_env(cluster, node))
        cfiles = _compose_files_flag(node)
        remote = f"cd {REMOTE_DIR} && {env} docker compose {cfiles} {prof_flags} up -d"
        res = _ssh_cmd(node.host, remote, dry_run=dry_run)
        if res.returncode != 0:
            return res.returncode
    return 0


def cmd_down(cluster: ClusterConfig, target: str, *, dry_run: bool) -> int:
    for node in reversed(_ordered_nodes(cluster)):
        is_head = node.host == cluster.head
        profiles = _profiles_for_node(target, is_head)
        prof_flags = " ".join(f"--profile {p}" for p in profiles)
        env = _env_prefix(_node_env(cluster, node))
        cfiles = _compose_files_flag(node)
        remote = f"cd {REMOTE_DIR} && {env} docker compose {cfiles} {prof_flags} down --remove-orphans"
        res = _ssh_cmd(node.host, remote, dry_run=dry_run)
        if res.returncode != 0:
            return res.returncode
    return 0


def cmd_status(cluster: ClusterConfig, *, dry_run: bool) -> int:
    for node in _ordered_nodes(cluster):
        remote = "hostname && docker ps --format 'table {{.Names}}\\t{{.Status}}' | grep -E 'NAMES|colliderml|ray|spark|seaweedfs' || true"
        _ssh_cmd(node.host, remote, dry_run=dry_run)
    return 0


def cmd_drop_caches(cluster: ClusterConfig, *, dry_run: bool) -> tuple[bool, list[str]]:
    warnings: list[str] = []
    all_ok = True
    for node in cluster.nodes:
        res = _ssh_cmd(
            node.host,
            "sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'",
            dry_run=dry_run,
            capture=True,
        )
        if res.returncode != 0:
            all_ok = False
            msg = f"{node.host}: drop_caches failed ({res.stderr.strip() or res.returncode})"
            warnings.append(msg)
            print(f"[WARN] {msg}", file=sys.stderr)
    return all_ok, warnings


def cmd_check(
    cluster: ClusterConfig,
    framework: str,
    variant: str,
    *,
    dry_run: bool,
) -> tuple[bool, dict[str, Any]]:
    """Run protocol §6 preflight checks across all 7 nodes."""
    other_containers = (
        ("spark-master", "spark-worker")
        if framework == "ray"
        else ("ray-head", "ray-worker")
    )
    other_ports = (7077, 8090) if framework == "ray" else (6379, 8265)
    details: dict[str, Any] = {"framework": framework, "variant": variant, "nodes": {}}
    passed = True

    for node in _ordered_nodes(cluster):
        gpu_check = "nvidia-smi -L >/dev/null" if (variant == "gpu" and node.gpus > 0) else "true"
        port_expr = " ".join(str(p) for p in other_ports)
        ctr_regex = "|".join(other_containers)
        remote = (
            "set -e; "
            "mount | grep -q ' on /mnt/shared '; "
            "test \"$(timedatectl show -p NTPSynchronized --value 2>/dev/null || echo no)\" = 'yes'; "
            "docker ps --format '{{.Names}}' | grep -qx 'colliderml-monitor'; "
            f"! docker ps --format '{{{{.Names}}}}' | grep -Eq '^({ctr_regex})$'; "
            f"for p in {port_expr}; do ! ss -ltn | awk '{{print $4}}' | grep -q \":$p$\"; done; "
            f"{gpu_check}"
        )
        res = _ssh_cmd(node.host, remote, dry_run=dry_run, capture=True)
        node_ok = res.returncode == 0
        if not node_ok:
            passed = False
        details["nodes"][node.host] = {
            "ok": node_ok,
            "stderr": res.stderr.strip(),
        }
        if not dry_run:
            state = "OK" if node_ok else f"FAIL ({res.stderr.strip()})"
            print(f"[preflight] {node.host}: {state}")

    return passed, details


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    sub_common = argparse.ArgumentParser(add_help=False)
    sub_common.add_argument("--cluster-file", default=argparse.SUPPRESS)
    sub_common.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help="Print commands without executing.")

    parser = argparse.ArgumentParser(description="Manage the 7-node Ray/Spark benchmark cluster.")
    parser.add_argument("--cluster-file", default=str(REPO_ROOT / "configs" / "cluster.yaml"))
    parser.add_argument("--dry-run", action="store_true", default=False, help="Print commands without executing.")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sync", parents=[sub_common])
    sub.add_parser("build", parents=[sub_common])
    sub.add_parser("status", parents=[sub_common])
    sub.add_parser("drop-caches", parents=[sub_common])

    for act in ("up", "down"):
        p = sub.add_parser(act, parents=[sub_common])
        p.add_argument("target", choices=["ray", "spark", "monitor"])

    p_chk = sub.add_parser("check", parents=[sub_common])
    p_chk.add_argument("--framework", choices=["ray", "spark"], required=True)
    p_chk.add_argument("--variant", choices=["cpu", "gpu"], default="cpu")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cluster = load_cluster_config(args.cluster_file)

    if args.command == "sync":
        return cmd_sync(cluster, dry_run=args.dry_run)
    if args.command == "build":
        return cmd_build(cluster, dry_run=args.dry_run)
    if args.command == "status":
        return cmd_status(cluster, dry_run=args.dry_run)
    if args.command == "drop-caches":
        ok, _ = cmd_drop_caches(cluster, dry_run=args.dry_run)
        return 0 if ok else 1
    if args.command == "up":
        return cmd_up(cluster, args.target, dry_run=args.dry_run)
    if args.command == "down":
        return cmd_down(cluster, args.target, dry_run=args.dry_run)
    if args.command == "check":
        ok, _ = cmd_check(cluster, args.framework, args.variant, dry_run=args.dry_run)
        return 0 if ok else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
