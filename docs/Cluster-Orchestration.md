# Cluster Orchestration

Lifecycle management, code synchronization, and preflight verification across the 4-node bare-metal cluster (`thor-02`, `zagreus-01..03`) are handled by [`scripts/cluster.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/cluster.py) over SSH and Docker Compose. (`thor-01` was originally the coordinator but was dropped due to [faulty RAM](Thor-01-Faulty-RAM), and `mithras-01..02` were dropped because they were too slow.)

## Why a Custom Python Script Instead of an Off-the-Shelf Tool?

Everything in `scripts/cluster.py` — syncing files, injecting per-node resource limits, toggling Docker Compose profiles, checking ports/mounts/NTP, and dropping OS page caches — *can* be done by mature infrastructure tools. Choosing a ~260-line Python script was a deliberate scope and footprint trade-off rather than a technical necessity.

### Alternatives Evaluated

| Tool | Model | Daemon / RAM Overhead | Fit for This 4-Node Benchmark |
|---|---|---|---|
| **Custom `scripts/cluster.py`** *(chosen)* | Agentless SSH + `rsync` + Docker Compose | **None** (zero background agent) | Best fit for a fixed, heterogeneous 4-node academic benchmark with tight memory caps and Python-native config |
| **Ansible** | Agentless SSH + YAML playbooks/inventory | **None** | Closest 1-to-1 replacement; adds parallel execution, declarative idempotency, and richer failure reporting, at the cost of a separate inventory/playbook stack |
| **pdsh / Fabric** | Agentless SSH fan-out | **None** | Good for parallel ad-hoc commands, but still requires custom glue for per-node Compose env vars, head-first ordering, and protocol preflight checks |
| **Docker Swarm** | Built-in Docker cluster manager | Low–moderate (raft/overlay daemon) | Eliminates SSH/`rsync` for deployment, but complicates `--net=host`, GPU pass-through, host-level `drop_caches`, and strict per-node cgroup/benchmark isolation |
| **k3s / Kubernetes / Nomad** | Full container orchestrator | **High** (control plane + kubelet/agent per node) | Overkill for 4 static lab machines; agent RAM/CPU overhead would distort benchmark telemetry |

### Rationale for Keeping `scripts/cluster.py`

1. **Zero daemon overhead:** Avoiding a persistent orchestrator agent keeps memory and CPU available for Ray/Spark and prevents background scheduler jitter during 1 Hz telemetry sampling (originally critical when 3–7 GiB `mithras-01..02` nodes were part of the cluster).
2. **Single source of truth:** `scripts/cluster.py`, `scripts/run_benchmark.py`, and the benchmark pipelines all read the exact same [`configs/cluster.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/cluster.yaml) through `load_cluster_config()`. Per-node caps (`NODE_CPUS`, `NODE_MEM`, `RAY_MEMORY_BYTES`, `SPARK_WORKER_MEMORY`, `NODE_GPUS`) never drift between an orchestration inventory and the Python benchmark code.
3. **Tight integration with the benchmark protocol:** [`scripts/run_benchmark.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/run_benchmark.py) directly invokes `cluster.py` (`check`, `up`, `drop-caches`, `down`) under an exclusive `flock` lock to enforce mutual exclusion between Ray and Spark and guarantee cold-cache starts.
4. **Deterministic start/stop ordering:** `up` always starts the coordinator (`thor-02`) before workers, and `down` tears down workers before the coordinator — matching Ray Head/Worker and Spark Master/Worker lifecycle expectations.
5. **Minimal learning & maintenance surface:** The entire orchestrator is ~260 lines of standard-library Python (`subprocess`, `argparse`, `shlex`) with a `--dry-run` mode to inspect every generated SSH and Docker Compose command.

### Known Limitations & When to Switch

* **Sequential execution:** Commands iterate through the 4 nodes one by one rather than in parallel, making `sync` and `build` slower than Ansible or `pdsh`.
* **Simpler error handling:** Unlike Ansible's declarative modules, `cluster.py` shells out directly to `ssh`, `rsync`, and `docker compose` and has less granular idempotency and diagnostics.
* **When to migrate:** If the cluster grows beyond ~10–15 nodes, becomes multi-tenant, or needs long-term OS patch/configuration management beyond running benchmarks, migrating orchestration to **Ansible** (retaining the agentless model) or **Nomad/k3s** (if nodes have ample RAM) is the right next step.

---

## Command Reference

All commands run from `thor-02` (and accept `--dry-run` to preview without executing):

| Command | Action |
|---|---|
| `uv run python scripts/cluster.py sync` | Creates `~/colliderml-bench` and `/var/tmp/bench-scratch` and `rsync`s the repository to all 4 nodes |
| `uv run python scripts/cluster.py build` | Builds the compute Docker image on every node |
| `uv run python scripts/cluster.py up {monitor\|ray\|spark}` | Starts the target Docker Compose profile (`thor-02` head first, then workers) with per-node caps from `configs/cluster.yaml` |
| `uv run python scripts/cluster.py down {monitor\|ray\|spark}` | Stops the target profile (workers first, then `thor-02`) |
| `uv run python scripts/cluster.py status` | Lists active `colliderml`, `ray`, `spark`, and `seaweedfs` containers on all 4 nodes |
| `uv run python scripts/cluster.py check --framework {ray\|spark} [--variant {cpu\|gpu}]` | Verifies `/mnt/shared` mount, NTP sync, running monitor, no conflicting framework containers/ports, and optional GPU availability |
| `uv run python scripts/cluster.py drop-caches` | Runs `sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` across all 4 nodes for cold-cache runs |

---

## Prerequisites & Troubleshooting

* **`rsync` installed on all nodes:** `cluster.py sync` requires `rsync` on both `thor-02` and every target host (`sudo apt update && sudo apt install -y rsync`).
* **Passwordless `BatchMode=yes` SSH to all 4 hosts (including `thor-02` itself):** `cluster.py` invokes `ssh -o BatchMode=yes` for every node in `configs/cluster.yaml`, starting with `thor-02`. Because `/etc/hosts` on `thor-02` typically resolves `thor-02` to `127.0.1.1` (bypassing `tailscale0` / Tailscale SSH), `thor-02`'s own SSH public key must be present in `~/.ssh/authorized_keys`:
  ```bash
  [[ -f ~/.ssh/id_ed25519 ]] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
  cat ~/.ssh/id_ed25519.pub >> ~/.ssh/authorized_keys
  chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys
  ```
* **Passwordless `drop_caches` (optional):** `drop-caches` uses `sudo -n`; without a NOPASSWD sudoers rule for `drop_caches`, `cluster.py` logs a warning and continues without aborting the run.

## See Also

* [Tailscale](Tailscale)
* [SeaweedFS](SeaweedFS)
* [Benchmark Protocol](Benchmark-Protocol)
* [Ray](Ray)
* [Spark](Spark)
