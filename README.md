# Ray vs. Apache Spark: Distributed Machine Learning on CERN ColliderML

A practical distributed computing project comparing **Ray** and **Apache Spark** on a Machine Learning benchmark—**Particle Identification (PID)**—using the **CERN ColliderML-Release-1** dataset.

The entire stack runs on a custom-built 4-node bare-metal Linux cluster hosted at **INF/UFRGS**, networked over a private **Tailscale** mesh and backed by **SeaweedFS** distributed storage.

Check the Wiki section for more information!

---

## Project Objectives

1. **Infrastructure from Scratch:** Transform university lab desktops into a secure, headless, reproducible compute cluster without router/DHCP control.
2. **Fair Storage Layer:** Pool local disk space across all nodes into a single POSIX-compliant filesystem (`/mnt/shared`) so both Ray and Spark read the exact same Parquet files with minimal overhead and zero framework bias.
3. **Framework Benchmark:** Implement, run, and compare distributed data processing and ML training pipelines in **Ray** and **Apache Spark** on the CERN ColliderML-Release-1 dataset.

---

## Architecture Overview

```text
                        [ Laptop / Client ]
                                 │
                         Tailscale (WireGuard)
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   ┌─────────────────────┐               ┌─────────────────────┐
   │  thor-02 (Coord.)   │◄── Tailscale ─►│  3 Worker Nodes     │
   │  100.106.57.105     │     Mesh      │  zagreus-01         │
   ├─────────────────────┤               │  zagreus-02         │
   │ • SeaweedFS Server  │               │  zagreus-03         │
   │   (Master + Filer)  │               ├─────────────────────┤
   │ • SeaweedFS Mount   │               │ • SeaweedFS Volume  │
   │ • 1 Hz Monitor      │               │ • SeaweedFS Mount   │
   │ • Ray Head (Worker) │               │ • 1 Hz Monitor      │
   │ • Spark Master+Wrk  │               │ • Ray Worker        │
   └─────────────────────┘               │ • Spark Worker      │
              │                          └─────────────────────┘
              └──────────► /mnt/shared ◄────────────┘
                     (~1.42 TiB Pooled Storage)
```

### Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **OS** | Debian 13 (amd64) | Headless SSH on worker nodes; lightweight XFCE (sleep-masked) on `thor-02`. |
| **Networking & Security** | Tailscale + UFW | Private WireGuard mesh with static `100.x.y.z` IPs, Tailscale SSH, and UFW dropping all incoming traffic on physical campus Ethernet. |
| **Distributed Storage** | SeaweedFS (Docker + FUSE) | Pools ~1.42 TiB across all 4 drives into `/mnt/shared` with <100 MB RAM overhead per node. |
| **Containerization** | Docker (`--net=host`) | Guarantees identical Python 3.13 / OpenJDK 21 / XGBoost versions across all 4 nodes; managed via Docker Compose profiles. |
| **Compute & ML** | Ray 2.60 / Apache Spark 4.3 + XGBoost 3.4 | Mutually exclusive compute profiles mounted against `/mnt/shared:/data` for apples-to-apples 8-class PID benchmarking. |
| **Resource Telemetry** | `monitor/agent.py` (cgroup v2 + NVML) | Framework-agnostic 1 Hz CPU, RAM, GPU, Tailscale network, and disk sampling isolated via `benchmark.slice`. |

---

## Cluster Inventory

All nodes are configured with BIOS AC Power Loss recovery and isolated from the campus LAN via UFW (`allow in on tailscale0`).

| Hostname | Tailscale IP | Hardware (CPU / RAM / GPU) | Role | SeaweedFS Capacity |
| :--- | :--- | :--- | :--- | :--- |
| **`thor-02`** | `100.106.57.105` | 6C/6T · 62 GiB · NVIDIA TITAN V | **Coordinator** + Worker (SeaweedFS Master/Filer, Ray Head, Spark Master+Worker) | ~807 GiB (807 vols) |
| **`zagreus-01`** | `100.111.234.100` | 8C/16T · 30 GiB | Worker | ~204 GiB (204 vols) |
| **`zagreus-02`** | `100.124.193.87` | 8C/16T · 30 GiB | Worker | ~204 GiB (204 vols) |
| **`zagreus-03`** | `100.92.15.99` | 8C/16T · 30 GiB | Worker | ~204 GiB (204 vols) |
| **Total** | **4 Nodes** | **51 capped CPUs · 1× TITAN V** | **1 Coordinator + 3 Workers** | **~1.42 TiB (1,419 vols)** |

> [!NOTE]
> **Decommissioned nodes:** The cluster was originally planned with 7 nodes, with **`thor-01`** (`100.76.228.16`) as the main coordinator node, alongside **`mithras-01`** (`100.83.26.41`) and **`mithras-02`** (`100.74.208.127`). `thor-01` had to be dropped due to hardware problems (faulty non-ECC RAM; see [`docs/Thor-01-Faulty-RAM.md`](docs/Thor-01-Faulty-RAM.md)), and `mithras-01`/`mithras-02` had to be dropped because they were too slow and memory-constrained, bottlenecking the rest of the cluster. See [`docs/Thor-02-4-Node-Migration.md`](docs/Thor-02-4-Node-Migration.md) for the migration details.

---

## Quick Access & Web UIs

With Tailscale active on your local machine (and `~/.ssh/config` configured), you can access the cluster directly:

* **SSH to Coordinator:** `ssh thor-02`
* **SeaweedFS Master UI:** `http://100.106.57.105:9333`
* **SeaweedFS Filer UI:** `http://100.106.57.105:8888`
* **Spark Master UI:** `http://100.106.57.105:8090` *(when Spark profile is active; 8080 is used by SeaweedFS)*
* **Ray Dashboard:** `http://100.106.57.105:8265` *(when Ray profile is active)*

---

## Repository Structure

```text
.
├── README.md                           # Project overview & cluster inventory;
├── configs/                            # Cluster caps & unified benchmark YAML configs;
├── docs/                               # Wiki-ready architecture, storage, network, and protocol docs;
│   ├── Home.md                         # Wiki landing page & documentation index;
│   ├── _Sidebar.md                     # GitHub Wiki navigation sidebar;
│   ├── Benchmark-Protocol.md           # Shared contract, per-node caps, metrics, telemetry, tests;
│   ├── CERN-Dataset.md                 # CERN ColliderML-Release-1 table & column reference;
│   ├── Tailscale.md                    # Tailscale mesh, MagicDNS, SSH config & UFW lockdown;
│   ├── SeaweedFS.md                    # SeaweedFS server/volume/FUSE mount setup & gotchas;
│   ├── Cluster-Orchestration.md        # SSH + Docker Compose orchestration & command reference;
│   ├── Thor-01-Faulty-RAM.md           # thor-01 faulty RAM incident report & forensic evidence;
│   ├── Thor-02-4-Node-Migration.md     # 4-node failover runbook (thor-02 + zagreus-01..03);
│   ├── Ray.md                          # Ray runtime overview, components, and cluster deployment;
│   ├── Spark.md                        # Apache Spark overview, components, and cluster deployment;
│   ├── Pipeline-Architectures.md       # Ray and Spark pipeline architectures, stages & module maps;
│   └── Smoke-Tests.md                  # Local smoke test baselines & known warning statuses;
├── docker/                             # Compute & SeaweedFS Dockerfiles + Compose profiles
├── scripts/                            # SSH orchestration, benchmark runner, comparison, download scripts
├── src/cern_colliderml_bigdata/
│   ├── common/                         # Shared constants, config, paths, metrics, timing, report schema;
│   ├── monitor/                        # Framework-agnostic 1 Hz node telemetry agent & summarizer;
│   ├── ray_pipeline/                   # Ray Data / Ray Train / Ray Tune pipeline;
│   └── spark_pipeline/                 # PySpark SQL / MLlib / SparkXGBClassifier pipeline;
└── tests/                              # Unit, Polars parity, end-to-end integration, and cluster tests;
```

---
## Execution Guide

Step-by-step guide to running the CERN ColliderML Particle Identification (PID) benchmark, from local smoke tests to full 4-node cluster runs.

For the underlying rules, per-node caps, and metric definitions, see [`docs/Benchmark-Protocol.md`](docs/Benchmark-Protocol.md). (Pages in `docs/` are formatted for the repository Wiki.)

### Part 1 — Local Verification (Single Machine)

1. **Run the unit test suite** (no dataset download required):
   ```bash
   uv run pytest -v -m "not integration and not cluster"
   ```

2. **Run a local end-to-end smoke test** against a local `ttbar_pu0` sample using [`configs/local_smoke.yaml`](configs/local_smoke.yaml):
   ```bash
   export COLLIDERML_INPUT_DIR=/home/jualmac/.cache/colliderml/CERN__ColliderML-Release-1

   uv run python -m cern_colliderml_bigdata.ray_pipeline.main \
     --config configs/local_smoke.yaml --run-id local-ray

   uv run python -m cern_colliderml_bigdata.spark_pipeline.main \
     --config configs/local_smoke.yaml --run-id local-spark
   ```

3. **Compare the local runs** (writes Markdown and CSV):
   ```bash
   uv run python scripts/compare_runs.py \
     --results-root .bench/results --out .bench/comparison.md
   cat .bench/comparison.md
   ```

### Part 2 — Full 4-Node Cluster Execution (from `thor-02`)

#### Prerequisites (once)

* **SeaweedFS** is running and `/mnt/shared` is mounted via FUSE on all 4 nodes (start with [`scripts/start-seaweedfs.sh`](scripts/start-seaweedfs.sh), stop without deleting data with [`scripts/stop-seaweedfs.sh`](scripts/stop-seaweedfs.sh); see [`docs/SeaweedFS.md`](docs/SeaweedFS.md)).
  * **Quick status check (all 4 nodes):**
    ```bash
    # Containers across all 4 nodes (seaweedfs, monitor, ray, spark)
    uv run python scripts/cluster.py status

    # Registered SeaweedFS volume nodes & capacity (from Master API)
    curl -s http://100.106.57.105:9333/dir/status | jq -r '.Topology.DataCenters[].Racks[].DataNodes[] | "\(.Url)\tVolumes: \(.Volumes)/\(.Max)"'
    ```
  * **Single-node check** (run locally or via `ssh <host> ...`):
    ```bash
    docker ps --filter name=seaweedfs --format 'table {{.Names}}\t{{.Status}}' && mount | grep /mnt/shared
    ```
* **Passwordless SSH** works from `thor-02` to all 4 hostnames defined in [`configs/cluster.yaml`](configs/cluster.yaml).
* **Dataset is already pulled** into `/mnt/shared` (the pipelines only read Parquet and never download data):
  * For a cluster sanity check (`dev_pu0.yaml`), pull `ttbar_pu0` via [`scripts/sample_ttbar_pu0.sh`](scripts/sample_ttbar_pu0.sh) into `/mnt/shared/colliderml_sample`.
  * For the full benchmark (`benchmark_pu200.yaml`), pull `ttbar_pu200` (`tracks` and `particles`) via [`scripts/sample_ttbar_pu200.sh`](scripts/sample_ttbar_pu200.sh) into `/mnt/shared/colliderml_pu200`.

#### Step 1 — Sync Code & Build the Compute Image on All 4 Nodes

```bash
uv run python scripts/cluster.py sync
uv run python scripts/cluster.py build
```

> [!TIP]
> Pass `--dry-run` to any `scripts/cluster.py` or `scripts/run_benchmark.py` command first to preview the SSH and Docker commands without executing them.

#### Step 2 — Start the Resource Monitor on All 4 Nodes

Keep the monitor running across all benchmark runs so CPU, RAM, GPU, Tailscale network, and disk usage are sampled at 1 Hz into `/mnt/shared/telemetry/raw/`:

```bash
uv run python scripts/cluster.py up monitor
uv run python scripts/cluster.py status
```

#### Step 3 — Cluster Sanity Check on `pu0` (Recommended First)

Run one Ray pass and one Spark pass on [`configs/dev_pu0.yaml`](configs/dev_pu0.yaml) to confirm all 4 nodes register and emit valid reports:

```bash
uv run python scripts/run_benchmark.py --framework ray   --config configs/dev_pu0.yaml --repetition 1
uv run python scripts/run_benchmark.py --framework spark --config configs/dev_pu0.yaml --repetition 1
```

#### Step 4 — Run the `pu200` Benchmark (Interleaved ABBA Order)

[`scripts/run_benchmark.py`](scripts/run_benchmark.py) acquires an exclusive lock, verifies the other framework is completely stopped on all 4 nodes, starts the target framework, drops page caches, records a 60 s idle baseline, runs the pipeline inside Docker, waits 30 s, tears down the framework, and runs the resource summarizer:

```bash
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 1
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 1
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 2
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 2
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 3
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 3
```

* To run the optional **GPU variant** on `thor-02`, add `--variant gpu`.
* Live Web UIs while a framework is running:
  * **Ray Dashboard:** `http://100.106.57.105:8265`
  * **Spark Master UI:** `http://100.106.57.105:8090`

#### Step 5 — Generate the Final Ray vs. Spark Comparison Table

```bash
uv run python scripts/compare_runs.py \
  --results-root /mnt/shared/results \
  --out /mnt/shared/results/comparison.md
```

This writes both `comparison.md` and `comparison.csv` with median and IQR across repetitions for stage wall times, cluster CPU core-seconds, peak RAM, GPU utilization, and test metrics (`macro_f1`, `mlogloss`, `accuracy`). Per-run artifacts are stored under `/mnt/shared/results/<framework>/<run_id>/` (`report.json`, `resources.json`, `protocol.json`).

#### Stopping the Monitor When Finished

```bash
uv run python scripts/cluster.py down monitor
```


---
## Project Progress

- [x] Hardware & BIOS configuration (Restore on AC Power Loss, Debian 13 installation)
- [x] Tailscale mesh networking, Tailscale SSH, and UFW firewall lockdown
- [x] SeaweedFS distributed storage deployment (~1.42 TiB pooled) and FUSE mount (`/mnt/shared`)
- [x] Docker Compose orchestration (`storage`, `monitor`, `ray`, and `spark` profiles) and cluster runner scripts
- [x] Ray & Spark Particle Identification (PID) benchmark pipelines, resource telemetry, and unit/integration tests
- [x] Full `ttbar_pu200` dataset ingestion into `/mnt/shared` and live 4-node cluster migration (`thor-02` + `zagreus-01..03`)
- [x] Final benchmarking with the `ttbar_pu200` dataset;
- [x] Wiki-style documentation;

## Research & Documentation

The `docs/` directory contains the academic manuscript drafts of the article that this project will become. This
includes earlier versions with different objectives.

---

## AI Disclosure

Part of this work was carried out with the help of AI Tools. In particular, in debugging code, implementing the
architecture of new features, documentation, textual review and general cleaning. In all its instances, these tools were
used as support, not substituting the learning objectives of the course.

**Models used:** Gemini 4 Hydrogen, Neon and Carbon (General Chat and coding) and qwen2.5-coder:7b (Autocomplete);

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
