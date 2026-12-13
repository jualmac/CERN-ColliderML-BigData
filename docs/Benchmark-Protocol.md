# Ray vs. Spark Benchmark Protocol (Shared Contract)

This document holds **everything both pipelines have to agree on**. [Pipeline Architectures](Pipeline-Architectures) describes how Ray and Spark implement this contract. If a rule is written here, neither framework plan may override it.

Reference docs: [CERN Dataset](CERN-Dataset) (schema), [SeaweedFS](SeaweedFS) (storage), [Tailscale](Tailscale) (network).

---

## 1. Goals & Non-Goals

**Goals**
1. Run the same PID pipeline (read → ETL → train → tune → evaluate) on **all 7 nodes** in **Ray** and in **Spark**.
2. Measure **wall time per stage** and **CPU / RAM / GPU / network / disk usage per node and per stage** with one tool that doesn't depend on either framework.
3. Produce **identical ML metrics** (same definitions and the same code) for both frameworks.
4. Unit tests for the shared code and for both pipelines, plus a cross-framework parity test.

**Non-Goals**
* **Downloading data.** The pipelines only **read** Parquet that is already on `/mnt/shared` (host) = `/data` (container). Ingestion is done separately by [`scripts/sample_ttbar_pu0.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/sample_ttbar_pu0.sh) and [`scripts/sample_ttbar_pu200.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/sample_ttbar_pu200.sh). Pipeline code must **never import `colliderml` or call any download API**. If the input is missing, it fails fast with a clear error.
* Running Ray and Spark at the same time (see §6).

---

## 2. Cluster & Resource Parity

### 2.1 Hardware inventory

| Host | Tailscale IP | Physical cores / threads | RAM (GiB) | GPU |
|---|---|---|---|---|
| `thor-01` | `100.76.228.16` | 6 Cores / 6 Threads | 62GiB | NVIDIA TITAN V (12 GB) |
| `thor-02` | `100.106.57.105` | 6 Cores / 6 Threads | 62GiB | NVIDIA TITAN V (12 GB) |
| `zagreus-01` | `100.111.234.100` | 8 Cores / 16 Threads  | 30 GiB | — |
| `zagreus-02` | `100.124.193.87` | 8 Cores / 16 Threads  | 30 GiB | — |
| `zagreus-03` | `100.92.15.99` | 8 Cores / 16 Threads  | 30 GiB | — |
| `mithras-01` | `100.83.26.41` | 4 Cores / 4 Threads | 3 GiB  | — |
| `mithras-02` | `100.74.208.127` | 4 Cores / 4 Threads | 7 GiB  | — |

### 2.2 Per-node caps (the same for both frameworks)

* **All 7 nodes are compute nodes in both frameworks.** `thor-01` hosts the Ray head / Spark master + driver **and** a Ray worker / Spark worker.
* Every CPU cap is a multiple of `C_xgb = 3` (total **63 CPUs** across the cluster = 21 × 3-core Spark executors = 63 Ray CPUs) so Spark executors pack identically to Ray workers.
* Locked per-node limits (`configs/cluster.yaml`, enforced by Docker `cpus` / `mem_limit` and framework flags):

| Host | Tailscale IP | CPUs (`C_node`) | Container `mem_limit` | Ray memory (`--memory`) | Ray object store | Ray `/dev/shm` | Spark worker memory | GPUs |
|---|---|---:|---|---|---|---|---|---:|
| `thor-01` | `100.76.228.16` | 6 | `52g` | `38 GiB` | `12 GiB` | `14g` | `48g` | 1 |
| `thor-02` | `100.106.57.105` | 6 | `56g` | `42 GiB` | `12 GiB` | `14g` | `52g` | 1 |
| `zagreus-01` | `100.111.234.100` | 15 | `26g` | `19 GiB` | `6 GiB` | `7g` | `24g` | 0 |
| `zagreus-02` | `100.124.193.87` | 15 | `26g` | `19 GiB` | `6 GiB` | `7g` | `24g` | 0 |
| `zagreus-03` | `100.92.15.99` | 15 | `26g` | `19 GiB` | `6 GiB` | `7g` | `24g` | 0 |
| `mithras-02` | `100.74.208.127` | 3 | `5500m` | `4.0 GiB` | `1.0 GiB` | `1536m` | `4g` | 0 |
| `mithras-01` | `100.83.26.41` | 3 | `2560m` | `1.8 GiB` | `0.5 GiB` | `640m` | `1800m` | 0 |

> [!IMPORTANT]
> **`mithras-01` (3 GiB physical RAM) is the cluster memory bottleneck.** Size `ttbar_pu200` shards so 1/7 of the training split fits comfortably within ~1 GiB on `mithras-01` (and tune `train_executor_memory` if needed).

| Setting | Ray (`ray start`) | Spark standalone worker |
|---|---|---|
| CPUs | `--num-cpus=C_node` | `--cores C_node` |
| Memory | `--memory=M_node` + `--object-store-memory=O_node` | `--memory <spark_worker_memory>` |
| GPUs (thor only) | `--num-gpus=1` | `spark.executor.resource.gpu.amount=1` |
| Bind IP | `--node-ip-address=<tailscale IP>` | `SPARK_LOCAL_IP=<tailscale IP>` & `--host <tailscale IP>` |

> [!WARNING]
> UFW only allows traffic on `tailscale0`. If either framework auto-detects the campus LAN IP, the cluster will hang. **Always bind to the Tailscale IP explicitly.**

### 2.3 Distributed XGBoost layout (locked)

* **CPU benchmark (primary):** `num_workers = 7`, **one XGBoost worker per node**, each with `C_xgb = min(C_node over all nodes)` threads. XGBoost is bulk-synchronous, so the slowest node sets the pace either way. Using the same uniform per-worker size makes both frameworks equivalent.
  * Ray: `ScalingConfig(num_workers=7, resources_per_worker={"CPU": C_xgb}, placement_strategy="STRICT_SPREAD")`.
  * Spark: one executor per node (`spark.executor.cores=C_xgb`, `spark.task.cpus=C_xgb` in the training session), `SparkXGBClassifier(num_workers=7)`.
* **GPU benchmark (secondary, optional):** ETL still runs on all 7 nodes (CPU). Training/tuning uses `num_workers = 2` on `thor-01` + `thor-02`, `device="cuda"`, `tree_method="hist"`, in both frameworks.
* **Trials run one at a time** (`max_concurrent_trials = 1` / sequential `fitMultiple`). Each trial uses the full layout above. Spark barrier mode fails if a job asks for more slots than the cluster has, and concurrent trials would make the timing comparison unfair anyway.

---

## 3. Locked Data Contract

### 3.1 Input (read-only)

```text
<input_dir>/<channel>_<pileup>_tracks/data/<channel>_<pileup>_tracks/*.parquet
<input_dir>/<channel>_<pileup>_particles/data/<channel>_<pileup>_particles/*.parquet
```
* `input_dir` defaults to `/data/colliderml_sample/CERN__ColliderML-Release-1` (what `./scripts/sample_ttbar_pu0.sh` writes to `/mnt/shared/colliderml_sample`).
* Projected columns only: tracks → `event_id, majority_particle_id, d0, z0, phi, theta, qop, hit_ids`; particles → `event_id, particle_id, pdg_id`.
* Before the run, the input **fingerprint** goes into the report: file list, total bytes and number of events.
* `particle_id` / `majority_particle_id` are **`uint64`**. Never cast them to a signed 64-bit int (overflow risk). Spark reads them as `DecimalType(20,0)`, Arrow as `uint64`. Join on the native type.

### 3.2 Transform order (locked; both frameworks follow it exactly)

1. Explode tracks (all list columns have equal length per event) and explode particles.
2. `n_hits = len(hit_ids)`. Drop `hit_ids`.
3. Inner join on `(event_id, majority_particle_id) == (event_id, particle_id)`. Drop both id columns right after.
4. Numeric guards: keep `qop != 0` and `0 < theta < π`.
5. Derived features, **computed in float64 and stored as float32**: `p = |1/qop|`, `pt = p·sin(theta)`, `eta = −ln(tan(theta/2))`.
6. Drop rows where any of the 9 features is null / NaN / ±inf.
7. Keep only signed `pdg_id ∈ PDG_TO_LABEL` and map it to `label` (int32).
8. Split by event: `bucket = event_id mod 100` → `train: bucket < 70`, `val: 70 ≤ bucket < 85`, `test: bucket ≥ 85`. (The plain modulo is the same in NumPy and Spark, `F.pmod(event_id, 100)`. Hash functions differ between frameworks and **must not** be used.)
9. Keep `event_id` in the written splits (for the leakage test). It is **never** a model feature.
10. **Repartition** the output to `≥ 3 × total cluster cores` blocks/partitions. Small inputs (e.g. the 200-event sample is 1 file) otherwise run on a single node.
11. **Write** one Hive-partitioned dataset to `/data/processed/<framework>/<run_id>/split={train,val,test}/*.parquet` (columns: 9 `float32` features, `int32` `label`, `uint32` `event_id`). This write ends the ETL stage (see §5.2).

### 3.3 Locked constants (`common/constants.py`, imported by both pipelines)

```python
FEATURE_COLS = ["d0", "z0", "phi", "theta", "qop", "n_hits", "p", "pt", "eta"]  # order is locked
LABEL_COL = "label"
NUM_CLASSES = 8
PDG_TO_LABEL = {211: 0, -211: 1, 321: 2, -321: 3, 2212: 4, -2212: 5, -11: 6, 11: 7}
LABEL_TO_PDG = {v: k for k, v in PDG_TO_LABEL.items()}
SPLIT_BOUNDS = {"train": (0, 70), "val": (70, 85), "test": (85, 100)}

XGB_BASE_PARAMS = {
    "objective": "multi:softprob",
    "num_class": 8,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "max_depth": 6,
    "learning_rate": 0.1,      # == eta
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "max_bin": 256,
    "seed": 42,
}
NUM_BOOST_ROUND = 300
EARLY_STOPPING_ROUNDS = 20       # monitored on the val split

PARAM_GRID = {                   # 8 configs, the same in both frameworks
    "max_depth": [6, 8],
    "learning_rate": [0.05, 0.1],
    "min_child_weight": [1.0, 5.0],
}
SELECTION_METRIC = ("val_mlogloss", "min")
```
* No class weights / sample weights in either framework.
* All features are `float32`. `label` is `int32`.

---

## 4. Locked ML Metrics

### 4.1 Model selection
* **Baseline:** one fit with `XGB_BASE_PARAMS` on `train`, early-stopped on `val`.
* **Tune:** one fit per `PARAM_GRID` config (grid search, no ASHA / no CV in the head-to-head run), each on `train` and early-stopped on `val`. The best config is picked by **final val mlogloss**.
* **Final model = the best tuned model as trained** (no refit on train+val). `test` is used **only once**, in `evaluate`.

### 4.2 Metric computation (the same code for both)
Each framework only computes **two distributed aggregates** over a split:
1. `confusion_matrix`: 8×8 integer counts, `cm[true, pred]`, with `pred = argmax(probabilities)`.
2. `logloss_sum = Σ −ln(clip(p[true], 1e-15, 1))` and `n`.

Then **`common/metrics.py::metrics_from_confusion(cm, logloss_sum, n)`** (pure NumPy, unit-tested against scikit-learn) computes:

| Key | Definition |
|---|---|
| `accuracy` | trace(cm) / n |
| `macro_f1` (**primary**) | mean F1 over **all 8 labels**, `zero_division = 0` |
| `weighted_f1` | F1 weighted by support |
| `macro_precision`, `macro_recall` | mean over 8 labels, `zero_division = 0` |
| `per_class` | `{pdg_id: {precision, recall, f1, support}}` for all 8 labels |
| `mlogloss` | logloss_sum / n |
| `confusion_matrix` | the 8×8 list |

Metrics are reported for `val` and `test`, for both the baseline and the tuned model.

> [!NOTE]
> "Same metrics" means **the same definitions, code and data**. The values won't match bit-for-bit, because distributed `hist` quantile sketches depend on how rows are partitioned across workers. Expect |Δ macro_F1| ≲ 0.01. ETL row counts and class counts **must** match exactly (parity test, §7.3).

---

## 5. Instrumentation

### 5.1 Resource monitor (framework-agnostic)

Each framework's own metrics (Ray dashboard, Spark UI) measure different things in different ways, so neither is the source of truth. A single **monitor agent** (`src/cern_colliderml_bigdata/monitor/agent.py`) runs on **all 7 nodes** as its own compose profile (`monitor`, reusing the `colliderml-compute` image), **always on** and independent of Ray/Spark. Every compute container sets `cgroup_parent: benchmark.slice` so `/sys/fs/cgroup/benchmark.slice` captures framework-only CPU and RAM usage. It samples at **1 Hz**:

| Group | Fields | Source |
|---|---|---|
| Host CPU | `cpu_pct_total`, `cpu_pct_per_core[]`, `load1` | `psutil` |
| Host memory | `mem_used_bytes`, `mem_available_bytes`, `swap_used_bytes` | `psutil` |
| Compute container | `ctr_cpu_usage_usec` (cumulative), `ctr_mem_current_bytes`, `ctr_mem_peak_bytes` | cgroup v2 files of the `ray-node` / `spark-node` container (`/sys/fs/cgroup/...`, mounted read-only) |
| GPU (thor only) | `gpu_util_pct`, `gpu_mem_used_bytes`, `gpu_power_w` | NVML (`nvidia-ml-py`) |
| Network | `net_rx_bytes`, `net_tx_bytes` on `tailscale0` (cumulative) | `psutil` |
| Disk | `disk_read_bytes`, `disk_write_bytes` (cumulative) | `psutil` |

* Each row has the epoch timestamp `ts` and `host`. Rows are buffered locally and flushed every 30 s to `/data/telemetry/raw/<host>/<YYYY-MM-DD>.csv`, so the monitor adds almost no I/O to SeaweedFS.
* The container-level cgroup counters attribute usage to the framework precisely. Host-level counters include SeaweedFS/Tailscale background load, which is why we take an idle baseline (§6).
* **Clock sync:** stage markers come from the driver on `thor-01` and samples from each node. Preflight checks `timedatectl show -p NTPSynchronized` on every node.

### 5.2 Stage timing

`common/timing.py::StageTimer` is a context manager. For each stage it records `start_ts`/`end_ts` (epoch, for joining with telemetry) and `wall_sec` (`perf_counter`).

| Stage | Starts | Ends (must force execution) |
|---|---|---|
| `startup` | before `ray.init` / `SparkSession.builder` | all 7 nodes registered (`len(alive ray.nodes()) == 7` / 7 executors registered) |
| `etl` | read Parquet | processed splits **written** to `/data/processed/...` |
| `stats` | — | class/split counts from the written splits (timed but **excluded** from ETL time) |
| `train_baseline` | read processed splits | baseline model fitted + saved |
| `tune` | — | all 8 grid configs fitted, best selected |
| `evaluate` | load best model | test inference done + metrics computed + report written |
| `total` | `startup` start | `evaluate` end |

> [!WARNING]
> Ray Data and Spark are both **lazy**. A stage that ends without an action (write / count / materialize) gets its work attributed to the next stage. Every stage boundary above ends with an action. Intermediate row counts (exploded/matched/cleaned) need extra jobs, so they are collected only with `--collect-stats` and **never in timed benchmark runs**.

Framework-native detail is kept as a supplement: Ray `ds.stats()` text and Spark event logs (`spark.eventLog.dir=/data/spark-events`).

### 5.3 Run report (one schema for both: `common/report.py`)

Written to `/data/results/<framework>/<run_id>/report.json` and validated against a JSON schema in tests:

```json
{
  "schema_version": 1,
  "framework": "ray | spark",
  "versions": {"framework": "", "xgboost": "", "python": "", "java": null},
  "run_id": "", "repetition": 1, "git_commit": "", "config_file": "", "config_sha256": "",
  "variant": "cpu | gpu",
  "dataset": {"name": "ttbar_pu0", "input_dir": "", "n_files": {"tracks": 0, "particles": 0}, "bytes": 0, "events": 0},
  "cluster": {"nodes": [{"host": "", "cpus": 0, "memory_gb": 0, "gpus": 0}], "xgb_num_workers": 7, "xgb_cpus_per_worker": 0},
  "data_stats": {"rows": {"train": 0, "val": 0, "test": 0}, "class_counts": {"train": [0,0,0,0,0,0,0,0], "val": [], "test": []}},
  "stages": [{"name": "etl", "start_ts": 0.0, "end_ts": 0.0, "wall_sec": 0.0}],
  "throughput": {"etl_rows_per_sec": 0.0, "train_rows_per_sec": 0.0, "inference_rows_per_sec": 0.0},
  "models": {
    "baseline": {"params": {}, "best_iteration": 0, "metrics": {"val": {}, "test": {}}},
    "tuned":    {"params": {}, "best_iteration": 0, "trials": [{"params": {}, "val_mlogloss": 0.0, "wall_sec": 0.0}], "metrics": {"val": {}, "test": {}}}
  }
}
```

### 5.4 Summarizer

`monitor/summarize.py <report.json>` joins the report's stage windows with the telemetry CSVs and writes `resources.json` next to the report. For each **stage × node**:
`cpu_core_seconds` (from the container cgroup delta), `cpu_pct_avg/peak`, `mem_peak_bytes`, `mem_avg_bytes`, `gpu_util_avg/peak`, `gpu_mem_peak`, `net_rx/tx_bytes`, `disk_read/write_bytes`. It also writes cluster totals and the idle-baseline values. `scripts/compare_runs.py` combines all runs into a Ray-vs-Spark table (median and IQR across repetitions).

---

## 6. Run Protocol (mutual exclusion & fairness)

All runs are launched from **`thor-01`** with `python scripts/run_benchmark.py --framework {ray|spark} --config configs/<x>.yaml --repetition N`:

1. **Lock:** `fcntl.flock` on `/var/lock/colliderml-benchmark.lock` (only `thor-01` launches runs, so a local lock is reliable; don't rely on `O_EXCL` over FUSE).
2. **Preflight (`scripts/cluster.py check`, abort on failure):**
   * The **other** framework is fully down on all 7 nodes: no `ray-head`/`ray-worker` or `spark-master`/`spark-worker` container, nothing listening on 6379/8265 (Ray) or 7077/8090 (Spark). An idle Ray cluster still holds its object-store memory, so it has to be stopped, not just left idle.
   * `/mnt/shared` is a SeaweedFS FUSE mount on every node (`mount | grep /mnt/shared`).
   * The input exists and its fingerprint is recorded. No network fetch.
   * NTP is synced (`timedatectl show -p NTPSynchronized --value == yes`). For `--variant gpu`, `nvidia-smi -L` works on `thor-01` and `thor-02`.
   * `colliderml-monitor` is running on all 7 nodes.
3. Start the framework cluster (`scripts/cluster.py up {ray|spark}`) with the §2.2 caps (`RAY_AUTH_MODE=disabled` is set on Ray containers).
4. Drop page caches on all nodes (`scripts/cluster.py drop-caches`: `sync; echo 3 > /proc/sys/vm/drop_caches`) so every run starts **cold**, then record a **60 s idle baseline**.
5. Run the pipeline driver via `docker exec` on `thor-01` (`ray-head` or `spark-worker`).
6. Wait 30 s, then **stop the framework cluster on all nodes** (`scripts/cluster.py down {ray|spark}`).
7. Write `protocol.json`, release the lock, and run `python -m cern_colliderml_bigdata.monitor.summarize`.

#### Cluster Runbook (from `thor-01`)
```bash
python scripts/cluster.py sync
python scripts/cluster.py build
python scripts/cluster.py up monitor
# Interleaved ABBA repetitions:
python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 1
python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 1
python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 2
python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 2
python scripts/compare_runs.py --results-root /data/results --out /data/results/comparison.md
```

* **Repetitions:** ≥ 3 per framework, interleaved ABBA (`ray, spark, spark, ray, ray, spark`) to cancel drift. Report the median and IQR.
* `dev` (pu0 sample) is for correctness only. Head-to-head numbers come from `benchmark` (pu200). With 200–1000 events, framework overhead dominates and timings mean little.

### 6.1 Port map (avoid collisions with SeaweedFS on `--net=host`)

| Service | Port | Note |
|---|---|---|
| SeaweedFS master / filer / volume | 9333 / 8888 / 8080 (+10000 for gRPC: 19333, 18888, 18080) | already deployed |
| Spark master RPC / UI | 7077 / **8090** | default UI 8080 **collides** with the SeaweedFS volume server → `--webui-port 8090` |
| Spark worker UI | **8091** | `--webui-port 8091` |
| Spark history server | **18090** | default 18080 **collides** with SeaweedFS volume gRPC |
| Spark driver / block manager | 7078 / 7079 | `spark.driver.port`, `spark.blockManager.port` |
| Ray GCS / dashboard / node / object | 6379 / 8265 / 6380 / 6381 | defaults OK |
| Ray worker ports | **20000–29999** | moved off default `10002–19999` so Ray never collides with SeaweedFS gRPC (`18080/18888/19333`) |

---

## 7. Testing Strategy (pytest)

Markers: `unit` (default, runs on a laptop), `integration` (needs the pu0 sample on `/data`), `cluster` (needs the live cluster).

### 7.1 Shared fixtures (`tests/conftest.py`)
A **hand-written synthetic dataset** (≈ 6 events) written to `tmp_path` in the exact §3.1 directory layout and Arrow types (`uint32`, `uint64` ids, `list<list<uint32>>` hit_ids). It deliberately includes:
`qop == 0`, `theta == 0`, `theta == π`, a NaN feature, an unmatched track, a non-top-8 `pdg_id` (e.g. 13), both signs of every species, and event_ids that land in each split.
The **expected output** is a hard-coded table (checked by hand once), not recomputed by the code under test.

### 7.2 Unit tests

| Area | Tests |
|---|---|
| `common/constants` | 9 features in locked order; 8 unique contiguous labels; inverse map round-trips |
| `common/metrics` | `metrics_from_confusion` == scikit-learn (`f1_score(labels=range(8), zero_division=0)`, `log_loss`) on random data; a class missing from y_true/y_pred; perfect / all-wrong edge cases |
| `common/report` | a generated report validates against the JSON schema; missing stage → error |
| `common/timing` | stage order, monotonic timestamps, exceptions still close the stage |
| `common/paths` | missing input dir → `FileNotFoundError`; file discovery and fingerprint |
| `monitor/agent` | one sample with mocked `psutil`/NVML/cgroup files has all fields; no-GPU host → null GPU fields, no crash |
| `monitor/summarize` | synthetic telemetry + stage windows → correct cpu_core_seconds / peaks |
| `ray_pipeline/etl` (`ray.init(num_cpus=2)`) | synthetic → equals expected table; schema (9 × float32 + int32 label + event_id); no id columns; no event_id shared between splits |
| `spark_pipeline/etl` (`local[2]`) | same assertions as Ray; plus `explain()` contains no `BatchEvalPython`/`ArrowEvalPython` (no Python UDFs) |
| `*/train` | 5-round fit on synthetic data returns a model; params passed == `XGB_BASE_PARAMS` (+ grid overrides) |
| `*/evaluate` | aggregates produce an 8×8 cm with `sum == n` even when some classes are absent; logloss_sum matches NumPy |
| No-pull guard | a static test that greps pipeline packages for `colliderml` imports / `download` calls |

### 7.3 Integration / parity tests
* `test_cross_framework_parity.py`: run both ETLs on the pu0 sample and check that **per-split row counts and per-class counts are identical**, the sorted feature values match within 1e-6, and the event_id sets per split are identical.
* `test_polars_oracle.py`: both ETL outputs match a Polars reference implementation (built from `notebooks/test_etl.py` plus the §3.2 guards).
* `cluster`: `startup` sees 7 nodes / 7 executors; a tiny end-to-end run writes a valid report.

---

## 8. Repository Layout (shared + both pipelines)

```text
configs/
├── cluster.yaml                 # 7-node hardware & identical framework caps
├── dev_pu0.yaml                 # unified config read by BOTH frameworks (cluster pu0)
├── benchmark_pu200.yaml         # unified config for full pu200 benchmark
└── local_smoke.yaml             # local single-machine smoke config
docker/
├── Dockerfile.compute           # unified image: Python 3.13, OpenJDK 21, pyspark, ray, xgboost
├── docker-compose.yml           # profiles: storage-*, monitor, ray-head/worker, spark-master/worker
└── docker-compose.gpu.yml       # NVIDIA GPU device reservations for thor-01 and thor-02
scripts/
├── cluster.py                   # SSH + Docker Compose sync, build, up, down, check, drop-caches
├── run_benchmark.py             # §6 protocol runner (lock, preflight, idle baseline, teardown)
├── compare_runs.py              # median & IQR summary table (Markdown + CSV)
├── sample_ttbar_pu0.sh          # standalone ColliderML pu0 download helper
└── sample_ttbar_pu200.sh        # standalone ColliderML pu200 download helper
src/cern_colliderml_bigdata/
├── common/          constants.py  paths.py  metrics.py  report.py  timing.py  config.py
├── monitor/         agent.py  summarize.py
├── ray_pipeline/    etl.py  train.py  tune.py  evaluate.py  main.py
└── spark_pipeline/  session.py  etl.py  train.py  tune.py  evaluate.py  main.py
tests/
├── conftest.py
├── oracle_polars.py
├── common/  monitor/  ray_pipeline/  spark_pipeline/
├── integration/
└── cluster/
```

**Installed dependencies** (`pyproject.toml`): `ray[data,train,tune]==2.60.1`, `pyspark==4.3.0`, `xgboost>=3.0`, `aiohttp>=3.9`, `psutil`, `nvidia-ml-py`, `pyyaml`, `jsonschema`. Dev group: `pytest`, `scikit-learn`, `jdk4py` (for local Spark tests without system Java).
