# Ray ML Pipeline Design Specification: CERN ColliderML Particle Identification (PID)

> **Target Executor:** Antigravity (Autonomous Coding & Execution Agent)  
> **Project Context:** Distributed ML Benchmark (Ray vs. Apache Spark) on a 7-node bare-metal cluster (`thor-01` as Ray Head; `thor-02`, `zagreus-01..03`, `mithras-01..02` as Workers).  
> **ML Task:** 8-Class Particle Identification (PID) using Distributed **XGBoost** across the full **Ray AI Runtime (Ray Data, Ray Train, Ray Tune, Ray Core/Inference)**.

---

## 1. System & Infrastructure Context

* **Cluster Topology:**
  * **Ray Head / Coordinator:** `thor-01` (`100.76.228.16`, NVIDIA TITAN V)
  * **Ray Workers:** `thor-02` (`100.106.57.105`, NVIDIA TITAN V), `zagreus-01..03`, `mithras-01..02`
  * **Network:** Tailscale mesh (`--net=host` in Docker).
* **Shared Distributed Storage (SeaweedFS FUSE):**
  * Host path: `/mnt/shared`
  * Container mount path: `/data` (configurable via `--data-dir` / `DATA_DIR` env var).
  * **Important:** All Ray Train checkpoints, Ray Tune experiment logs, and intermediate Parquet artifacts **must** be written to shared storage (e.g., `/data/ray_results`) so every worker node has POSIX read/write access.
* **Execution Modes:**
  * `--mode dev`: Runs on `ttbar_pu0` sample shards (fast validation, low resource usage).
  * `--mode benchmark`: Runs on full `ttbar_pu200` shards across all cluster nodes with telemetry/timing instrumentation enabled.

---

## 2. Data Contract & Feature Specification

### 2.1 Raw Input Tables (Apache Parquet)
Raw ColliderML tables store **one collision event per row** (`event_id`) with jagged/nested list columns (`list<float32>`, `list<uint64>`, `list<list<uint32>>`):
1. **`tracks`:** `event_id`, `majority_particle_id`, `d0`, `z0`, `phi`, `theta`, `qop`, `hit_ids`
2. **`particles`:** `event_id`, `particle_id`, `pdg_id`

### 2.2 Locked Feature Set ($X$ — 9 Columns)
All features are derived strictly from reconstructed detector-level `tracks` (no truth-level leakage from `particles`):

| Feature | Type | Definition / Formula |
| :--- | :--- | :--- |
| `d0` | `float32` | Transverse impact parameter (raw) |
| `z0` | `float32` | Longitudinal impact parameter (raw) |
| `phi` | `float32` | Azimuthal angle (raw) |
| `theta` | `float32` | Polar angle (raw) |
| `qop` | `float32` | Charge over momentum, $q / p$ (raw) |
| `n_hits` | `int32` | Number of silicon detector hits: `len(hit_ids)` |
| `p` | `float32` | Total momentum: $p = \left|\frac{1}{\text{qop}}\right|$ |
| `pt` | `float32` | Transverse momentum: $p_T = \left|\frac{1}{\text{qop}}\right| \cdot \sin(\theta)$ |
| `eta` | `float32` | Pseudorapidity: $\eta = -\ln\left(\tan\left(\frac{\theta}{2}\right)\right)$ |

### 2.3 Target Variable ($y$ — 8 Classes)
* **Source:** Signed `particles.pdg_id` (particle vs. antiparticle preserved; do **not** take `abs(pdg_id)`).
* **Class Filter & Contiguous Mapping (`0..7`):**
  ```python
  PDG_TO_LABEL = {
      211: 0,    # pi+
      -211: 1,   # pi-
      321: 2,    # K+
      -321: 3,   # K-
      2212: 4,   # p
      -2212: 5,  # p~
      -11: 6,    # e+
      11: 7,     # e-
  }
  ```
* Rows with `pdg_id` outside `PDG_TO_LABEL` are dropped.

### 2.4 Cleaning & Leakage Prevention Rules
1. **Numerical Guards (Critical for `pu200`):**
   * Filter `qop != 0` (prevents division by zero in `p` and `pt`).
   * Filter `0 < theta < pi` (prevents `tan(theta / 2) <= 0` or `inf` in `eta`).
   * Drop any rows containing `NaN`, `null`, or `±inf` across the 9 features or target.
2. **Leakage Prevention:**
   * Drop `majority_particle_id` and `particle_id` immediately after the inner join.
   * **Event-Level Split:** Split into `train` (70%), `val` (15%), and `test` (15%) deterministically by `event_id` (e.g., `hash(event_id) % 100` or `event_id % 100`: `<70` train, `70..84` val, `>=85` test) so tracks from the same collision never leak across splits.
   * Drop `event_id` before passing data to XGBoost.

---

## 3. End-to-End Ray Architecture

```text
Raw Parquet on SeaweedFS (/data/...)
   │
   ▼
[1. Ray Data — Distributed ETL]
   ├── Read tracks & particles Parquet shards in parallel
   ├── Explode jagged list columns (1 row = 1 track / 1 particle)
   ├── Distributed inner join on (event_id, majority_particle_id == particle_id)
   ├── Feature engineering (n_hits, p, pt, eta) + numerical guards
   ├── Filter top-8 pdg_id & map to label (0..7)
   ├── Deterministic event_id split -> train / val / test
   └── Materialize / write partitioned Parquet splits (or stream directly)
   │
   ▼
[2. Ray Tune + Ray Train — Distributed HPO & Training]
   ├── Ray Tune (Tuner + ASHAScheduler) searches XGBoost hyperparameters
   ├── Each trial invokes Ray Train (XGBoostTrainer) with ScalingConfig
   ├── Objective: multi:softprob, num_class=8, eval_metric=["mlogloss", "merror"]
   └── Checkpoints & trial metrics saved to /data/ray_results/
   │
   ▼
[3. Best Model Evaluation & Batch Inference (Ray Data)]
   ├── Load best XGBoost checkpoint from Ray Tune ResultGrid
   ├── Run distributed batch inference on test split via Ray Data map_batches
   ├── Compute Macro F1-score, Per-Class F1, LogLoss, Confusion Matrix
   └── Export structured benchmark report (JSON) to /data/ray_results/metrics/
```

---

## 4. Detailed Component Design

### 4.1 Component 1: Ray Data ETL (`src/ray_pipeline/etl.py`)
* **Ingestion:** Use `ray.data.read_parquet()` pointing to the `tracks` and `particles` directories.
* **Explode & Feature Computation:**
  * Implement vectorized batch transforms using `map_batches(..., batch_format="pyarrow")` (or `polars`/`pandas` inside `map_batches` for fast list explosion without Python row loops).
  * **Performance Note:** Because `tracks` and `particles` are both keyed by `event_id` and originate from aligned shards, avoid naive all-to-all shuffles where possible:
    * Perform per-batch list explosion of `tracks` and `particles` first, projecting only required columns (`event_id`, `majority_particle_id`, `d0`, `z0`, `phi`, `theta`, `qop`, `n_hits` for tracks; `event_id`, `particle_id`, `pdg_id` for particles) to minimize memory footprint before the join.
    * Execute the distributed inner join on `("event_id", "majority_particle_id")` == `("event_id", "particle_id")`.
* **Derived Features & Filtering:**
  * Compute `p`, `pt`, `eta` using NumPy/PyArrow vectorized ops.
  * Apply cleaning filters (`qop != 0`, `0 < theta < np.pi`, finite check) and `PDG_TO_LABEL` mapping.
* **Event-Level Split & Caching:**
  * Assign split via `event_id % 100`.
  * Support `--materialize-etl` flag to write processed `train/`, `val/`, `test/` Parquet datasets to `/data/processed/ray_pid/` so Ray Tune trials can stream clean data without repeating ETL on every trial.

### 4.2 Component 2: Ray Train (`src/ray_pipeline/train.py`)
* **Trainer:** Use `ray.train.xgboost.XGBoostTrainer` (or Ray Train v2 `ScalingConfig` + `XGBoostReportCallback`).
* **Training Parameters (Baseline):**
  ```python
  base_params = {
      "objective": "multi:softprob",
      "num_class": 8,
      "eval_metric": ["mlogloss", "merror"],
      "tree_method": "hist",
      "max_depth": 6,
      "eta": 0.1,
      "subsample": 0.8,
      "colsample_bytree": 0.8,
      "seed": 42,
  }
  ```
* **Scaling Configuration:**
  * Configurable via CLI (`--num-workers`, `--cpus-per-worker`, `--use-gpu`).
  * Default CPU benchmark mode: `use_gpu=False`, `num_workers` scaled to cluster nodes (e.g., 7 workers) so CPU-only nodes (`zagreus-*`, `mithras-*`) participate equally alongside `thor-*`.
  * Optional GPU mode: `use_gpu=True`, `num_workers=2` (targeting `thor-01` and `thor-02` TITAN V GPUs with `tree_method="hist"` and `device="cuda"`).
* **Checkpointing:** Persist model checkpoints to `RunConfig(storage_path="/data/ray_results", name=experiment_name)`.

### 4.3 Component 3: Ray Tune (`src/ray_pipeline/tune.py`)
* **Orchestrator:** `ray.tune.Tuner` wrapping `XGBoostTrainer`.
* **Search Space:**
  ```python
  param_space = {
      "params": {
          "max_depth": tune.randint(4, 10),
          "eta": tune.loguniform(0.01, 0.3),
          "min_child_weight": tune.loguniform(1, 20),
          "subsample": tune.uniform(0.6, 1.0),
          "colsample_bytree": tune.uniform(0.6, 1.0),
          "reg_lambda": tune.loguniform(1e-2, 10.0),
      }
  }
  ```
* **Scheduler:** `ASHAScheduler(metric="validation-mlogloss", mode="min", max_t=num_boost_round, grace_period=10, reduction_factor=2)` for early stopping of underperforming trials.
* **Trial Concurrency:** Configurable `--num-samples` (e.g., `4` in `dev` mode, `16` in `benchmark` mode) and `--max-concurrent-trials` to prevent cluster oversubscription.

### 4.4 Component 4: Distributed Evaluation & Inference (`src/ray_pipeline/evaluate.py`)
* **Batch Inference:** Load the best `xgboost.Booster` from the winning Ray Tune checkpoint and run `test_ds.map_batches(XGBoostPredictor, compute=ray.data.ActorPoolStrategy(size=...), batch_format="pandas")` to predict class probabilities across the test split.
* **Metrics:**
  * **Primary:** Macro F1-score (handles class imbalance across the 8 species).
  * **Secondary:** Weighted F1-score, Multi-class LogLoss, Overall Accuracy, Per-class F1, and 8×8 Confusion Matrix.
* **Optional Ray Serve Endpoint (`src/ray_pipeline/serve.py`):**
  * Provide a lightweight `@serve.deployment` HTTP endpoint accepting a JSON payload of the 9 track features and returning the predicted `pdg_id`, particle name, and class probabilities. Kept optional behind `--serve` so it does not interfere with batch benchmark timings.

---

## 5. Benchmarking & Telemetry Instrumentation (`src/ray_pipeline/metrics.py`)

To support a fair comparison against Apache Spark, every pipeline run must emit a JSON report to `/data/ray_results/metrics/<run_id>.json` containing:
* `run_id`, `timestamp`, `mode` (`dev` | `benchmark`), `ray_version`, `xgboost_version`
* `cluster_resources`: total CPUs, GPUs, RAM reported by `ray.cluster_resources()`
* `data_stats`: raw event count, exploded track count, matched track count, post-filter class distribution (`0..7`), train/val/test row counts
* `timings_sec`:
  * `etl_wall_time_sec`
  * `train_wall_time_sec` (single baseline run)
  * `tune_wall_time_sec` (full HPO run)
  * `eval_wall_time_sec`
  * `total_pipeline_sec`
* `model_metrics`: `macro_f1`, `weighted_f1`, `test_mlogloss`, `accuracy`, `per_class_f1`, `best_hyperparameters`

---

## 6. Repository Structure

```text
ray_pipeline/
├── config/
│   ├── dev_pu0.yaml            # Sample pu0 paths, small num_samples & boost rounds
│   └── benchmark_pu200.yaml    # Full pu200 paths, cluster-wide scaling config
├── src/
│   └── ray_pipeline/
│       ├── __init__.py
│       ├── constants.py        # FEATURE_COLS, PDG_TO_LABEL, LABEL_TO_PDG
│       ├── etl.py              # Ray Data ETL (explode, join, features, split)
│       ├── train.py            # Ray Train XGBoostTrainer wrapper
│       ├── tune.py             # Ray Tune Tuner + ASHAScheduler
│       ├── evaluate.py         # Ray Data batch inference + Macro F1 / metrics
│       ├── serve.py            # Optional Ray Serve deployment
│       └── metrics.py          # Timing & benchmark JSON logger
├── scripts/
│   └── run_pipeline.py         # Unified CLI entrypoint (--config, --stage, --address)
├── tests/
│   └── test_etl_contract.py    # Unit tests verifying schema, 9 features, 8 labels, no leakage
└── requirements.txt            # ray[data,train,tune,serve], xgboost, pyarrow, polars, scikit-learn, pyyaml
```

---

## 7. Execution Plan & Acceptance Criteria (for Antigravity)

### Step-by-Step Execution Order
1. **Scaffold Project:** Create the directory structure, `requirements.txt`, `constants.py`, and YAML configs (`dev_pu0.yaml`, `benchmark_pu200.yaml`).
2. **Implement & Verify ETL (`etl.py`):**
   * Run on `ttbar_pu0` sample (`/mnt/shared/colliderml_sample/CERN__ColliderML-Release-1/`).
   * **Acceptance Check:** Output contains exactly 9 feature columns (`d0, z0, phi, theta, qop, n_hits, p, pt, eta`) + `label` (`0..7`), zero nulls/NaNs/Infs, no `majority_particle_id`, and zero `event_id` overlap between `train`, `val`, and `test`.
3. **Implement Baseline Training (`train.py`):**
   * Run a single `XGBoostTrainer` job on `dev_pu0.yaml` (`num_boost_round=50`).
   * **Acceptance Check:** Training completes without OOM, logs `validation-mlogloss`, and writes a valid checkpoint to shared storage.
4. **Implement Hyperparameter Tuning (`tune.py`):**
   * Run `Tuner` with `ASHAScheduler` (`num_samples=4` in dev mode).
   * **Acceptance Check:** All trials complete or are pruned cleanly by ASHA; `results.get_best_result(metric="validation-mlogloss", mode="min")` returns a valid checkpoint.
5. **Implement Evaluation (`evaluate.py`) & Unified CLI (`run_pipeline.py`):**
   * Run end-to-end: `python scripts/run_pipeline.py --config config/dev_pu0.yaml --stage all`.
   * **Acceptance Check:** Batch inference runs on the test split, prints Macro F1 and per-class F1, and writes the structured JSON benchmark report.
6. **Cluster Readiness Check:**
   * Verify `ray.init(address="auto")` connects cleanly to the Ray Head (`thor-01:6379`) when executed inside the cluster Docker container, and that all paths resolve under `/data`.