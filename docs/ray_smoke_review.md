# Ray Smoke Test Review (`local-ray`) & Warning Remediation Guide

Summary of the local smoke run (`uv run python -m cern_colliderml_bigdata.ray_pipeline.main --config configs/local_smoke.yaml --run-id local-ray`) and how to address each warning or noteworthy observation.

---

## 1. Run Overview

The smoke test exited cleanly (`exit code 0`) in **70.33 s** on `thor-01` (local mode, 2 CPUs, 1,000 `ttbar_pu0` events → **59,841** cleaned tracks: `41,688` train / `8,835` val / `9,318` test).

| Stage | Wall Time (s) | Notes |
|---|---:|---|
| `startup` | 2.37 | Local Ray init (`2` CPUs, `0` GPUs) |
| `etl` | 6.17 | ~9,692 rows/s (explode, join, features, Hive split write) |
| `stats` | 2.53 | Per-split & 8-class counts |
| `train_baseline` | 13.53 | ~3,082 rows/s (`max_depth=6`, 20 rounds) |
| `tune` | 32.93 | 2 sequential trials (`max_depth=4`: 14.26 s, `max_depth=6`: 14.29 s) |
| `evaluate` | 12.80 | 4 split passes (baseline + tuned × val + test; ~2,963 rows/s on final test) |
| **`total`** | **70.33** | Validated `report.json` written to `.bench/results/ray/local-ray/report.json` |

**Tuned Model Metrics (Test Split):**
* Best config: `max_depth=4` (`val_mlogloss = 0.9268` vs `0.9269` for `max_depth=6`)
* `accuracy = 0.7545`, `mlogloss = 0.9328`, `weighted_f1 = 0.6517`, `macro_f1 = 0.2399`
* Both baseline and tuned models stopped at `best_iteration = 19` (the 20-round cap in `local_smoke.yaml`), so majority pions (`π±`) reached `F1 ≈ 0.85–0.87` while rare species (`K±`, `p`, `p~`) remained at `0.0` F1. This is expected for a 20-round smoke test; full configs use `num_boost_round: 300`.

---

## 2. Warnings & Items of Notice (with Fixes)

### 1. Deprecated `concurrency` argument in `map_batches` — **Fixed**
* **Status:** Fixed in `src/cern_colliderml_bigdata/ray_pipeline/evaluate.py` (`compute=ray.data.ActorPoolStrategy(size=...)`).
* **Observed:**
  ```text
  WARNING util.py:650 -- The argument ``concurrency`` is deprecated in Ray 2.51. Please specify argument ``compute`` instead.
  ```
* **Where:** `src/cern_colliderml_bigdata/ray_pipeline/evaluate.py` (`evaluate_dataset`).
* **Why:** Ray 2.51+ deprecated `concurrency=` on `Dataset.map_batches` in favor of `compute=ray.data.ActorPoolStrategy(...)`.
* **How to fix:** Replace `concurrency=int(cfg.ray.inference_actors)` in `evaluate.py` with:
  ```python
  compute=ray.data.ActorPoolStrategy(size=int(cfg.ray.inference_actors))
  ```

### 2. Brief CPU saturation warning during `evaluate` (Local Config Only)
* **Observed:**
  ```text
  WARNING dataset.py:8601 -- Warning: The Ray cluster currently does not have any available CPUs. The Dataset job will hang unless more CPUs are freed up.
  ```
* **Why:** In `configs/local_smoke.yaml`, local Ray starts with 2 CPUs (`local_cores: 2`) and spawns 2 `BoosterPredictor` actors (`inference_actors: 2`, 1 CPU each), briefly occupying 2/2 CPUs during actor startup. Because `ds.materialize()` runs beforehand, it does **not** deadlock and finishes in ~1.7 s. (On the 7-node cluster, 63 CPUs are available vs. 21 actor CPUs, so this does not occur.)
* **How to fix:** In `configs/local_smoke.yaml`, set `ray.inference_actors: 1` (or bump `spark.local_cores: 4` so local Ray starts with 4 CPUs).

### 3. Local Ray auto-bound to campus LAN IP (`143.54.51.76`) — **Fixed**
* **Status:** Fixed in `src/cern_colliderml_bigdata/ray_pipeline/main.py` (`_node_ip_address="127.0.0.1"` in local mode; Tailscale `--node-ip-address` in cluster mode).
* **Observed (in `raylet.out` / `gcs_server.out`):**
  ```text
  node ... with address: 143.54.51.76
  ```
* **Why:** `ray.init()` in local mode did not pin a bind address, so Ray picked `thor-01`'s physical Ethernet IP. This is harmless for a single-machine local test, but would hang a multi-node cluster because UFW blocks Ethernet (`tailscale0` only).
* **How to fix:**
  * **Cluster runs:** Already handled—`docker/docker-compose.yml` passes `--node-ip-address=${NODE_IP}` (`100.x.y.z` Tailscale IP from `configs/cluster.yaml`).
  * **Local runs (optional):** In `src/cern_colliderml_bigdata/ray_pipeline/main.py` (`_init_ray`), pass `_node_ip_address="127.0.0.1"` when `cfg.local` is `True` to keep local smoke runs strictly on loopback.

### 4. High worker process count warning (`worker_pool.cc:1796`) (Harmless Locally)
* **Observed:**
  ```text
  WARNING: 8 PYTHON worker processes have been started ... which is 4x the maximum expected startup concurrency (2).
  ```
* **Why:** Ray Train V2 and Ray Tune spawn lightweight `0`-CPU / fractional-resource helper actors (`TrainController`, `DatasetManager`, `SplitCoordinator`, `PlacementGroupCleaner`, `trial_fn`) alongside the 2 training workers.
* **How to fix:** No fix needed—expected on a 2-CPU local session; disappears on higher-CPU cluster nodes.

### 5. Harmless Upstream Ray 2.60.1 Log Noise (No Action Required)
* **`RayDeprecationWarning: ExecutionOptions.exclude_resources is deprecated`** — emitted internally by Ray Train V2's `DatasetManager`. Fixed upstream in future Ray releases.
* **`WARNING utils.py:33 -- Truncating long operator name to 100 characters`** — progress bar display truncation only. Can be silenced with `ray.data.DataContext.get_current().DEFAULT_ENABLE_PROGRESS_BAR_NAME_TRUNCATION = False`.
* **`WARNING monitor.py:222 -- prometheus_client not found`** — Ray's optional Prometheus exporter; not needed because resource telemetry is collected by `src/cern_colliderml_bigdata/monitor/agent.py`.
* **`Worker exits unexpectedly ... SIGTERM` (in `gcs_server.out`)** — normal teardown of Ray Train/Tune actors when each trial finishes.
