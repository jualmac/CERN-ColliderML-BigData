# Ray ML Pipeline Design: CERN ColliderML Particle Identification (PID)

> **Project Context:** Distributed ML benchmark (Ray vs. Apache Spark) on the 7-node bare-metal cluster. `thor-01` is the Ray head **and** a worker. `thor-02`, `zagreus-01..03` and `mithras-01..02` are workers.
> **ML Task:** 8-class PID with distributed **XGBoost** on Ray Data + Ray Train + Ray Tune.
> **Binding contract:** [`benchmark_protocol.md`](benchmark_protocol.md) defines the data contract, constants, metrics, instrumentation, run protocol and tests. This document only covers the **Ray-specific implementation** and does not override the protocol.

---

## 1. Infrastructure

### 1.1 Ray cluster (`docker/docker-compose.yml` profiles `ray-head` / `ray-worker`)
```bash
# thor-01 (head; also runs tasks)
ray start --head --node-ip-address=100.76.228.16 --port=6379 \
  --dashboard-host=100.76.228.16 --dashboard-port=8265 \
  --node-manager-port=6380 --object-manager-port=6381 \
  --min-worker-port=20000 --max-worker-port=29999 \
  --num-cpus=$NODE_CPUS --num-gpus=$NODE_GPUS \
  --memory=$RAY_MEMORY_BYTES --object-store-memory=$RAY_OBJECT_STORE_BYTES \
  --temp-dir=/scratch/ray --block

# every other node (NODE_IP = that node's Tailscale IP; --num-gpus=1 only on thor-02)
ray start --address=100.76.228.16:6379 --node-ip-address=$NODE_IP \
  --node-manager-port=6380 --object-manager-port=6381 \
  --min-worker-port=20000 --max-worker-port=29999 \
  --num-cpus=$NODE_CPUS --num-gpus=$NODE_GPUS \
  --memory=$RAY_MEMORY_BYTES --object-store-memory=$RAY_OBJECT_STORE_BYTES \
  --temp-dir=/scratch/ray --block
```
* **Auth & runtime env:** `RAY_AUTH_MODE=disabled` is set in both `ray_pipeline` and Docker Compose (Ray 2.60 enables token auth by default, which expects `~/.ray` tokens across nodes). `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` prevents `uv run` from spawning temp runtime environments.
* **Ports & shm:** Worker ports are pinned to `20000–29999` (avoiding SeaweedFS gRPC ports `18080/18888/19333`). `shm_size` is sized above `--object-store-memory` (`configs/cluster.yaml`).
* **Storage & cgroup:** `-v /mnt/shared:/data`, `--net=host`, `cgroup_parent: benchmark.slice`. Ray checkpoints and Tune results go to `/data/ray_results`.

### 1.2 Driver (`ray_pipeline/main.py`)
Run inside `ray-head` on `thor-01` (or locally with `configs/local_smoke.yaml`):
```bash
python -m cern_colliderml_bigdata.ray_pipeline.main \
  --config /app/configs/dev_pu0.yaml --variant cpu --run-id <id> --repetition 1 --stage all
```
The `startup` stage calls `ray.init(address="auto")` and waits until `ray.nodes()` reports **7 alive nodes** (120 s timeout).

---

## 2. Stage 1 — Ray Data ETL (`ray_pipeline/etl.py`)

Follows protocol §3.2 step by step:

1. **Read:** `ray.data.read_parquet(paths).select_columns(TRACK_INPUT_COLS / PARTICLE_INPUT_COLS)`. Missing inputs raise `FileNotFoundError` immediately (no download).
2. **Explode:** Pure PyArrow functions `explode_tracks_batch` and `explode_particles_batch` via `map_batches(..., batch_format="pyarrow")`, checking per-row list length alignment (`ValueError` on mismatch) and flattening via `pc.list_flatten` + `pc.list_parent_indices`. `n_hits = pc.list_value_length(hit_ids)`, then drop `hit_ids`.
3. **Join:** Native Ray Data hash-shuffle `tracks_ds.join(particles_ds, join_type="inner", num_partitions=num_parts, on=("event_id", "majority_particle_id"), right_on=("event_id", "particle_id"))`, followed immediately by `drop_columns(["majority_particle_id"])`.
4. **Guards, features, filter, label, split:** `engineer_features_batch` computes `p`, `pt`, `eta` in `float64`, stores all 9 `FEATURE_COLS` as `float32`, filters finite rows and top-8 signed `pdg_id`, maps `label` (`int32`), and assigns `split` via `event_id % 100`.
5. **Repartition & Write:** `.repartition(num_parts)` (`>= 3 × cluster CPUs`) and `write_parquet(..., partition_cols=["split"])` to `/data/processed/ray/<run_id>/split={train,val,test}/`. This write **ends the `etl` stage**.

`--collect-stats` (debug only) adds intermediate `materialize()` + `count()` calls.

---

## 3. Stage 2 — Ray Train (`ray_pipeline/train.py`)

* **Ray Train V2 API:** `XGBoostTrainer(train_loop_per_worker, train_loop_config=..., scaling_config=..., run_config=..., datasets={"train": train_ds, "val": val_ds})`.
* **Pre-materialization:** `train_ds` and `val_ds` are `.materialize()`-d into the object store before `XGBoostTrainer.fit()` reserves worker CPUs, preventing `ReadFilesParquetV2` from starving when worker CPUs equal cluster CPUs.
* **Early-stopped checkpointing:** Inside `train_loop_per_worker`, `xgboost.train(..., evals=[(dval, "val")], early_stopping_rounds=...)` extracts `best_iteration` and `best_score`, slices `bst[: best_iter + 1]`, and on world rank `0` saves `model.ubj` + `meta.json` via `ray.train.report(..., checkpoint=Checkpoint.from_directory(...))`.
* **Scaling (protocol §2.3):**
  * CPU: `ScalingConfig(num_workers=7, resources_per_worker={"CPU": 3}, placement_strategy="STRICT_SPREAD")`.
  * GPU: `ScalingConfig(num_workers=2, use_gpu=True, resources_per_worker={"CPU": 3, "GPU": 1}, placement_strategy="STRICT_SPREAD")`.

---

## 4. Stage 3 — Ray Tune (`ray_pipeline/tune.py`)

* **Head-to-head mode:** `ray.tune.Tuner` over `tune.grid_search(grid_configs(cfg.xgb.grid))` (8 configs) with FIFO scheduling and `TuneConfig(metric="val_mlogloss", mode="min", max_concurrent_trials=1)`.
* **Zero-CPU head-pinned coordinator:** `tune.with_resources(trial_fn, {"CPU": 0, "node:__internal_head__": 0.001})` satisfies Ray's non-empty bundle check while consuming **0 CPUs** and keeping 3-CPU worker nodes free for `STRICT_SPREAD`.
* Each trial invokes `fit_xgb` on resolved split paths, records `params`, `best_iteration`, `val_mlogloss`, `wall_sec`, and `checkpoint_path`, and the best checkpoint is selected by minimum `val_mlogloss` without refitting.

---

## 5. Stage 4 — Evaluation & Batch Inference (`ray_pipeline/evaluate.py`)

1. Materialize the target split (`ds.materialize()`) and run `ds.map_batches(BoosterPredictor, concurrency=cfg.ray.inference_actors, num_cpus=cfg.xgb.cpus_per_worker, batch_format="numpy")`.
2. `BoosterPredictor` loads `model.ubj` once per actor and emits the 8×8 confusion matrix, `logloss_sum`, and row count `n` per batch.
3. Reduce partials and compute all metrics via `common/metrics.py::metrics_from_confusion`.
4. Write validated `report.json` + `ray_data_stats.txt` to `/data/results/ray/<run_id>/`.

---

## 6. Verification & Acceptance Criteria

* Unit tests (`tests/ray_pipeline/test_ray_pipeline.py`): list alignment validation, synthetic ETL schema & exact expected values, zero leakage across splits, `uint64 > 2**63` join, 2-worker train smoke, 2-config zero-CPU Tune grid, distributed evaluation parity with NumPy, and fast-fail on missing input.
* Integration tests (`tests/integration/test_parity_and_e2e.py`): 59,841-row parity on `ttbar_pu0` against Spark and Polars oracle, plus full end-to-end CLI smoke test.
* Cluster readiness (`tests/cluster/test_cluster_readiness.py`): verifies 7 alive Ray nodes on the cluster.
