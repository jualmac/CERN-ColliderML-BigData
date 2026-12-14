# Pipeline Architectures

Implementation architectures and module references for the 8-class CERN ColliderML Particle Identification (PID) pipelines running on [Ray](Ray) and [Apache Spark](Spark).

Both pipelines implement the shared data contract, constants, metrics, instrumentation, run protocol, and acceptance tests defined in the binding [Benchmark Protocol](Benchmark-Protocol). On the 4-node cluster, `thor-02` acts as the coordinator (Ray head / Spark master and driver) plus a compute worker, while `zagreus-01..03` act as workers. (`thor-01` was originally the coordinator but was dropped due to [faulty RAM](Thor-01-Faulty-RAM), and `mithras-01..02` were dropped because they were too slow.)

## Ray Pipeline

### Architecture & Execution Flow

```mermaid
flowchart TD
    RAW["Raw Parquet on SeaweedFS\n/data/.../tracks & particles"] --> INIT

    subgraph DRIVER["Driver: ray_pipeline/main.py (thor-02)"]
        INIT["1. startup\nray.init(address='auto')\nWait for 4 alive nodes"]
        ETL["2. etl (etl.py)\nread_parquet → select_columns\nexplode_tracks / explode_particles (PyArrow)\nDataset.join (hash-shuffle on event_id, particle_id)\nengineer_features (float64 → float32, guards, split)\nrepartition → write Hive split={train,val,test}"]
        STATS["3. stats (etl.py)\nRead splits → 8-class bincount\nAssert all 8 classes in train"]
        BASE["4. train_baseline (train.py)\nmaterialize() train/val into object store\nXGBoostTrainer (4 workers × 6 CPUs, STRICT_SPREAD)\nEarly stop → slice bst[:best_iter+1] → rank-0 checkpoint"]
        TUNE["5. tune (tune.py)\nray.tune.Tuner (FIFO, max_concurrent_trials=1)\nZero-CPU head-pinned trial driver\n8 grid configs → pick min val_mlogloss"]
        EVAL["6. evaluate (evaluate.py)\nmaterialize() split → map_batches(BoosterPredictor)\nActorPoolStrategy → sum 8×8 CM & logloss\ncommon/metrics.py::metrics_from_confusion"]
    end

    INIT --> ETL --> PROC["Processed Parquet\n/data/processed/ray/<run_id>/split=*"]
    PROC --> STATS --> BASE --> TUNE --> EVAL
    BASE -.-> CKPT["Checkpoints & Tune logs\n/data/ray_results/"]
    TUNE -.-> CKPT
    CKPT -.-> EVAL
    EVAL --> OUT["report.json + ray_data_stats.txt\n/data/results/ray/<run_id>/"]

    MON["monitor/agent.py (all 4 nodes)\n1 Hz cgroup benchmark.slice + GPU"] -.-> SUM["monitor/summarize.py\nresources.json"]
    OUT -.-> SUM
```

#### Module Map (`src/cern_colliderml_bigdata/ray_pipeline/`)

| Module | Role | Key Symbols |
|---|---|---|
| [`main.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/ray_pipeline/main.py) | CLI orchestration, `StageTimer`, Ray init, report assembly | `_init_ray`, `run_pipeline`, `main` |
| [`etl.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/ray_pipeline/etl.py) | Distributed Ray Data ETL and split statistics | `explode_tracks_batch`, `explode_particles_batch`, `engineer_features_batch`, `run_etl`, `compute_stats` |
| [`train.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/ray_pipeline/train.py) | Ray Train V2 distributed XGBoost training and checkpoint I/O | `build_xgb_params`, `train_loop_per_worker`, `fit_xgb`, `load_booster` |
| [`tune.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/ray_pipeline/tune.py) | Sequential grid search via Ray Tune wrapping `fit_xgb` | `run_tune`, `TuneResult` |
| [`evaluate.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/ray_pipeline/evaluate.py) | Distributed actor-pool batch inference and metric aggregation | `BoosterPredictor`, `evaluate_dataset`, `evaluate_split_dir` |

### Driver

Cluster deployment details (`ray start` flags, ports, shared memory, and Compose profiles) are documented on the [Ray](Ray#cluster-deployment) page. The driver (`ray_pipeline/main.py`) runs inside `ray-head` on `thor-02` (or locally with [`configs/local_smoke.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/local_smoke.yaml), where `_init_ray` pins `_node_ip_address="127.0.0.1"`):

```bash
python -m cern_colliderml_bigdata.ray_pipeline.main \
  --config /app/configs/dev_pu0.yaml --variant cpu --run-id <id> --repetition 1 --stage all
```

The `startup` stage calls `ray.init(address="auto")` and waits until `ray.nodes()` reports **4 alive nodes** (120 s timeout).

### ETL — Ray Data (`ray_pipeline/etl.py`)

Follows [Benchmark Protocol §3.2](Benchmark-Protocol#32-transform-order-locked-both-frameworks-follow-it-exactly) step by step:

1. **Read:** `ray.data.read_parquet(paths).select_columns(TRACK_INPUT_COLS / PARTICLE_INPUT_COLS)`. Missing inputs raise `FileNotFoundError` immediately (no download).
2. **Explode:** Pure PyArrow functions `explode_tracks_batch` and `explode_particles_batch` via `map_batches(..., batch_format="pyarrow")`, checking per-row list length alignment (`ValueError` on mismatch) and flattening via `pc.list_flatten` + `pc.list_parent_indices`. Computes `n_hits = pc.list_value_length(hit_ids)`, then drops `hit_ids`.
3. **Join:** Native Ray Data hash-shuffle `tracks_ds.join(particles_ds, join_type="inner", num_partitions=num_parts, on=("event_id", "majority_particle_id"), right_on=("event_id", "particle_id"))`, followed immediately by `drop_columns(["majority_particle_id"])`.
4. **Guards, features, filter, label, split:** `engineer_features_batch` computes `p`, `pt`, and `eta` in `float64`, stores all 9 `FEATURE_COLS` as `float32`, filters finite rows and top-8 signed `pdg_id`, maps `label` (`int32`), and assigns `split` via `event_id % 100`.
5. **Repartition and write:** `.repartition(num_parts)` (`>= 3 × cluster CPUs`) and `write_parquet(..., partition_cols=["split"])` to `/data/processed/ray/<run_id>/split={train,val,test}/`. This write ends the `etl` stage.

`--collect-stats` (debug only) adds intermediate `materialize()` and `count()` calls.

### Training — Ray Train (`ray_pipeline/train.py`)

* **Ray Train V2 API:** `XGBoostTrainer(train_loop_per_worker, train_loop_config=..., scaling_config=..., run_config=..., datasets={"train": train_ds, "val": val_ds})`.
* **Pre-materialization:** `train_ds` and `val_ds` are `.materialize()`-d into the object store before `XGBoostTrainer.fit()` reserves worker CPUs, preventing `ReadFilesParquetV2` from starving when worker CPUs equal cluster CPUs.
* **Early-stopped checkpointing:** Inside `train_loop_per_worker`, `xgboost.train(..., evals=[(dval, "val")], early_stopping_rounds=...)` extracts `best_iteration` and `best_score`, slices `bst[: best_iter + 1]`, and on world rank `0` saves `model.ubj` and `meta.json` via `ray.train.report(..., checkpoint=Checkpoint.from_directory(...))`.
* **Scaling ([Benchmark Protocol §2.3](Benchmark-Protocol#23-distributed-xgboost-layout-locked)):**
  * CPU: `ScalingConfig(num_workers=4, resources_per_worker={"CPU": 6}, placement_strategy="STRICT_SPREAD")`.
  * GPU: `ScalingConfig(num_workers=1, use_gpu=True, resources_per_worker={"CPU": 6, "GPU": 1}, placement_strategy="STRICT_SPREAD")`.

### Tuning — Ray Tune (`ray_pipeline/tune.py`)

* **Head-to-head mode:** `ray.tune.Tuner` over `tune.grid_search(grid_configs(cfg.xgb.grid))` with FIFO scheduling and `TuneConfig(metric="val_mlogloss", mode="min", max_concurrent_trials=1)`.
* **Zero-CPU head-pinned coordinator:** `tune.with_resources(trial_fn, {"CPU": 0, "node:__internal_head__": 0.001})` satisfies Ray's non-empty bundle check while consuming **0 CPUs** and keeping all worker CPUs free for `STRICT_SPREAD`.
* Each trial invokes `fit_xgb` on resolved split paths, records `params`, `best_iteration`, `val_mlogloss`, `wall_sec`, and `checkpoint_path`, and selects the best checkpoint by minimum `val_mlogloss` without refitting.

### Evaluation & Batch Inference (`ray_pipeline/evaluate.py`)

1. Materialize the target split (`ds.materialize()`) and run `ds.map_batches(BoosterPredictor, compute=ray.data.ActorPoolStrategy(size=cfg.ray.inference_actors), num_cpus=cfg.xgb.cpus_per_worker, batch_format="numpy")`.
2. `BoosterPredictor` loads `model.ubj` once per actor and emits the 8×8 confusion matrix, `logloss_sum`, and row count `n` per batch.
3. Reduce partials and compute all metrics via `common/metrics.py::metrics_from_confusion`.
4. Write validated `report.json` and `ray_data_stats.txt` to `/data/results/ray/<run_id>/`.

### Verification & Acceptance Criteria

* **Unit tests** ([`tests/ray_pipeline/test_ray_pipeline.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/ray_pipeline/test_ray_pipeline.py)): list alignment validation, synthetic ETL schema and exact expected values, zero leakage across splits, `uint64 > 2**63` join, 2-worker train smoke, 2-config zero-CPU Tune grid, distributed evaluation parity with NumPy, and fast-fail on missing input.
* **Integration tests** ([`tests/integration/test_parity_and_e2e.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/integration/test_parity_and_e2e.py)): 59,841-row parity on `ttbar_pu0` against Spark and Polars oracle, plus full end-to-end CLI smoke test.
* **Cluster readiness** ([`tests/cluster/test_cluster_readiness.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/cluster/test_cluster_readiness.py)): verifies 4 alive Ray nodes on the cluster.

## Spark Pipeline

### Architecture & Execution Flow

```mermaid
flowchart TD
    RAW["Raw Parquet on SeaweedFS\n/data/.../tracks & particles"] --> START

    subgraph S1["Session 1 — ETL SparkSession (task.cpus=1, 51 cores)"]
        START["1. startup (session.py)\nbuild_session(kind='etl')\nWait for 4 registered executors"]
        ETL["2. etl (etl.py — zero Python UDFs)\nread.parquet → arrays_zip + explode\nInner join on event_id & Decimal(20,0) ID\nDouble-precision p/pt/eta → float32, guards\ncreate_map label, pmod(event_id, 100) split\nrepartition → write Hive split={train,val,test}"]
        STATS["3. stats (etl.py)\ngroupBy(split, label).count()\nAssert all 8 classes in train"]
        START --> ETL --> STATS
    end

    ETL --> PROC["Processed Parquet\n/data/processed/spark/<run_id>/split=*"]
    STATS --> SWITCH["stop_session() → build_session(kind='train')\n(recorded in extras.session_switch_sec)"]

    subgraph S2["Session 2 — Train SparkSession (task.cpus=6, cores.max=24, spreadOut=true)"]
        BASE["4. train_baseline (train.py)\nLoad train+val with is_val indicator, cache()\nPipeline: VectorAssembler + SparkXGBClassifier\n4 barrier workers (1/node) → save baseline PipelineModel"]
        TUNE["5. tune (tune.py)\nParamGridBuilder (8 configs)\npipeline.fitMultiple() sequential\nPick min val_mlogloss → save best PipelineModel"]
        EVAL["6. evaluate (evaluate.py)\nPipelineModel.load() → transform(split)\nscored.persist() → SQL 8×8 CM + logloss_sum\nunpersist() → common/metrics.py"]
        BASE --> TUNE --> EVAL
    end

    SWITCH --> BASE
    PROC --> BASE
    BASE -.-> MODELS["Saved PipelineModels\n/data/results/spark/<run_id>/models/"]
    TUNE -.-> MODELS
    MODELS -.-> EVAL
    EVAL --> OUT["report.json\n/data/results/spark/<run_id>/"]

    MON["monitor/agent.py (all 4 nodes)\n1 Hz cgroup benchmark.slice + GPU"] -.-> SUM["monitor/summarize.py\nresources.json"]
    OUT -.-> SUM
```

#### Module Map (`src/cern_colliderml_bigdata/spark_pipeline/`)

| Module | Role | Key Symbols |
|---|---|---|
| [`main.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/spark_pipeline/main.py) | CLI orchestration, `StageTimer`, two-session switch, report assembly | `run_pipeline`, `main` |
| [`session.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/spark_pipeline/session.py) | `JAVA_HOME` / `SPARK_HOME` setup, ETL and Train `SparkSession` builder | `ensure_java_home`, `build_session`, `wait_for_executors`, `stop_session` |
| [`etl.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/spark_pipeline/etl.py) | Native Spark SQL ETL (Catalyst/Tungsten, zero UDFs) and split stats | `transform_tables`, `run_etl`, `compute_stats` |
| [`train.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/spark_pipeline/train.py) | `XGB_BASE_PARAMS` translation, MLlib `Pipeline`, baseline fit and save | `to_spark_xgb_params`, `make_pipeline`, `extract_booster_info`, `fit_baseline` |
| [`tune.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/spark_pipeline/tune.py) | Sequential grid search via `ParamGridBuilder` + `pipeline.fitMultiple` | `run_tune`, `SparkTuneResult` |
| [`evaluate.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/spark_pipeline/evaluate.py) | Native Spark SQL `vector_to_array` confusion matrix + logloss aggregation | `compute_aggregates`, `evaluate_dataframe`, `evaluate_saved_model` |

### Driver

Cluster deployment details (Standalone Master/Worker commands, ports, GPU overrides, and Compose profiles) are documented on the [Spark](Spark#cluster-deployment) page. The driver (`spark_pipeline/main.py`) runs inside `spark-worker` on `thor-02` (or locally with [`configs/local_smoke.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/local_smoke.yaml)):

```bash
python -m cern_colliderml_bigdata.spark_pipeline.main \
  --config /app/configs/dev_pu0.yaml --variant cpu --run-id <id> --repetition 1 --stage all
```

Because `spark.task.cpus` is fixed per `SparkSession`, the driver stops the ETL session and launches a training session in-process (clearing `SparkContext._active_spark_context` cleanly; switch duration is recorded in `report.extras.session_switch_sec` inside `train_baseline`):

| Setting | ETL Session | Training Session (`train`/`tune`/`evaluate`) |
|---|---|---|
| `spark.executor.cores` | `6` | `6` |
| `spark.task.cpus` | `1` | `6` (1 barrier task per executor) |
| `spark.cores.max` | unset (uses up to 51 cores) | `24` (`4 × 6`, or `1 × 6` for GPU) |
| `spark.deploy.spreadOut` | default | `true` (1 executor per node = 4 executors) |
| `spark.executor.memory` | `8g` (`etl_executor_memory`) | `6g` (`train_executor_memory`) |

Common settings: `spark.sql.adaptive.enabled=true`, `spark.sql.execution.arrow.pyspark.enabled=true`, `spark.sql.shuffle.partitions` from YAML, `spark.serializer=org.apache.spark.serializer.KryoSerializer`, fixed `spark.driver.port=7078` and `spark.blockManager.port=7079`. `ensure_java_home()` automatically configures `SPARK_HOME`, `PYSPARK_PYTHON`, and `JAVA_HOME` (using a `jdk4py` wrapper in `.tools/jdk4py-shim/` for local tests when no system JDK is installed; Docker uses `openjdk-21-jdk-headless`).

### ETL — Spark SQL (`spark_pipeline/etl.py`)

Follows [Benchmark Protocol §3.2](Benchmark-Protocol#32-transform-order-locked-both-frameworks-follow-it-exactly) with **zero Python UDFs** (Catalyst and Tungsten expressions only):

1. **Read:** `spark.read.parquet(*paths).select(...)` projecting `TRACK_INPUT_COLS` / `PARTICLE_INPUT_COLS`. Missing inputs raise `FileNotFoundError` before Spark work starts. `uint64` IDs map to `DecimalType(20,0)` and are never cast to signed `long`.
2. **Explode:** `F.explode(F.arrays_zip(...))` on tracks and particles; `n_hits = F.size("t.hit_ids").cast("float")`.
3. **Join:** Inner join on `(event_id, majority_particle_id == particle_id)` with immediate drop of join keys.
4. **Guards, features, finite check:** `(qop != 0) & (theta > 0) & (theta < pi)`, compute `p`, `pt`, and `eta` in `double` precision and cast all 9 `FEATURE_COLS` to `float`, dropping any `NULL`/`NaN`/`±inf`.
5. **Label and split:** Filter signed top-8 `pdg_id`, map via `F.create_map(...)` to `int` `label`, and assign `split` via `F.pmod(F.col("event_id").cast("long"), F.lit(100))`.
6. **Repartition and write:** `.repartition(num_parts).write.mode("overwrite").partitionBy("split").parquet(...)` to `/data/processed/spark/<run_id>/split={train,val,test}/`.

### Training — MLlib Pipeline & `SparkXGBClassifier` (`spark_pipeline/train.py`)

* Loads `split=train` and `split=val` and builds `train_val = train.withColumn("is_val", F.lit(False)).unionByName(val.withColumn("is_val", F.lit(True)))`.
* `Pipeline(stages=[VectorAssembler(inputCols=FEATURE_COLS, outputCol="features", handleInvalid="error"), SparkXGBClassifier(...)])`.
* **Parameter translation (`to_spark_xgb_params`):** `SparkXGBClassifier` (XGBoost 3.x) automatically infers `multi:softprob` + `num_class` from the training labels (raising `ValueError` if `objective` is passed) and automatically binds `nthread` to `spark.task.cpus`. Therefore `to_spark_xgb_params` omits `objective`, `num_class`, and `nthread`, renames `seed -> random_state`, and sets `n_estimators=num_boost_round`, `early_stopping_rounds`, `validation_indicator_col="is_val"`, `num_workers`, and `device="cpu"|"cuda"`.
* `fit_baseline` fits the pipeline, extracts `best_iteration` and `best_score` from `model.stages[-1].get_booster()` (falling back to Spark SQL `evaluate_dataframe` on `val_df` if `best_score` is absent), and saves the `PipelineModel`.

### Tuning (`spark_pipeline/tune.py`)

* `ParamGridBuilder` builds the identical 8-point grid over `cfg.xgb.grid`.
* `pipeline.fitMultiple(train_val_df, param_maps)` fits each config sequentially, recording per-trial `wall_sec`, `best_iteration`, and `val_mlogloss`, and persists the winning `PipelineModel` (`min val_mlogloss`) to `models/best` without refitting.

### Evaluation & Batch Inference (`spark_pipeline/evaluate.py`)

1. Reload `PipelineModel.load(best_model_path)` and transform `test_df`.
2. Project `(y_true, y_pred, prob)` using native Spark SQL (`vector_to_array("probability")`, `array_position(prob, array_max(prob)) - 1`) and call `.persist()` (with `unpersist()` in `finally`) so `predict_udf` runs **only once per split** across both downstream aggregations.
3. Compute the 8×8 confusion matrix (`groupBy("y_true", "y_pred").count()`) and `logloss_sum` (`sum(-log(greatest(element_at(prob, y_true + 1), 1e-15)))`) with zero Python UDFs.
4. Pass `(cm, logloss_sum, n)` to `common/metrics.py::metrics_from_confusion` and write validated `report.json` to `/data/results/spark/<run_id>/`.

### Verification & Acceptance Criteria

* **Unit tests** ([`tests/spark_pipeline/test_spark_pipeline.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/spark_pipeline/test_spark_pipeline.py)): `to_spark_xgb_params` translation, synthetic ETL exact values and `FloatType`/`IntegerType` schema, `executedPlan` check asserting zero `BatchEvalPython`/`ArrowEvalPython`/`PythonUDF`, `uint64 > 2**63` join, 2-worker train + save/reload + 2-config `fitMultiple` tune + Spark SQL evaluation parity with NumPy, and fast-fail on missing input.
* **Integration tests** ([`tests/integration/test_parity_and_e2e.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/integration/test_parity_and_e2e.py)): 59,841-row parity on `ttbar_pu0` against Ray and Polars oracle, plus full end-to-end CLI smoke test.
* **Cluster readiness** ([`tests/cluster/test_cluster_readiness.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/cluster/test_cluster_readiness.py)): verifies 4 registered Spark executors on the cluster.

## See Also

* [Benchmark Protocol](Benchmark-Protocol)
* [Ray](Ray)
* [Spark](Spark)
* [Smoke Tests](Smoke-Tests)
