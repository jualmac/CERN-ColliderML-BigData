# Apache Spark ML Pipeline Design: CERN ColliderML Particle Identification (PID)

> **Project Context:** Distributed ML benchmark (Ray vs. Apache Spark) on the 7-node bare-metal cluster. `thor-01` runs the Spark master + driver **and** a Spark worker. `thor-02`, `zagreus-01..03` and `mithras-01..02` are workers.
> **ML Task:** 8-class PID with distributed XGBoost (`xgboost.spark.SparkXGBClassifier`) inside native Spark SQL + MLlib.
> **Binding contract:** [`benchmark_protocol.md`](benchmark_protocol.md) defines the data contract, constants, metrics, instrumentation, run protocol, and tests. This document covers the **Spark-specific implementation**.

---

## 1. Architecture & Execution Flow

```mermaid
flowchart TD
    RAW["Raw Parquet on SeaweedFS\n/data/.../tracks & particles"] --> START

    subgraph S1["Session 1 — ETL SparkSession (task.cpus=1, 63 cores)"]
        START["1. startup (session.py)\nbuild_session(kind='etl')\nWait for 7 registered executors"]
        ETL["2. etl (etl.py — zero Python UDFs)\nread.parquet → arrays_zip + explode\nInner join on event_id & Decimal(20,0) ID\nDouble-precision p/pt/eta → float32, guards\ncreate_map label, pmod(event_id, 100) split\nrepartition → write Hive split={train,val,test}"]
        STATS["3. stats (etl.py)\ngroupBy(split, label).count()\nAssert all 8 classes in train"]
        START --> ETL --> STATS
    end

    ETL --> PROC["Processed Parquet\n/data/processed/spark/&lt;run_id&gt;/split=*"]
    STATS --> SWITCH["stop_session() → build_session(kind='train')\n(recorded in extras.session_switch_sec)"]

    subgraph S2["Session 2 — Train SparkSession (task.cpus=3, cores.max=21, spreadOut=true)"]
        BASE["4. train_baseline (train.py)\nLoad train+val with is_val indicator, cache()\nPipeline: VectorAssembler + SparkXGBClassifier\n7 barrier workers (1/node) → save baseline PipelineModel"]
        TUNE["5. tune (tune.py)\nParamGridBuilder (8 configs)\npipeline.fitMultiple() sequential\nPick min val_mlogloss → save best PipelineModel"]
        EVAL["6. evaluate (evaluate.py)\nPipelineModel.load() → transform(split)\nscored.persist() → SQL 8×8 CM + logloss_sum\nunpersist() → common/metrics.py"]
        BASE --> TUNE --> EVAL
    end

    SWITCH --> BASE
    PROC --> BASE
    BASE -.-> MODELS["Saved PipelineModels\n/data/results/spark/&lt;run_id&gt;/models/"]
    TUNE -.-> MODELS
    MODELS -.-> EVAL
    EVAL --> OUT["report.json\n/data/results/spark/&lt;run_id&gt;/"]

    MON["monitor/agent.py (all 7 nodes)\n1 Hz cgroup benchmark.slice + GPU"] -.-> SUM["monitor/summarize.py\nresources.json"]
    OUT -.-> SUM
```

### Module Map (`src/cern_colliderml_bigdata/spark_pipeline/`)

| Module | Role | Key Symbols |
|---|---|---|
| `main.py` | CLI orchestration, `StageTimer`, two-session switch, report assembly | `run_pipeline`, `main` |
| `session.py` | `JAVA_HOME` / `SPARK_HOME` setup, ETL & Train `SparkSession` builder | `ensure_java_home`, `build_session`, `wait_for_executors`, `stop_session` |
| `etl.py` | Native Spark SQL ETL (Catalyst/Tungsten, zero UDFs) and split stats | `transform_tables`, `run_etl`, `compute_stats` |
| `train.py` | `XGB_BASE_PARAMS` translation, MLlib `Pipeline`, baseline fit & save | `to_spark_xgb_params`, `make_pipeline`, `extract_booster_info`, `fit_baseline` |
| `tune.py` | Sequential grid search via `ParamGridBuilder` + `pipeline.fitMultiple` | `run_tune`, `SparkTuneResult` |
| `evaluate.py` | Native Spark SQL `vector_to_array` confusion matrix + logloss aggregation | `compute_aggregates`, `evaluate_dataframe`, `evaluate_saved_model` |

---

## 2. Infrastructure

### 2.1 Spark Standalone Cluster (`docker/docker-compose.yml` profiles `spark-master` / `spark-worker`)
* **Master (`thor-01`):** `spark-class org.apache.spark.deploy.master.Master --host 100.76.228.16 --port 7077 --webui-port 8090` (`8080` is occupied by the SeaweedFS volume server; see protocol §6.1).
* **Workers (all 7 nodes):** `spark-class org.apache.spark.deploy.worker.Worker spark://100.76.228.16:7077 --host <NODE_IP> --cores <NODE_CPUS> --memory <SPARK_WORKER_MEMORY> --webui-port 8091 --work-dir /scratch/spark-work` with `SPARK_LOCAL_IP=<NODE_IP>` and caps matching Ray (`configs/cluster.yaml`).
* **Storage & cgroup:** `-v /mnt/shared:/data`, `--net=host`, `cgroup_parent: benchmark.slice`. Event logs go to `/data/spark-events`.
* **GPU variant (`docker/docker-compose.gpu.yml`):** NVIDIA devices exposed on `thor-01` and `thor-02` for `spark.executor.resource.gpu.amount=1` / `spark.task.resource.gpu.amount=1`.

### 2.2 Driver & Two-Session Lifecycle (`spark_pipeline/session.py`)
Run inside `spark-worker` on `thor-01` (or locally with `configs/local_smoke.yaml`):
```bash
python -m cern_colliderml_bigdata.spark_pipeline.main \
  --config /app/configs/dev_pu0.yaml --variant cpu --run-id <id> --repetition 1 --stage all
```
Because `spark.task.cpus` is fixed per `SparkSession`, the driver stops the ETL session and launches a training session in-process (clearing `SparkContext._active_spark_context` cleanly; switch duration is recorded in `report.extras.session_switch_sec` inside `train_baseline`):

| Setting | ETL session | Training session (train/tune/evaluate) |
|---|---|---|
| `spark.executor.cores` | `3` | `3` |
| `spark.task.cpus` | `1` | `3` (→ 1 barrier task per executor) |
| `spark.cores.max` | unset (uses all 21 × 3-core = 63 cores) | `21` (`7 × 3`, or `2 × 3` for GPU) |
| `spark.deploy.spreadOut` | default | `true` (1 executor per node = 7 executors) |
| `spark.executor.memory` | `1g` (`etl_executor_memory`) | `768m` (`train_executor_memory`) |

Common settings: `spark.sql.adaptive.enabled=true`, `spark.sql.execution.arrow.pyspark.enabled=true`, `spark.sql.shuffle.partitions` from YAML, `spark.serializer=org.apache.spark.serializer.KryoSerializer`, fixed `spark.driver.port=7078` and `spark.blockManager.port=7079`.
`ensure_java_home()` automatically configures `SPARK_HOME`, `PYSPARK_PYTHON`, and `JAVA_HOME` (using a `jdk4py` wrapper in `.tools/jdk4py-shim/` for local tests when no system JDK is installed; Docker uses `openjdk-21-jdk-headless`).

---

## 3. Stage 1 — Spark SQL ETL (`spark_pipeline/etl.py`)

Follows [`benchmark_protocol.md`](benchmark_protocol.md) §3.2 with **zero Python UDFs** (Catalyst / Tungsten expressions only):

1. **Read:** `spark.read.parquet(*paths).select(...)` projecting `TRACK_INPUT_COLS` / `PARTICLE_INPUT_COLS`. Missing inputs raise `FileNotFoundError` before Spark work starts. `uint64` IDs map to `DecimalType(20,0)` and are never cast to signed `long`.
2. **Explode:** `F.explode(F.arrays_zip(...))` on tracks and particles; `n_hits = F.size("t.hit_ids").cast("float")`.
3. **Join:** Inner join on `(event_id, majority_particle_id == particle_id)` with immediate drop of join keys.
4. **Guards, features, finite check:** `(qop != 0) & (theta > 0) & (theta < pi)`, compute `p`, `pt`, `eta` in `double` precision and cast all 9 `FEATURE_COLS` to `float`, dropping any `NULL`/`NaN`/`±inf`.
5. **Label & Split:** Filter signed top-8 `pdg_id`, map via `F.create_map(...)` to `int` `label`, and assign `split` via `F.pmod(F.col("event_id").cast("long"), F.lit(100))`.
6. **Repartition & Write:** `.repartition(num_parts).write.mode("overwrite").partitionBy("split").parquet(...)` to `/data/processed/spark/<run_id>/split={train,val,test}/`.

---

## 4. Stage 2 — MLlib Pipeline & `SparkXGBClassifier` (`spark_pipeline/train.py`)

* Load `split=train` and `split=val` and build `train_val = train.withColumn("is_val", F.lit(False)).unionByName(val.withColumn("is_val", F.lit(True)))`.
* `Pipeline(stages=[VectorAssembler(inputCols=FEATURE_COLS, outputCol="features", handleInvalid="error"), SparkXGBClassifier(...)])`.
* **Parameter translation (`to_spark_xgb_params`):** `SparkXGBClassifier` (XGBoost 3.x) automatically infers `multi:softprob` + `num_class` from the training labels and raises `ValueError` if `objective` is passed, and automatically binds `nthread` to `spark.task.cpus`. Therefore `to_spark_xgb_params` omits `objective`, `num_class`, and `nthread`, renames `seed -> random_state`, and sets `n_estimators=num_boost_round`, `early_stopping_rounds`, `validation_indicator_col="is_val"`, `num_workers`, and `device="cpu"|"cuda"`.
* `fit_baseline` fits the pipeline, extracts `best_iteration` and `best_score` from `model.stages[-1].get_booster()` (falling back to Spark SQL `evaluate_dataframe` on `val_df` if `best_score` is absent), and saves the `PipelineModel`.

---

## 5. Stage 3 — Tuning (`spark_pipeline/tune.py`)

* `ParamGridBuilder` builds the identical 8-point grid over `cfg.xgb.grid`.
* `pipeline.fitMultiple(train_val_df, param_maps)` fits each config sequentially, recording per-trial `wall_sec`, `best_iteration`, and `val_mlogloss`, and persists the winning `PipelineModel` (`min val_mlogloss`) to `models/best` without refitting.

---

## 6. Stage 4 — Evaluation & Batch Inference (`spark_pipeline/evaluate.py`)

1. Reload `PipelineModel.load(best_model_path)` and transform `test_df`.
2. Project `(y_true, y_pred, prob)` using native Spark SQL (`vector_to_array("probability")`, `array_position(prob, array_max(prob)) - 1`) and call `.persist()` (with `unpersist()` in `finally`) so `predict_udf` runs **only once per split** across both downstream aggregations.
3. Compute the 8×8 confusion matrix (`groupBy("y_true", "y_pred").count()`) and `logloss_sum` (`sum(-log(greatest(element_at(prob, y_true + 1), 1e-15)))`) with zero Python UDFs.
4. Pass `(cm, logloss_sum, n)` to `common/metrics.py::metrics_from_confusion` and write validated `report.json` to `/data/results/spark/<run_id>/`.

---

## 7. Verification & Acceptance Criteria

* Unit tests (`tests/spark_pipeline/test_spark_pipeline.py`): `to_spark_xgb_params` translation, synthetic ETL exact values & `FloatType`/`IntegerType` schema, `executedPlan` check asserting zero `BatchEvalPython`/`ArrowEvalPython`/`PythonUDF`, `uint64 > 2**63` join, 2-worker train + save/reload + 2-config `fitMultiple` tune + Spark SQL evaluation parity with NumPy, and fast-fail on missing input.
* Integration tests (`tests/integration/test_parity_and_e2e.py`): 59,841-row parity on `ttbar_pu0` against Ray and Polars oracle, plus full end-to-end CLI smoke test.
* Cluster readiness (`tests/cluster/test_cluster_readiness.py`): verifies 7 registered Spark executors on the cluster.
