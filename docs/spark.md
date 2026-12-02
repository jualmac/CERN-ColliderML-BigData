# Apache Spark ML Pipeline Design — Particle Identification (CERN ColliderML)

> **Execution Target:** Antigravity Agent  
> **Project:** Distributed ML Benchmark (Ray vs. Apache Spark) on 7-Node Bare-Metal Cluster  
> **Task:** Multi-class Particle Identification (PID) using Distributed XGBoost on `CERN/ColliderML-Release-1`

---

## 1. Objective & Design Philosophy

Build a production-grade, end-to-end **Apache Spark** pipeline that maximizes native Spark framework capabilities—**Spark SQL / Catalyst**, **MLlib `Pipeline`**, **`VectorAssembler`**, **`SparkXGBClassifier`** (`xgboost.spark`), **`CrossValidator` / `ParamGridBuilder`**, and **`MulticlassClassificationEvaluator`**—to train, tune, and evaluate a distributed XGBoost classifier.

This pipeline serves as the Apache Spark counterpart to the Ray ML pipeline. To guarantee a fair, apples-to-apples benchmark, **the data contract, feature definitions, class mapping, and event-level split logic are strictly locked**.

---

## 2. Cluster & Infrastructure Context

* **Topology:** 7 bare-metal Debian nodes connected over a private **Tailscale** mesh (`tailscale0`).
  * **Coordinator (Spark Master + Driver):** `thor-01` (`100.76.228.16`)
  * **Workers:** `thor-02` (`100.106.57.105`), `zagreus-01` (`100.111.234.100`), `zagreus-02` (`100.124.193.87`), `zagreus-03` (`100.92.15.99`), `mithras-01` (`100.83.26.41`), `mithras-02` (`100.74.208.127`)
* **Container Runtime:** Docker with `--net=host` and a unified base image across all 7 nodes (matching Python, PySpark, Java, and `xgboost` versions).
* **Shared Storage (SeaweedFS):** Mounted via FUSE at `/mnt/shared` on all hosts and bind-mounted into Spark containers at `/data` (`-v /mnt/shared:/data`).
  * All Spark workers read raw Parquet shards and write artifacts/metrics directly via local POSIX paths (`/data/...`).

---

## 3. Locked Data Contract

### 3.1 Input Tables (Apache Parquet)
Located under a configurable `--input-dir` (e.g., `/data/colliderml_sample/...` for `pu0` smoke tests, `/data/colliderml_pu200/...` for full benchmark runs):
* **`tracks`:** Nested list columns per `event_id`: `d0`, `z0`, `phi`, `theta`, `qop`, `majority_particle_id`, `hit_ids` (`array<array<int>>`).
* **`particles`:** Nested list columns per `event_id`: `particle_id`, `pdg_id`.

### 3.2 Features ($X$ — 9 Columns)
All features must be cast to `float` (`FloatType`) before vector assembly:

| # | Column | Origin | Formula / Definition |
|---|---|---|---|
| 1 | `d0` | Raw (`tracks`) | Transverse impact parameter |
| 2 | `z0` | Raw (`tracks`) | Longitudinal impact parameter |
| 3 | `phi` | Raw (`tracks`) | Azimuthal angle |
| 4 | `theta` | Raw (`tracks`) | Polar angle |
| 5 | `qop` | Raw (`tracks`) | Charge over momentum ($q / p$) |
| 6 | `n_hits` | Derived (`tracks`) | `size(hit_ids)` (cast to `float`) |
| 7 | `pt` | Derived | $|\frac{1}{\text{qop}}| \cdot \sin(\theta)$ |
| 8 | `eta` | Derived | $-\ln(\tan(\theta / 2))$ |
| 9 | `p` | Derived | $|\frac{1}{\text{qop}}|$ |

### 3.3 Target ($y$ — 8 Signed Classes)
Keep **signed** `pdg_id` filtered strictly to the top 8 particle species (~98.41% of tracks in `ttbar_pu0`) and map deterministically to contiguous 0-indexed integers `label` (`IntegerType`):

| `pdg_id` | Particle | `label` |
|---:|---|---:|
| `211` | $\pi^+$ | `0` |
| `-211` | $\pi^-$ | `1` |
| `321` | $K^+$ | `2` |
| `-321` | $K^-$ | `3` |
| `2212` | $p$ | `4` |
| `-2212` | $\bar{p}$ | `5` |
| `-11` | $e^+$ | `6` |
| `11` | $e^-$ | `7` |

### 3.4 Data Quality & Leakage Guards
* **Numerical Safety (`pu200` insurance):** Filter out rows where `qop == 0`, `theta <= 0`, `theta >= pi`, or any feature is `NULL`/`NaN`/`Inf`.
* **No Data Leakage:**
  * Drop `majority_particle_id` and `particle_id` immediately after the `tracks` $\leftrightarrow$ `particles` inner join.
  * Never include any other columns from `particles` (e.g., `mass`, `energy`, `charge`, `px/py/pz`).
  * Retain `event_id` **only** for event-grouped train/val/test splitting and CV fold assignment; exclude `event_id` from `VectorAssembler`.
  * Do **not** run Python UDFs (such as `particle.Particle.from_pdgid`) inside the distributed Spark ETL.

---

## 4. End-to-End Spark Pipeline Architecture

```text
[Raw Parquet on SeaweedFS (/data)]
       │
       ▼
Stage 1: Spark SQL ELT (Catalyst / Tungsten)
  • Read tracks & particles Parquet
  • arrays_zip() + explode() to flatten 1 row = 1 track / 1 particle
  • Inner join on (event_id, majority_particle_id == particle_id)
  • Compute n_hits, pt, eta, p; apply numerical guards
  • Filter top-8 signed pdg_id -> deterministic label (0..7)
  • Event-grouped split (70% train / 15% val / 15% test) via xxhash64(event_id)
  • Persist/cache materialized splits (MEMORY_AND_DISK)
       │
       ▼
Stage 2: Spark MLlib Pipeline & Distributed XGBoost
  • VectorAssembler(inputCols=9 features, outputCol="features")
  • SparkXGBClassifier(features_col="features", label_col="label", ...)
  • Optional: CrossValidator + ParamGridBuilder (event-grouped folds)
       │
       ▼
Stage 3: Distributed Evaluation & Artifact Persistence
  • Batch inference on held-out test DataFrame via PipelineModel.transform()
  • MulticlassClassificationEvaluator (Macro F1, Weighted F1, Accuracy)
  • Per-class confusion matrix & F1 breakdown via Spark SQL
  • Save PipelineModel + JSON benchmark telemetry to /data/artifacts/spark/
```

---

## 5. Stage-by-Stage Implementation Specification

### Stage 1: Spark SQL ELT (`etl.py`)
1. **Explode `tracks`:** Use native Spark SQL `F.arrays_zip("majority_particle_id", "d0", "z0", "phi", "theta", "qop", "hit_ids")` followed by `F.explode(...)` so parallel list elements stay aligned without Python UDFs.
2. **Explode `particles`:** Use `F.arrays_zip("particle_id", "pdg_id")` followed by `F.explode(...)`.
3. **Distributed Join:** Inner join on `["event_id"]` and `tracks.majority_particle_id == particles.particle_id`.
   * Drop `majority_particle_id` and `particle_id` immediately after the join.
4. **Feature Engineering & Cleaning:**
   * `n_hits = F.size("hit_ids").cast("float")`, then drop `hit_ids`.
   * Filter: `(F.col("qop") != 0) & (F.col("theta") > 0) & (F.col("theta") < math.pi)`.
   * `p = F.abs(1.0 / F.col("qop")).cast("float")`
   * `pt = (F.col("p") * F.sin(F.col("theta"))).cast("float")`
   * `eta = (-F.log(F.tan(F.col("theta") / 2.0))).cast("float")`
   * Drop any rows with `NULL`, `NaN`, or non-finite values across the 9 features.
5. **Deterministic Target Mapping:**
   * Filter `pdg_id.isin([211, -211, 321, -321, 2212, -2212, -11, 11])`.
   * Map via `F.create_map(...)` or chained `F.when(...)` to `label` (`0..7`).
6. **Event-Grouped Split (Zero Leakage):**
   * Compute `bucket = F.pmod(F.abs(F.xxhash64(F.col("event_id"))), F.lit(100))`.
   * `train`: `bucket < 70` (70%)
   * `val`: `(bucket >= 70) & (bucket < 85)` (15%)
   * `test`: `bucket >= 85` (15%)
   * Drop `event_id` and `pdg_id` from the feature-ready views (or keep `event_id` only if assigning CV folds).

### Stage 2: MLlib Pipeline & `SparkXGBClassifier` (`train.py`)
1. **Feature Assembly:**
   ```python
   FEATURE_COLS = ["d0", "z0", "phi", "theta", "qop", "n_hits", "pt", "eta", "p"]
   assembler = VectorAssembler(
       inputCols=FEATURE_COLS,
       outputCol="features",
       handleInvalid="error",
   )
   ```
2. **Distributed XGBoost Estimator:**
   Use `xgboost.spark.SparkXGBClassifier` (native PySpark MLlib `Estimator`):
   * `features_col="features"`
   * `label_col="label"`
   * `num_class=8`
   * `objective="multi:softprob"`
   * `eval_metric="mlogloss"`
   * `tree_method="hist"`
   * `num_workers=<num_executors>` (configurable via CLI; default aligned to active Spark executors)
   * `use_gpu=False` (default CPU benchmark across all 7 nodes; configurable `--use-gpu` flag if targeting GPU nodes)
   * `validation_indicator_col="is_val"` (for early stopping when running single-model training with `train` + `val` unioned)
3. **Spark MLlib `Pipeline`:**
   ```python
   pipeline = Pipeline(stages=[assembler, xgb_classifier])
   ```
4. **Hyperparameter Tuning Mode (`--tune` flag):**
   * Use `pyspark.ml.tuning.ParamGridBuilder` and `CrossValidator` (with `numFolds=3`, `parallelism=2` configurable) and `MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")`.
   * Default grid (kept compact for benchmark parity with Ray Tune):
     * `max_depth`: `[6, 8]`
     * `learning_rate`: `[0.05, 0.1]`
     * `n_estimators`: `[100, 200]`
   * Support `--mode train` (single locked baseline config) and `--mode tune` (CrossValidator) via CLI.

### Stage 3: Evaluation, Persistence & Batch Inference (`evaluate.py`)
1. **Model Persistence:** Save the fitted `PipelineModel` to `/data/artifacts/spark/<run_id>/model` using `model.write().overwrite().save(...)`.
2. **Distributed Batch Inference:** Reload the saved `PipelineModel` via `PipelineModel.load(...)` and run `.transform(test_df)` to benchmark end-to-end inference throughput (tracks/sec).
3. **Metrics Computation:**
   * `MulticlassClassificationEvaluator`: `f1` (weighted), `accuracy`, `weightedPrecision`, `weightedRecall`.
   * **Macro F1-Score (Primary ML Metric):** Compute exact per-class TP/FP/FN via Spark SQL `groupBy("label", "prediction").count()`, derive per-class Precision, Recall, and F1, and average across all 8 classes.

---

## 6. Spark Session & Cluster Configuration

Configure `SparkSession` via `spark_config.py` (overridable via CLI/env):
* `spark.master`: `spark://100.76.228.16:7077` (or `local[*]` for smoke tests)
* `spark.driver.host`: `100.76.228.16`
* `spark.sql.adaptive.enabled`: `true` (AQE for skewed `pu200` joins)
* `spark.sql.execution.arrow.pyspark.enabled`: `true`
* `spark.sql.shuffle.partitions`: configurable (e.g., `64` for `pu0`, `256`–`512` for `pu200`)
* `spark.serializer`: `org.apache.spark.serializer.KryoSerializer`
* `spark.task.cpus`: `1` (or matched to `nthread` for `SparkXGBClassifier`)

---

## 7. Benchmark Telemetry Schema

Every run must write a structured JSON report to `/data/artifacts/spark/<run_id>/metrics.json`:

```json
{
  "framework": "apache_spark",
  "run_id": "<timestamp_or_uuid>",
  "dataset": "ttbar_pu0 | ttbar_pu200",
  "mode": "train | tune",
  "cluster": {
    "master": "spark://100.76.228.16:7077",
    "num_executors": 7,
    "executor_cores": 4,
    "executor_memory": "8g"
  },
  "data_stats": {
    "total_events": 0,
    "exploded_tracks": 0,
    "matched_tracks": 0,
    "filtered_tracks": 0,
    "train_rows": 0,
    "val_rows": 0,
    "test_rows": 0
  },
  "timings_sec": {
    "etl_sec": 0.0,
    "train_or_tune_sec": 0.0,
    "inference_sec": 0.0,
    "total_e2e_sec": 0.0
  },
  "throughput": {
    "train_rows_per_sec": 0.0,
    "inference_rows_per_sec": 0.0
  },
  "metrics": {
    "macro_f1": 0.0,
    "weighted_f1": 0.0,
    "accuracy": 0.0,
    "per_class_f1": {}
  }
}
```

---

## 8. Proposed Repository Structure

```text
spark_pipeline/
├── config.py          # Locked constants (features, pdg_id map, default Spark/XGB configs)
├── etl.py             # Stage 1: Spark SQL explode, join, feature engineering, event split
├── train.py           # Stage 2: MLlib Pipeline, SparkXGBClassifier, CrossValidator
├── evaluate.py        # Stage 3: Batch inference, Macro F1, confusion matrix, JSON telemetry
├── main.py            # CLI entrypoint orchestrating Stages 1 -> 3
├── requirements.txt   # pyspark, xgboost, pyarrow, numpy, pandas
└── tests/
    └── test_etl_contract.py  # Verifies row counts, 9 features, 8 labels, zero leakage on pu0
```

---

## 9. Acceptance Criteria (for Antigravity Execution)

1. **Contract Parity Check (`pu0` smoke test):**
   * Running `main.py --input-dir /data/colliderml_sample/CERN__ColliderML-Release-1 --mode train --master local[*]` completes cleanly.
   * Output `filtered_tracks` matches the locked Polars EDA count on `ttbar_pu0` (0 nulls, 0 NaNs, exact 9 features, exact 8 classes `0..7`).
   * Zero overlap of `event_id` across `train`, `val`, and `test`.
2. **Native Spark Enforcement:**
   * Zero Python UDFs in `etl.py`.
   * Training uses `pyspark.ml.Pipeline` + `VectorAssembler` + `SparkXGBClassifier`.
   * Tuning mode (`--mode tune`) uses `CrossValidator` + `ParamGridBuilder`.
3. **Cluster Execution Readiness:**
   * `spark-submit` runs cleanly against `spark://100.76.228.16:7077` reading from `/data/...` and writing `PipelineModel` + `metrics.json` to `/data/artifacts/spark/<run_id>/`.