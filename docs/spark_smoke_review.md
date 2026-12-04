# Spark Smoke Test Review (`local-spark`) & Warning Remediation Guide

Summary of the local smoke run (`uv run python -m cern_colliderml_bigdata.spark_pipeline.main --config configs/local_smoke.yaml --run-id local-spark`) and how to address each warning or noteworthy observation.

---

## 1. Run Overview

The smoke test exited cleanly (`exit code 0`) in **32.15 s** on `thor-01` (`local[2]`, 1,000 `ttbar_pu0` events → **59,841** cleaned tracks: `41,688` train / `8,835` val / `9,318` test — exact row and 8-class parity with `local-ray`).

| Stage | Wall Time (s) | Notes |
|---|---:|---|
| `startup` | 3.46 | Local JVM + ETL `SparkSession` |
| `etl` | 6.52 | ~9,174 rows/s (Spark SQL explode, join, features, Hive split write) |
| `stats` | 0.45 | Per-split & 8-class counts |
| `train_baseline` | 8.93 | ~4,667 rows/s (includes `session_switch_sec = 0.19 s`) |
| `tune` | 9.45 | 2 sequential `fitMultiple` trials (`max_depth=4`: 3.97 s, `max_depth=6`: 4.07 s) |
| `evaluate` | 3.33 | 4 split passes (baseline + tuned × val + test; ~20,825 rows/s on final test) |
| **`total`** | **32.15** | Validated `report.json` written to `.bench/results/spark/local-spark/report.json` |

**Tuned Model Metrics (Test Split):**
* Best config: `max_depth=6` (`val_mlogloss = 0.9254` vs `0.9267` for `max_depth=4`)
* `accuracy = 0.7549`, `mlogloss = 0.9322`, `weighted_f1 = 0.6540`, `macro_f1 = 0.2554`
* Closely matches `local-ray` (`accuracy = 0.7545`, `mlogloss = 0.9328`, `macro_f1 = 0.2399`). As with Ray, `best_iteration = 19` hit the 20-round smoke cap in `local_smoke.yaml`, leaving rare classes (`K±`, `p`, `p~`) near `0.0` F1; full configs use `num_boost_round: 300`.

---

## 2. Warnings & Items of Notice (with Fixes)

### 1. `FutureWarning: PySpark does not yet fully support pandas >= 3.0.0` (Actionable)
* **Observed:**
  ```text
  FutureWarning: PySpark does not yet fully support pandas >= 3.0.0. Some features may not work correctly. It is recommended to use pandas < 3.0.0 for now.
  ```
* **Where:** Emitted twice—inside `pyspark/sql/pandas/functions.py` during `SparkXGBClassifier.fit()` and `pyspark/sql/pandas/typehints.py` during `predict_udf`.
* **Why:** `pyproject.toml` currently pins `pandas>=3.1.2`, while PySpark `4.3.0`'s Arrow/Pandas UDF bridge (used internally by `xgboost.spark`) expects `pandas < 3.0.0`. While the smoke run succeeded, Pandas 3.x Copy-on-Write / string-dtype changes can cause unexpected behavior on larger or edge-case datasets.
* **How to fix:** Constrain Pandas in `pyproject.toml`:
  ```toml
  "pandas>=2.2,<3.0",
  ```
  Then run `uv lock && uv sync` and rebuild the cluster image (`uv run python scripts/cluster.py sync && uv run python scripts/cluster.py build`).

### 2. `predict_udf` runs twice per evaluated split — **Fixed**
* **Status:** Fixed in `src/cern_colliderml_bigdata/spark_pipeline/evaluate.py` (`scored.persist()` with `scored.unpersist()` in `finally`).
* **Observed:**
  `INFO XGBoost-PySpark: predict_udf Do the inference on the CPUs` printed **8 times** for **4** split evaluations (2 passes per split).
* **Where:** `src/cern_colliderml_bigdata/spark_pipeline/evaluate.py` (`compute_aggregates`).
* **Why:** `pred_df = model.transform(df)` is lazy, and `compute_aggregates` runs two separate Spark actions on `scored` (`groupBy("y_true", "y_pred").count().collect()` and `select(sum(...), count(...)).first()`) without caching `scored`. Spark therefore recomputes XGBoost inference twice per split—harmless on `pu0` (~1.5 s), but on `pu200` it will double Spark's `evaluate` time and halve `inference_rows_per_sec`.
* **How to fix:** Cache `scored` (which only holds `y_true`, `y_pred`, and the 8-element `prob` array) before the two aggregations and unpersist it in a `finally:` block:
  ```python
  scored = scored.persist()
  try:
      ...  # confusion matrix + logloss_sum aggregations
  finally:
      scored.unpersist()
  ```

### 3. Verbose per-round XGBoost logs during `fit` (Optional / Cosmetic)
* **Observed:** `XGBoost-PySpark` prints every boosting round (`[0]..[19]`) because `verbose_eval` defaults to `True`. On full 300-round runs across 9 fits (1 baseline + 8 tune trials), this produces ~2,700 log lines.
* **How to fix:** Keep it enabled if you want live convergence visibility on `pu200`, or pass `"verbose": False` inside `to_spark_xgb_params` in `src/cern_colliderml_bigdata/spark_pipeline/train.py` to quiet stdout.

### 4. Local `jdk4py` shim (Local Machine Only — No Cluster Impact)
* Locally, Spark ran on `openjdk 21.0.13.1` through `.tools/jdk4py-shim/` (which strips `--add-modules=jdk.incubator.vector` from `jdk4py`'s minimal JRE). On the 7-node cluster, `docker/Dockerfile.compute` installs full `openjdk-21-jdk-headless`, so no shim is used there.
