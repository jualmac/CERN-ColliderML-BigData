# Smoke Tests

Local end-to-end smoke test baselines for the Ray and Spark pipelines ([Pipeline Architectures](Pipeline-Architectures)) using [`configs/local_smoke.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/local_smoke.yaml) on `thor-01` (2 CPUs, 1,000 `ttbar_pu0` events, **59,841** cleaned tracks: `41,688` train / `8,835` val / `9,318` test, exact row and 8-class parity).

## Stage Timings

| Stage | Ray (s) | Spark (s) |
|---|---:|---:|
| `startup` | 2.37 | 3.46 |
| `etl` | 6.17 | 6.52 |
| `stats` | 2.53 | 0.45 |
| `train_baseline` | 13.53 | 8.93 |
| `tune` | 32.93 | 9.45 |
| `evaluate` | 12.80 | 3.33 |
| **Total** | **70.33** | **32.15** |

## Tuned Model Metrics (Test Split)

| Metric | Ray | Spark |
|---|---|---|
| Best config | `max_depth=4` (`val_mlogloss=0.9268`) | `max_depth=6` (`val_mlogloss=0.9254`) |
| `accuracy` | `0.7545` | `0.7549` |
| `mlogloss` | `0.9328` | `0.9322` |
| `weighted_f1` | `0.6517` | `0.6540` |
| `macro_f1` | `0.2399` | `0.2554` |

Both baseline and tuned models stopped at `best_iteration = 19` (the 20-round cap in `local_smoke.yaml`), so majority pions (`π±`) reached `F1 ≈ 0.85–0.87` while rare species (`K±`, `p`, `p~`) remained near `0.0` F1. Full cluster configs use `num_boost_round: 300`.

## Known Warnings

| Framework | Warning | Status | Note |
|---|---|---|---|
| Ray | Deprecated `concurrency` argument in `map_batches` | Fixed | Replaced with `compute=ray.data.ActorPoolStrategy(...)` in `ray_pipeline/evaluate.py` |
| Ray | Local mode auto-bound to LAN IP (`143.54.51.76`) | Fixed | `_init_ray` in `ray_pipeline/main.py` pins `_node_ip_address="127.0.0.1"` when `cfg.local` is `True` |
| Ray | Brief CPU saturation during local `evaluate` | Fixed | `configs/local_smoke.yaml` sets `ray.inference_actors: 1` (does not occur on the 63-CPU cluster) |
| Ray | `worker_pool.cc`: 8 Python workers vs 2 CPUs | Expected / harmless | Ray Train V2 and Tune spawn `0`-CPU helper actors alongside the 2 training workers |
| Ray | Upstream Ray 2.60.1 log noise (`exclude_resources`, name truncation, missing `prometheus_client`, actor `SIGTERM`) | Expected / harmless | Internal Ray Train/Data/teardown messages; telemetry is collected by `monitor/agent.py` |
| Spark | `FutureWarning: PySpark does not yet fully support pandas >= 3.0.0` | Fixed | `pyproject.toml` constrains `"pandas>=2.2,<3.0"` |
| Spark | `predict_udf` ran twice per evaluated split | Fixed | `scored.persist()` with `unpersist()` in `finally` added in `spark_pipeline/evaluate.py` |
| Spark | Local `jdk4py` shim (`.tools/jdk4py-shim/`) | Expected / harmless | Local machine only; the cluster image uses full `openjdk-21-jdk-headless` |
| Spark | Verbose per-round XGBoost logs during `fit` | Open (optional) | `verbose_eval` defaults to `True`; pass `"verbose": False` in `to_spark_xgb_params` (`spark_pipeline/train.py`) to silence |

## See Also

* [Pipeline Architectures](Pipeline-Architectures)
* [Benchmark Protocol](Benchmark-Protocol)
