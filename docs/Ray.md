# Ray

**Ray** (`2.60.1`) is a general-purpose distributed Python runtime built around stateless tasks, stateful actors, and a distributed shared-memory object store (Plasma). In this benchmark, Ray is evaluated against [Apache Spark](Spark) on the 7-node UFRGS cluster.

## Why Ray

* **Python-native execution:** Eliminates JVM serialization overhead and runs PyArrow, NumPy, and XGBoost directly inside Python worker processes.
* **Streaming Arrow pipelines:** Ray Data executes ETL transformations on Arrow record batches across nodes without materializing full tables unless requested.
* **Unified ML stack:** Ray Train and Ray Tune schedule distributed XGBoost workers and hyperparameter trials using the same placement groups and object store.

## Components Used

| Component | General Role | Usage in This Project |
|---|---|---|
| **Ray Core** | Distributed tasks, actors, and shared-memory object store | Cluster connection (`ray.init`), node readiness checks, and shared Arrow/model buffers |
| **Ray Data** | Streaming distributed DataFrame/Dataset engine on PyArrow | Parquet ETL (`map_batches`, hash-shuffle `join`, repartitioning) and `ActorPoolStrategy` batch inference |
| **Ray Train (V2)** | Distributed training orchestrator (`XGBoostTrainer`) | Launches `STRICT_SPREAD` XGBoost workers across nodes with rank-0 checkpointing |
| **Ray Tune** | Distributed hyperparameter search (`Tuner`) | Runs sequential 8-config grid search over `fit_xgb` using `val_mlogloss` |

## Cluster Deployment

Ray runs in Docker (`--net=host`, `cgroup_parent: benchmark.slice`) using the `ray-head` and `ray-worker` profiles in [`docker/docker-compose.yml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/docker/docker-compose.yml). `thor-01` hosts the Ray head and a worker; `thor-02`, `zagreus-01..03`, and `mithras-01..02` run workers.

```bash
# thor-01 (head; also runs tasks)
ray start --head --node-ip-address=100.76.228.16 --port=6379 \
  --dashboard-host=100.76.228.16 --dashboard-port=8265 \
  --node-manager-port=6380 --object-manager-port=6381 \
  --min-worker-port=20000 --max-worker-port=29999 \
  --num-cpus=$NODE_CPUS --num-gpus=$NODE_GPUS \
  --memory=$RAY_MEMORY_BYTES --object-store-memory=$RAY_OBJECT_STORE_BYTES \
  --temp-dir=/scratch/ray --block

# Worker nodes (NODE_IP = node Tailscale IP; --num-gpus=1 on thor-02 for GPU runs)
ray start --address=100.76.228.16:6379 --node-ip-address=$NODE_IP \
  --node-manager-port=6380 --object-manager-port=6381 \
  --min-worker-port=20000 --max-worker-port=29999 \
  --num-cpus=$NODE_CPUS --num-gpus=$NODE_GPUS \
  --memory=$RAY_MEMORY_BYTES --object-store-memory=$RAY_OBJECT_STORE_BYTES \
  --temp-dir=/scratch/ray --block
```

* **Auth and runtime environment:** `RAY_AUTH_MODE=disabled` is set in Docker Compose and the pipeline driver because Ray 2.60 enables token auth by default. `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` prevents `uv run` from creating temporary runtime environments.
* **Memory and shared memory:** `--memory` and `--object-store-memory` are capped per node from [`configs/cluster.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/cluster.yaml), with Docker `shm_size` sized above `--object-store-memory`.
* **Storage:** `/mnt/shared` is mounted at `/data`; checkpoints and Tune artifacts write to `/data/ray_results`.

## Ports & UIs

| Port | Service | Notes |
|---|---|---|
| `6379` | GCS server | Head node (`100.76.228.16`) |
| `8265` | Ray Dashboard | `http://100.76.228.16:8265` |
| `6380` / `6381` | Node Manager / Object Manager | Fixed across all nodes |
| `20000–29999` | Ray worker ports | Pinned to avoid [SeaweedFS](SeaweedFS) gRPC ports (`18080`, `18888`, `19333`) |

## See Also

* [Pipeline Architectures (Ray)](Pipeline-Architectures#ray-pipeline)
* [Benchmark Protocol](Benchmark-Protocol)
* [Spark](Spark)
* [Official Ray Documentation](https://docs.ray.io/)
