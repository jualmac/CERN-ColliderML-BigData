# Apache Spark

**Apache Spark** (`4.3.0` on OpenJDK 21) is a distributed JVM compute engine built around whole-stage code generation (Tungsten), a rule- and cost-based query optimizer (Catalyst), and an integrated standalone cluster manager. In this benchmark, Spark is evaluated against [Ray](Ray) on the 7-node UFRGS cluster.

## Why Spark

* **Zero-UDF Catalyst/Tungsten ETL:** SQL and DataFrame expressions compile to JVM bytecode with off-heap memory management, avoiding Python worker serialization during feature engineering.
* **Integrated cluster scheduling:** The built-in Standalone Master/Worker manager coordinates executor placement and memory caps without an external scheduler.
* **Native MLlib & XGBoost integration:** `xgboost.spark.SparkXGBClassifier` plugs into Spark MLlib `Pipeline` and `ParamGridBuilder` using barrier execution.

## Components Used

| Component | General Role | Usage in This Project |
|---|---|---|
| **Spark SQL / DataFrames** | Declarative relational engine via Catalyst and Tungsten | Zero-UDF Parquet ETL (`arrays_zip`, `explode`, join, features) and SQL confusion-matrix/logloss evaluation |
| **Standalone Cluster Manager** | Master/Worker daemon scheduling JVM executors | Manages 7 worker containers (`thor-01` hosts Master + Worker) |
| **MLlib Pipelines** | Composable `Pipeline`, `VectorAssembler`, and `ParamGridBuilder` | Assembles 9 `float32` features and orchestrates sequential 8-config grid search (`fitMultiple`) |
| **`SparkXGBClassifier`** | Distributed XGBoost estimator from `xgboost.spark` | Trains multi-class PID models across barrier executors on CPU or CUDA |
| **Barrier Execution Mode** | Gang-schedules all training tasks simultaneously | Guarantees all 7 (or 2 GPU) XGBoost workers start together for `AllReduce` synchronization |

## Cluster Deployment

Spark runs in Docker (`--net=host`, `cgroup_parent: benchmark.slice`) using the `spark-master` and `spark-worker` profiles in [`docker/docker-compose.yml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/docker/docker-compose.yml), with GPU support via [`docker/docker-compose.gpu.yml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/docker/docker-compose.gpu.yml).

* **Master (`thor-01`):** `spark-class org.apache.spark.deploy.master.Master --host 100.76.228.16 --port 7077 --webui-port 8090`
* **Workers (all 7 nodes):** `spark-class org.apache.spark.deploy.worker.Worker spark://100.76.228.16:7077 --host <NODE_IP> --cores <NODE_CPUS> --memory <SPARK_WORKER_MEMORY> --webui-port 8091 --work-dir /scratch/spark-work` with `SPARK_LOCAL_IP=<NODE_IP>` and caps from [`configs/cluster.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/cluster.yaml).
* **Storage:** `/mnt/shared` is mounted at `/data`; Spark event logs write to `/data/spark-events`.
* **GPU variant:** Exposes NVIDIA devices on `thor-01` and `thor-02` for `spark.executor.resource.gpu.amount=1` and `spark.task.resource.gpu.amount=1`.

## Ports & UIs

| Port | Service | Notes |
|---|---|---|
| `7077` | Spark Master RPC | Cluster submission endpoint (`spark://100.76.228.16:7077`) |
| `8090` | Spark Master Web UI | `http://100.76.228.16:8090` (`8080` is used by [SeaweedFS](SeaweedFS)) |
| `8091` | Spark Worker Web UI | Per-node worker status |
| `7078` / `7079` | Driver / BlockManager | Fixed in `SparkSession` configuration |

## Key Concept: Fixed `spark.task.cpus`

In Spark, `spark.task.cpus` cannot be changed after a `SparkSession` starts. Because ETL benefits from fine-grained 1-CPU tasks (`63` concurrent tasks across 3-core executors) while `SparkXGBClassifier` requires `spark.task.cpus=3` (one barrier task per 3-core executor), the benchmark stops the ETL session and builds a training session in-process (see [Pipeline Architectures](Pipeline-Architectures#spark-pipeline)).

## See Also

* [Pipeline Architectures (Spark)](Pipeline-Architectures#spark-pipeline)
* [Benchmark Protocol](Benchmark-Protocol)
* [Ray](Ray)
* [Official Apache Spark Documentation](https://spark.apache.org/docs/latest/)
