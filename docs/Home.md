# CERN ColliderML BigData

Distributed Machine Learning benchmark comparing **Ray** and **Apache Spark** on an 8-class Particle Identification (PID) task using the **CERN ColliderML-Release-1** dataset. All pipelines run on a 4-node bare-metal Linux cluster (`thor-02` + `zagreus-01..03`) at INF/UFRGS connected over a private **Tailscale** mesh and backed by **SeaweedFS** pooled storage (`/mnt/shared`).

> **Note:** The cluster was originally planned with 7 nodes led by `thor-01`, but `thor-01` had to be dropped due to hardware problems ([faulty RAM](Thor-01-Faulty-RAM)) and `mithras-01..02` had to be dropped because they were too slow and memory-constrained. See [4-Node Failover to `thor-02`](Thor-02-4-Node-Migration).

## Pages

### Infrastructure
| Page | Description |
|---|---|
| [Tailscale](Tailscale) | Private WireGuard mesh, MagicDNS, Tailscale SSH, and UFW firewall lockdown |
| [SeaweedFS](SeaweedFS) | Distributed POSIX storage (`/mnt/shared`, ~1.42 TiB) across all 4 nodes via Docker + FUSE |
| [Cluster Orchestration](Cluster-Orchestration) | SSH + Docker Compose orchestration (`scripts/cluster.py`), design trade-offs vs. Ansible/Swarm/k3s, and command reference |
| [`thor-01` Faulty RAM](Thor-01-Faulty-RAM) | Hardware RAM failure diagnosis (`offset % 64 == 61` bit flips on `thor-01`), forensic evidence, and remediation plan |
| [4-Node Failover to `thor-02`](Thor-02-4-Node-Migration) | Step-by-step runbook migrating SeaweedFS and Ray/Spark onto `thor-02` + `zagreus-01..03` |

### Data
| Page | Description |
|---|---|
| [CERN Dataset](CERN-Dataset) | CERN ColliderML-Release-1 table schemas, physics channels, features, and 8-class target mapping |

### Frameworks
| Page | Description |
|---|---|
| [Ray](Ray) | Distributed Python runtime, Ray Data/Train/Tune components, and cluster deployment |
| [Spark](Spark) | Apache Spark JVM engine, SQL/MLlib/`SparkXGBClassifier` stack, and cluster deployment |

### Benchmark
| Page | Description |
|---|---|
| [Benchmark Protocol](Benchmark-Protocol) | Shared data contract, per-node resource caps, metrics, telemetry, and ABBA run protocol |
| [Pipeline Architectures](Pipeline-Architectures) | Ray and Spark pipeline architectures, module maps, stages, and test criteria |
| [Smoke Tests](Smoke-Tests) | Local smoke test timing/metric baselines and known warning statuses |

## Running the Benchmark

See the [Execution Guide](https://github.com/jualmac/CERN-ColliderML-BigData#execution-guide) in the repository README for local smoke tests and 4-node cluster commands.
