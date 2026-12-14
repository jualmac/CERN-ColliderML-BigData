# 4-Node Failover to `thor-02` (`thor-02` + `zagreus-01..03`)

Runbook for decommissioning `thor-01` (due to [faulty non-ECC RAM](Thor-01-Faulty-RAM)) and removing the RAM-constrained `mithras-01..02` nodes, consolidating **both SeaweedFS storage and Ray/Spark compute** onto the 4 healthy nodes led by `thor-02`.

## Target 4-Node Topology

| Hostname | Tailscale IP | Storage Role | Compute Role | CPUs | RAM Cap | GPUs |
|---|---|---|---|---|---|---|
| `thor-02` | `100.106.57.105` | `seaweedfs-server` (Master + Filer + Volume) + `seaweedfs-mount` | Head (`ray-head`, `spark-master`, `spark-worker`, `colliderml-monitor`) | 6 | `56g` | 1 |
| `zagreus-01` | `100.111.234.100` | `seaweedfs-volume` + `seaweedfs-mount` | Worker (`ray-worker`, `spark-worker`, `colliderml-monitor`) | 15 | `26g` | 0 |
| `zagreus-02` | `100.124.193.87` | `seaweedfs-volume` + `seaweedfs-mount` | Worker (`ray-worker`, `spark-worker`, `colliderml-monitor`) | 15 | `26g` | 0 |
| `zagreus-03` | `100.92.15.99` | `seaweedfs-volume` + `seaweedfs-mount` | Worker (`ray-worker`, `spark-worker`, `colliderml-monitor`) | 15 | `26g` | 0 |
| **Total** | — | **~1.42 TiB pooled** | **4 Nodes** | **51** | **134 GiB** | **1** |

* **Deactivated nodes:** `thor-01` (`100.76.228.16`), `mithras-01` (`100.83.26.41`), `mithras-02` (`100.74.208.127`).
* **Dataset size:** `ttbar_pu200` reduced to `--max-events 10000` (~75 GiB).

---

## Repository Changes Applied

* [`configs/cluster.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/cluster.yaml) — Set `head: thor-02` and `master_ip: 100.106.57.105`; commented out `thor-01` (alongside `mithras-01..02`).
* [`configs/benchmark_pu200.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/benchmark_pu200.yaml) & [`configs/dev_pu0.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/dev_pu0.yaml) — Set `expected_nodes: 4`, `xgb.num_workers: 4`, `ray.inference_actors: 4`, `spark.master: spark://100.106.57.105:7077`, and `spark.driver_host: 100.106.57.105`.
* [`scripts/start-seaweedfs.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/start-seaweedfs.sh) & [`scripts/stop-seaweedfs.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/stop-seaweedfs.sh) — Set `MASTER_HOST="thor-02"` (`100.106.57.105`) and commented out `thor-01`, `mithras-01`, and `mithras-02`.
* [`scripts/sample_ttbar_pu200.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/sample_ttbar_pu200.sh) — Set `--max-events 10000`.
* [`docker/docker-compose.yml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/docker/docker-compose.yml) & [`src/cern_colliderml_bigdata/common/config.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/common/config.py) — Updated fallback default IPs to `100.106.57.105` and auto-derived GPU worker count from active cluster GPUs.
* [`tests/common/test_common.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/common/test_common.py) & [`tests/cluster/test_cluster_readiness.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/tests/cluster/test_cluster_readiness.py) — Aligned node/CPU count assertions with the 4-node configuration.

---

## Step-by-Step Migration Commands

### 1. One-Time Full Teardown & Data Wipe Across All 7 Nodes

> **Note:** Back up anything inside `/mnt/shared/results` beforehand if you want to preserve previous benchmark reports.

```bash
# Stop all compute, monitor, and SeaweedFS containers + unmount /mnt/shared on all 7 nodes
for h in thor-01 mithras-01 mithras-02 zagreus-01 zagreus-02 zagreus-03 thor-02; do
  ssh "$h" "docker rm -f colliderml-monitor ray-head ray-worker spark-master spark-worker seaweedfs-mount seaweedfs-volume seaweedfs-server 2>/dev/null || true; sudo umount -l /mnt/shared 2>/dev/null || true"
done

# Wipe stored SeaweedFS volume/filer data on all 7 nodes
for h in thor-01 mithras-01 mithras-02 zagreus-01 zagreus-02 zagreus-03 thor-02; do
  ssh "$h" "sudo rm -rf /var/seaweedfs/data/*"
done
```

At this point `thor-01`, `mithras-01`, and `mithras-02` have zero active containers and no SeaweedFS data — they will not be used further.

### 2. Sync Repository to the 4 Active Nodes & Start SeaweedFS

```bash
# Syncs this repo (including .env) to ~/colliderml-bench on thor-02 and zagreus-01..03
uv run python scripts/cluster.py sync

# Starts SeaweedFS Master/Filer on thor-02 and Volume/Mount on zagreus-01..03
./scripts/start-seaweedfs.sh
```

### 3. Prepare `thor-02` as the Orchestrator (One-Time Check)

```bash
ssh thor-02
cd ~/colliderml-bench

# Ensure thor-02 can SSH to itself passwordlessly (required by cluster.py)
[[ -f ~/.ssh/id_ed25519 ]] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
grep -qxFf ~/.ssh/id_ed25519.pub ~/.ssh/authorized_keys 2>/dev/null || cat ~/.ssh/id_ed25519.pub >> ~/.ssh/authorized_keys
chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys

# Verify passwordless SSH from thor-02 to all 4 active nodes
for h in thor-02 zagreus-01 zagreus-02 zagreus-03; do ssh -o BatchMode=yes "$h" hostname; done

# Ensure Python environment is ready on thor-02
uv sync
```

### 4. Redownload Datasets & Run the Benchmark (from `thor-02`)

Still inside `thor-02:~/colliderml-bench`:

```bash
# 1. Small pu0 sanity-check sample (200 events)
./scripts/sample_ttbar_pu0.sh

# 2. Main pu200 benchmark sample (10,000 events)
./scripts/sample_ttbar_pu200.sh

# 3. Run the benchmark across thor-02 + zagreus-01..03
./run.sh
```

## See Also

* [`thor-01` Faulty RAM](Thor-01-Faulty-RAM)
* [SeaweedFS](SeaweedFS)
* [Cluster Orchestration](Cluster-Orchestration)
