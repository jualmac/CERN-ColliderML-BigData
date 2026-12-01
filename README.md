# Ray vs. Apache Spark: Distributed Machine Learning on CERN ColliderML

A practical distributed computing project comparing **Ray** and **Apache Spark** on a Machine Learning benchmark—**Particle Identification (PID)**—using the **CERN ColliderML-Release-1** dataset.

The entire stack runs on a custom-built 7-node bare-metal Linux cluster hosted at **INF/UFRGS**, networked over a private **Tailscale** mesh and backed by **SeaweedFS** distributed storage.

---

## Project Objectives

1. **Infrastructure from Scratch:** Transform 7 university lab desktops into a secure, headless, reproducible compute cluster without router/DHCP control.
2. **Fair Storage Layer:** Pool local disk space across all nodes into a single POSIX-compliant filesystem (`/mnt/shared`) so both Ray and Spark read the exact same Parquet files with minimal overhead and zero framework bias.
3. **Framework Benchmark:** Implement, run, and compare distributed data processing and ML training pipelines in **Ray** and **Apache Spark** on the CERN ColliderML-Release-1 dataset.

---

## Architecture Overview

```text
                        [ Laptop / Client ]
                                 │
                         Tailscale (WireGuard)
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   ┌─────────────────────┐               ┌─────────────────────┐
   │  thor-01 (Coord.)   │◄── Tailscale ─►│  6 Worker Nodes     │
   │  100.76.228.16      │     Mesh      │  thor-02            │
   ├─────────────────────┤               │  zagreus-01..03     │
   │ • SeaweedFS Server  │               │  mithras-01..02     │
   │   (Master + Filer)  │               ├─────────────────────┤
   │ • SeaweedFS Mount   │               │ • SeaweedFS Volume  │
   │ • Ray Head          │               │ • SeaweedFS Mount   │
   │ • Spark Master      │               │ • Ray Worker        │
   └─────────────────────┘               │ • Spark Worker      │
              │                          └─────────────────────┘
              └──────────► /mnt/shared ◄────────────┘
                     (~3.26 TiB Pooled Storage)
```

### Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **OS** | Debian 13 (amd64) | Headless SSH on worker nodes; lightweight XFCE (sleep-masked) on `thor-01` and `thor-02`. |
| **Networking & Security** | Tailscale + UFW | Private WireGuard mesh with static `100.x.y.z` IPs, Tailscale SSH, and UFW dropping all incoming traffic on physical campus Ethernet. |
| **Distributed Storage** | SeaweedFS (Docker + FUSE) | Pools ~3.26 TiB across all 7 drives into `/mnt/shared` with <100 MB RAM overhead per node. |
| **Containerization** | Docker (`--net=host`) | Guarantees identical Python/Java/library versions across all 7 nodes; managed via Docker Compose profiles. |
| **Compute Frameworks** | Ray & Apache Spark | Mutually exclusive compute profiles mounted against `/mnt/shared:/data` for apples-to-apples benchmarking. |

---

## Cluster Inventory

All nodes are configured with BIOS AC Power Loss recovery and isolated from the campus LAN via UFW (`allow in on tailscale0`).

| Hostname | Tailscale IP | OS Profile | Role | SeaweedFS Capacity |
| :--- | :--- | :--- | :--- | :--- |
| **`thor-01`** | `100.76.228.16` | Debian 13 (XFCE) | **Coordinator** (SeaweedFS Master/Filer, Ray Head, Spark Master) | ~807 GiB (807 vols) |
| **`thor-02`** | `100.106.57.105` | Debian 13 (XFCE) | Worker | ~807 GiB (807 vols) |
| **`mithras-02`** | `100.74.208.127` | Debian 13 (Headless) | Worker | ~849 GiB (849 vols) |
| **`mithras-01`** | `100.83.26.41` | Debian 13 (Headless) | Worker | ~267 GiB (267 vols) |
| **`zagreus-01`** | `100.111.234.100` | Debian 13 (Headless) | Worker | ~204 GiB (204 vols) |
| **`zagreus-02`** | `100.124.193.87` | Debian 13 (Headless) | Worker | ~204 GiB (204 vols) |
| **`zagreus-03`** | `100.92.15.99` | Debian 13 (Headless) | Worker | ~204 GiB (204 vols) |
| **Total** | **7 Nodes** | — | **1 Coordinator + 6 Workers** | **~3.26 TiB (3,342 vols)** |

---

## Quick Access & Web UIs

With Tailscale active on your local machine (and `~/.ssh/config` configured), you can access the cluster directly:

* **SSH to Coordinator:** `ssh thor-01`
* **SeaweedFS Master UI:** `http://100.76.228.16:9333`
* **SeaweedFS Filer UI:** `http://100.76.228.16:8888`
* **Spark Master UI:** `http://100.76.228.16:8080` *(when Spark profile is active)*
* **Ray Dashboard:** `http://100.76.228.16:8265` *(when Ray profile is active)*

---

## Repository Structure

```text
.
├── README.md                  # Project overview & cluster inventory
├── docs/                      # Detailed per-technology setup & troubleshooting guides
│   ├── tailscale.md           # Tailscale mesh, MagicDNS, SSH config & UFW lockdown
│   ├── seaweedfs.md           # SeaweedFS server/volume/FUSE mount setup & gotchas
│   ├── ray.md                 # Ray cluster deployment & configuration (WIP)
│   └── spark.md               # Apache Spark cluster deployment & configuration (WIP)
├── docker/                    # Dockerfiles & docker-compose.yml profiles (storage, ray, spark)
└── src/                       # Benchmark code for CERN ColliderML PID
    ├── ray/                   # Ray Data / Ray Train pipelines
    └── spark/                 # PySpark / Spark ML pipelines
```

---

## Project Progress

- [x] Hardware & BIOS configuration (Restore on AC Power Loss, Debian 13 installation)
- [x] Tailscale mesh networking, Tailscale SSH, and UFW firewall lockdown
- [x] SeaweedFS distributed storage deployment (~3.26 TiB pooled) and FUSE mount (`/mnt/shared`)
- [ ] Docker Compose orchestration (`storage`, `ray`, and `spark` profiles)
- [ ] CERN ColliderML-Release-1 dataset ingestion into `/mnt/shared`
- [ ] Ray & Spark Particle Identification (PID) benchmark implementation and evaluation