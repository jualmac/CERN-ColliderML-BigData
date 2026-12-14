# SeaweedFS Distributed Storage

Distributed storage setup pooling local disk capacity across all 4 active Debian 13 nodes at INF/UFRGS (~1.42 TiB total) into a single POSIX mount (`/mnt/shared`) over [Tailscale](Tailscale).

## Why SeaweedFS

* **Low memory overhead:** Consumes under 100 MB RAM per node (compared to 2–4 GB JVM RAM for HDFS).
* **Fair Ray vs. Spark benchmarking:** Exposes a standard POSIX mount (`/mnt/shared`), so both Ray and Spark read identical Parquet files via `-v /mnt/shared:/data` without extra S3 (`s3a`/`s3fs`) or HDFS bridges.
* **Pooled capacity:** Aggregates free local disk space across all 4 active nodes instead of bottlenecking on a single NFS server or duplicating datasets (`rsync`).

## Quick Start

Cluster-wide startup and shutdown are automated from `thor-02` via Docker Compose profiles (`storage-server` and `storage-worker`):

* [`scripts/start-seaweedfs.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/start-seaweedfs.sh) — Syncs Docker files over SSH, prepares `/var/seaweedfs/data` and `/mnt/shared` (`rshared`), starts `seaweedfs-server` and `seaweedfs-mount` on `thor-02`, starts `seaweedfs-volume` and `seaweedfs-mount` on all 3 workers (`zagreus-01..03`), and verifies cluster topology and FUSE mounts.
* [`scripts/stop-seaweedfs.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/stop-seaweedfs.sh) — Stops and removes SeaweedFS containers and lazily unmounts `/mnt/shared` across all 4 active nodes without deleting stored data in `/var/seaweedfs/data`.

## Container Roles

SeaweedFS runs as three Docker container roles from `chrislusf/seaweedfs`:

| Container Name | Where It Runs | Role |
|---|---|---|
| `seaweedfs-server` | Master only (`thor-02`) | Runs the **Master** (volume topology, port `9333`), **Filer** (POSIX metadata tree, port `8888`), and a local **Volume** server (port `8080`). |
| `seaweedfs-volume` | Worker nodes (`zagreus-01..03`) | Runs a **Volume** server (port `8080`), contributing `/var/seaweedfs/data` to the pool and reporting free space to the Master. |
| `seaweedfs-mount` | All 4 nodes | Runs the **FUSE client**, connecting to the Filer (`100.106.57.105:8888`) to mount distributed storage at `/mnt/shared`. |

## Cluster Inventory & Pooled Capacity

Each volume defaults to `1024MB` (1 GiB). Passing `-volume.max=0` / `-max=0` auto-allocates volume slots from each node's available disk space:

| Hostname | Tailscale IP | Role | Max Volumes (~Capacity) |
|---|---|---|---|
| `thor-02` | `100.106.57.105` | `server` + `mount` | 807 (~807 GiB) |
| `zagreus-01` | `100.111.234.100` | `volume` + `mount` | 204 (~204 GiB) |
| `zagreus-02` | `100.124.193.87` | `volume` + `mount` | 204 (~204 GiB) |
| `zagreus-03` | `100.92.15.99` | `volume` + `mount` | 204 (~204 GiB) |
| **Total** | — | **4 Nodes** | **1,419 (~1.42 TiB)** |

> **Note:** `thor-01` (`100.76.228.16`) was originally the SeaweedFS master/filer node, and `mithras-01..02` were volume workers. `thor-01` was dropped due to [faulty RAM](Thor-01-Faulty-RAM) and `mithras-01..02` were dropped because they were too slow. See [4-Node Failover to `thor-02`](Thor-02-4-Node-Migration).

## Manual Setup

### Step 1: Prepare Directories (All 4 Nodes)

Create the local storage directory and FUSE mount point on every machine:

```bash
sudo mkdir -p /var/seaweedfs/data /mnt/shared
```

To reset an existing deployment cleanly before recreating directories:

```bash
docker rm -f seaweedfs-mount seaweedfs-volume seaweedfs-server 2>/dev/null
sudo umount -l /mnt/shared 2>/dev/null
sudo umount -l /mnt 2>/dev/null
sudo rm -rf /var/seaweedfs/data /mnt/shared
```

### Step 2: Start Master, Filer & Volume on `thor-02`

Binding `-ip` and `-ip.bind` to `100.106.57.105` keeps all SeaweedFS traffic inside `tailscale0`:

```bash
docker run -d \
  --name seaweedfs-server \
  --restart unless-stopped \
  --net=host \
  -v /var/seaweedfs/data:/data \
  chrislusf/seaweedfs server \
    -dir=/data \
    -ip=100.106.57.105 \
    -ip.bind=100.106.57.105 \
    -filer=true \
    -volume.max=0
```

### Step 3: Start Volume Servers on the Other 3 Nodes

Run on `zagreus-01..03`, replacing `<NODE_IP>` with that node's Tailscale IP:

```bash
docker run -d \
  --name seaweedfs-volume \
  --restart unless-stopped \
  --net=host \
  -v /var/seaweedfs/data:/data \
  chrislusf/seaweedfs volume \
    -dir=/data \
    -ip=<NODE_IP> \
    -ip.bind=<NODE_IP> \
    -port=8080 \
    -mserver=100.106.57.105:9333 \
    -max=0
```

Verify all 4 nodes joined the pool from `thor-02`:

```bash
curl -s http://100.106.57.105:9333/dir/status | jq -r '.Topology.DataCenters[].Racks[].DataNodes[] | "\(.Url)\tVolumes: \(.Volumes)/\(.Max)"'
```

### Step 4: Mount the Shared Filesystem via FUSE (All 4 Nodes)

Mark `/mnt` as shared propagation so the container FUSE mount is visible on the host:

```bash
sudo mount --bind /mnt /mnt
sudo mount --make-rshared /mnt
```

Start `seaweedfs-mount` directly as root, bypassing `/entrypoint.sh`:

```bash
docker run -d \
  --name seaweedfs-mount \
  --restart unless-stopped \
  --user 0:0 \
  --entrypoint weed \
  --net=host \
  --device /dev/fuse \
  --cap-add SYS_ADMIN \
  --security-opt apparmor:unconfined \
  -v /mnt:/mnt:rshared \
  chrislusf/seaweedfs mount \
    -filer=100.106.57.105:8888 \
    -dir=/mnt/shared \
    -allowOthers=true
```

Verify the mount on each node:

```bash
docker ps --filter name=seaweedfs-mount
mount | grep /mnt/shared
```

### Step 5: Set Permissions & Test Cross-Node Propagation

Run once on `thor-02` so host users and compute containers can read and write without `sudo`:

```bash
sudo chmod 777 /mnt/shared
echo "cluster ok" > /mnt/shared/test.txt
```

Verify from another node (e.g., `zagreus-01`):

```bash
cat /mnt/shared/test.txt
```

## Web UIs (Over Tailscale)

* **Master Topology UI:** `http://100.106.57.105:9333`
* **Filer File Browser:** `http://100.106.57.105:8888`

## Troubleshooting

1. **Container stuck in `Restarting (255)` with `Target mount point is not available: /mnt/shared`:**
   * **Cause 1:** The upstream `/entrypoint.sh` in `chrislusf/seaweedfs` drops privileges from root to `uid=1000`, stripping `CAP_SYS_ADMIN` and blocking FUSE even with `--user 0:0`.
   * **Cause 2:** Binding `-v /mnt/shared:/mnt/shared` directly makes `/mnt/shared` a Docker bind mount, which `weed mount` rejects.
   * **Fix:** Override the entrypoint with `--entrypoint weed` alongside `--user 0:0`, bind-mount `-v /mnt:/mnt:rshared`, and mark `/mnt` as shared on the host (`sudo mount --bind /mnt /mnt && sudo mount --make-rshared /mnt`).
2. **Files written on `thor-02` not appearing on other nodes:**
   * **Cause:** If `seaweedfs-mount` is not mounted, writes to `/mnt/shared` go to the local root filesystem instead of SeaweedFS, and FUSE refuses to mount over a non-empty directory.
   * **Fix:** Confirm `mount | grep /mnt/shared` shows a `seaweedfs` FUSE mount. Remove any stray local files (`sudo rm -f /mnt/shared/<file>`) while unmounted before restarting `seaweedfs-mount`.
3. **`Permission denied` when writing to `/mnt/shared`:**
   * **Cause:** Even with `-allowOthers=true`, the Filer root defaults to `root:root` (`755`). Additionally, `sudo echo "..." > /mnt/shared/file` fails because Bash opens `>` as the unprivileged user before `sudo` executes.
   * **Fix:** Run `sudo chmod 777 /mnt/shared` once on `thor-02` (Filer syncs metadata across all 4 nodes), or use `sudo tee` when writing as root.
4. **Mount propagation after reboots:**
   * `sudo mount --bind /mnt /mnt && sudo mount --make-rshared /mnt` does not persist across reboots by default. Re-run [`scripts/start-seaweedfs.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/scripts/start-seaweedfs.sh) (or those two commands followed by restarting `seaweedfs-mount`) after a node reboot.

## See Also

* [Tailscale](Tailscale)
* [Benchmark Protocol](Benchmark-Protocol)
* [Ray](Ray)
* [Spark](Spark)
