# SeaweedFS Distributed Storage - UFRGS Cluster

Notes on how I pooled the local storage of my 7 Debian 13 machines at INF/UFRGS (~3.26 TiB total) into a single POSIX-mounted directory (`/mnt/shared`) over Tailscale for Ray and Spark.

## Why SeaweedFS?

* **Lightweight:** Uses <100 MB RAM per node (unlike HDFS, which eats 2–4 GB of JVM RAM).
* **Fair Ray vs. Spark benchmarking:** Mounts as a standard POSIX folder (`/mnt/shared`), so both Ray and Spark read the CERN ColliderML Parquet files identically via `-v /mnt/shared:/data` without extra S3 (`s3a`/`s3fs`) or HDFS bridges.
* **Pooled capacity:** Combines free disk space across all 7 nodes instead of bottlenecking on `thor-01` (NFS) or duplicating datasets 7 times (`rsync`).

---

## Container Roles Explained

SeaweedFS runs as three distinct Docker container roles using the same `chrislusf/seaweedfs` image:

| Container Name         | Where It Runs                    | What It Does                                                                                                                                                                                                                      |
| :--------------------- | :------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`seaweedfs-server`** | **Master only** (`thor-01`)      | Runs the **Master** (tracks which node holds which data volumes, port `9333`), the **Filer** (maintains the POSIX directory tree and file metadata, port `8888`), and a local **Volume** server (port `8080`) all in one process. |
| **`seaweedfs-volume`** | **Worker nodes** (other 6 nodes) | Runs only a **Volume** server (port `8080`). It contributes that machine's local disk (`/var/seaweedfs/data`) to the cluster pool and reports its free space to the Master on `thor-01`.                                          |
| **`seaweedfs-mount`**  | **All 7 nodes**                  | Runs the **FUSE client**. It connects to the Filer (`100.76.228.16:8888`) and mounts the distributed storage as a normal local folder at `/mnt/shared` so the OS, Ray, and Spark can read/write to it.                            |

---

## Cluster Inventory & Pooled Capacity

Each volume defaults to `1024MB` (1 GiB). Passing `-volume.max=0` / `-max=0` tells each node to auto-allocate volume slots based on its free disk space:

| Hostname     | Tailscale IP      | Role               | Max Volumes (~Capacity) |
| :----------- | :---------------- | :----------------- | :---------------------- |
| `thor-01`    | `100.76.228.16`   | `server` + `mount` | 807 (~807 GiB)          |
| `thor-02`    | `100.106.57.105`  | `volume` + `mount` | 807 (~807 GiB)          |
| `mithras-02` | `100.74.208.127`  | `volume` + `mount` | 849 (~849 GiB)          |
| `mithras-01` | `100.83.26.41`    | `volume` + `mount` | 267 (~267 GiB)          |
| `zagreus-01` | `100.111.234.100` | `volume` + `mount` | 204 (~204 GiB)          |
| `zagreus-02` | `100.124.193.87`  | `volume` + `mount` | 204 (~204 GiB)          |
| `zagreus-03` | `100.92.15.99`    | `volume` + `mount` | 204 (~204 GiB)          |
| **Total**    | —                 | **7 Nodes**        | **3,342 (~3.26 TiB)**   |

---

## Step-by-Step Setup

### Step 1: Prepare Directories (All 7 Nodes)

Create the local storage directory and the FUSE mount point on every machine:

```bash
sudo mkdir -p /var/seaweedfs/data /mnt/shared
```

If you're restarting the process, first stop the leftover containers, unmount the folders, then delete them:

```bash
docker rm -f seaweedfs-mount seaweedfs-volume seaweedfs-server 2>/dev/null
sudo umount -l /mnt/shared 2>/dev/null
sudo umount -l /mnt 2>/dev/null
sudo rm -rf /var/seaweedfs/data /mnt/shared
```

---

### Step 2: Start Master, Filer & Volume on `thor-01`

Binding `-ip` and `-ip.bind` to `100.76.228.16` ensures all SeaweedFS traffic stays strictly inside the `tailscale0` interface and off the UFRGS LAN:

```bash
# SEAWEEDFS SERVER;
docker run -d \
  --name seaweedfs-server \
  --restart unless-stopped \
  --net=host \
  -v /var/seaweedfs/data:/data \
  chrislusf/seaweedfs server \
    -dir=/data \
    -ip=100.76.228.16 \
    -ip.bind=100.76.228.16 \
    -filer=true \
    -volume.max=0
```

---

### Step 3: Start Volume Servers on the Other 6 Nodes

Run this on `thor-02`, `zagreus-01..03`, and `mithras-01..02`, replacing `<NODE_IP>` with that node's Tailscale IP:

```bash
# SEAWEEDFS VOLUME;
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
    -mserver=100.76.228.16:9333 \
    -max=0
```

**Verify all 7 nodes joined the pool (run on `thor-01`):**
```bash
curl -s http://100.76.228.16:9333/dir/status | jq -r '.Topology.DataCenters[].Racks[].DataNodes[] | "\(.Url)\tVolumes: \(.Volumes)/\(.Max)"'
```

---

### Step 4: Mount the Shared Filesystem via FUSE (All 7 Nodes)

Run these commands on every node to expose `/mnt/shared` to the host OS and other containers:

```bash
# Ensure /mnt/shared is empty and /mnt is a shared mount point on the host
sudo mount --bind /mnt /mnt
sudo mount --make-rshared /mnt
```

Start seaweedfs-mount directly as root, bypassing /entrypoint.sh:
```bash
# SEAWEEDFS MOUNT;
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
    -filer=100.76.228.16:8888 \
    -dir=/mnt/shared \
    -allowOthers=true
```

**Verify the mount is active on each node:**
```bash
docker ps --filter name=seaweedfs-mount
mount | grep /mnt/shared
```

---

### Step 5: Set Permissions & Test Cross-Node Propagation

Run once on `thor-01` so `jualmac`, Ray, and Spark containers can read/write without `sudo`:

```bash
sudo chmod 777 /mnt/shared
echo "cluster ok" > /mnt/shared/test.txt
```

Verify on any other node (e.g., `thor-02`):
```bash
cat /mnt/shared/test.txt
```

---

## Web UIs (Over Tailscale)

* **Master Topology UI:** `http://100.76.228.16:9333`
* **Filer File Browser:** `http://100.76.228.16:8888`

---

## Troubleshooting

1. **Container stuck in `Restarting (255)` with `Target mount point is not available: /mnt/shared`:**
   * **Cause 1:** The default `/entrypoint.sh` in `chrislusf/seaweedfs` drops privileges from root to `uid=1000`, which strips `CAP_SYS_ADMIN` and prevents FUSE from mounting even if `--user 0:0` is passed.
   * **Cause 2:** Binding `-v /mnt/shared:/mnt/shared` directly makes `/mnt/shared` itself a Docker bind-mount, which `weed mount` can reject.
   * **Fix:** Override the entrypoint with `--entrypoint weed` alongside `--user 0:0`, bind-mount the parent directory `-v /mnt:/mnt:rshared`, and mark `/mnt` as shared on the host (`sudo mount --bind /mnt /mnt && sudo mount --make-rshared /mnt`).

2. **Files written on `thor-01` not showing up on other nodes:**
   * **Cause:** If `seaweedfs-mount` is crashing or not mounted, writing to `/mnt/shared` silently writes a regular local file to the host's disk instead of SeaweedFS. Also, FUSE refuses to mount over a non-empty directory.
   * **Fix:** Always verify `mount | grep /mnt/shared` shows a `seaweedfs` FUSE mount first. If a local file was accidentally created while unmounted, delete it (`sudo rm -f /mnt/shared/<file>`) before starting `seaweedfs-mount`.

3. **`Permission denied` when writing to `/mnt/shared`:**
   * **Cause:** Even with `-allowOthers=true`, the root directory inside the Filer defaults to `root:root` (`755`). Also, `sudo echo "..." > /mnt/shared/file` fails because Bash handles `>` as `jualmac` before `sudo` runs.
   * **Fix:** Run `sudo chmod 777 /mnt/shared` once on `thor-01` (metadata syncs across all 7 nodes via the Filer), or use `sudo tee` when writing as root.

4. **Note on Reboots:**
   * `sudo mount --bind /mnt /mnt && sudo mount --make-rshared /mnt` is not persistent across reboots by default. If a node reboots and `seaweedfs-mount` fails to propagate, re-run those two lines (or add a small `systemd` oneshot unit) and restart `seaweedfs-mount`.