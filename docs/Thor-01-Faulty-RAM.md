# `thor-01` Faulty RAM Incident

**Status:** Unresolved (hardware remediation pending)
**Host:** `thor-01` (`100.76.228.16`, Intel Core i5-9400, 62 GiB non-ECC DDR4, Debian 13 / kernel `6.12.118+deb13-amd64`)
**Date Diagnosed:** 2026-12-14
**Triggering Log:** `/tmp/full_run.log` (Ray `ttbar_pu200` benchmark run `ray-ttbar_pu200-cpu-r1-20261214T104947` launched via [`run.sh`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/run.sh))

## Summary

During the `ttbar_pu200` benchmark run, Ray Data crashed on `thor-01` with `OSError: Corrupt snappy compressed data.` while reading `train-00012-of-01000.parquet`. Forensic verification proved that **the Parquet files stored in SeaweedFS are intact** and that **`thor-01` has faulty non-ECC DDR4 RAM** silently corrupting bytes in memory and the Linux page cache.

Every byte-level discrepancy captured across two independent files (`train-00012-of-01000.parquet` and SeaweedFS's local LevelDB metadata cache `000257.ldb`) occurred exclusively at **0-based `offset % 64 == 61`**. Because `thor-01` has consumer non-ECC memory, these bit flips are neither corrected nor reported by hardware (no `/sys/devices/system/edac/mc/*` counters) and cannot be worked around in pipeline code while compute or storage runs on `thor-01`.

---

## Hardware Failure Signature

* **Exact cache-line alignment (`offset % 64 == 61`):** In a 64-byte DDR4 cache line (8 bursts × 8 bytes), byte offset `61` is **byte 5 of burst 7**. Consistent corruption restricted strictly to `offset % 64 == 61` across unrelated files and subsystems points to a single faulty DRAM chip or DQ data lane on one DDR4 DIMM in `thor-01`.
* **No EDAC telemetry:** `thor-01` uses an Intel Core i5-9400 with non-ECC DDR4; `/sys/devices/system/edac/mc/` is absent, so memory errors occur silently.
* **Why a quick userspace RAM test did not trigger it:** A 4 GiB Python allocation/verify pattern test (`0x5a`, 2 passes) on `thor-01` reported `0` mismatches because `thor-01` had **52 GiB pinned in Linux page cache** (holding the faulty physical pages out of the free pool). An offline full-memory test (`memtest86+`) is required to locate the exact physical address range and DIMM.

---

## Diagnostic Evidence

### 1. Benchmark Crash (`/tmp/full_run.log`)

In `/tmp/full_run.log` (lines 610–694), `ReadFilesParquetV2->MapBatches(explode_particles_batch)` failed on `ip=100.76.228.16` (`thor-01`):

```text
ray.exceptions.RayTaskError(OSError): ray::ReadFilesParquetV2->MapBatches(explode_particles_batch)() (pid=998, ip=100.76.228.16)
...
OSError: Corrupt snappy compressed data.
Failed to read fragment /data/colliderml_pu200/CERN__ColliderML-Release-1/ttbar_pu200_particles/data/ttbar_pu200_particles/train-00012-of-01000.parquet after 1/10 attempts (total backoff 0.0s).
```

### 2. Cross-Node & HTTP Verification of `train-00012-of-01000.parquet`

Reading the exact same 748 MiB (`784,314,896`-byte) file from different nodes and endpoints proved the upstream file in SeaweedFS is healthy:

| Source | SHA-256 | PyArrow Decompression |
|---|---|---|
| SeaweedFS Filer HTTP (`http://100.76.228.16:8888/.../train-00012-of-01000.parquet`) | `227140956eaabac76dfe8c1a612290c7a6c5be9077c1f499e0cacb8826948433` | Valid |
| `thor-02` via `/mnt/shared` FUSE | `227140956eaabac76dfe8c1a612290c7a6c5be9077c1f499e0cacb8826948433` | **OK** (0 errors) |
| `thor-01` via `/mnt/shared` FUSE | `1cbeefd3d404aca1d0c026ce4181787bc6ed85fad1456d98178d6994e1ba11ea` | **FAIL** (`Corrupt snappy compressed data`) |

* **Byte-by-byte diff (`thor-01` FUSE vs. Filer HTTP):** Across all `784,314,896` bytes, exactly **16 bytes differed**, all contained within a single 4 KiB page (`73847229`–`73850621`, page `0x466D000`–`0x466DFFF`), and **16/16 were at `offset % 64 == 61`** with a regular repeating stride (`+64`, `+192`, `+64`, `+704` bytes):
  ```text
  (offset, off%64, fuse, http):
  (73847229, 61, 0x4a, 0x01), (73847293, 61, 0x85, 0x05), (73847485, 61, 0x68, 0x0e), (73847549, 61, 0xfd, 0x08),
  (73848253, 61, 0xd7, 0x0e), (73848317, 61, 0x03, 0x05), (73848509, 61, 0x87, 0x10), (73848573, 61, 0x8d, 0x01),
  (73849277, 61, 0xcf, 0x0e), (73849341, 61, 0x6f, 0x2a), (73849533, 61, 0x66, 0x74), (73849597, 61, 0x7b, 0x21),
  (73850301, 61, 0xf3, 0x0e), (73850365, 61, 0xde, 0x54), (73850557, 61, 0xea, 0xac), (73850621, 61, 0x4d, 0x08)
  ```
* **Other suspect shards verified healthy on `thor-02`:** `train-00111`, `00114`, `00317`, `00532`, `00598`, `00619`, `00791`, and `00893` all passed full PyArrow column decompression on `thor-02`.
* **Why `thor-01` returned the same bad hash twice:** `drop_caches` failed silently due to missing passwordless `sudo` (`/tmp/full_run.log` lines 379–383), leaving the corrupted page pinned in `thor-01`'s 52 GiB page cache.

### 3. Independent Confirmation in `seaweedfs-mount` LevelDB Cache

On `thor-01`, `ls` on `train-00317-of-01000.parquet` failed with `Input/output error`. Inspecting `/tmp/weed.ERROR` inside `seaweedfs-mount` showed two back-to-back reads of the **same immutable data block** (`pos=6366886` in `/tmp/b7023d75/meta/000257.ldb`, `Size: 15203152`, `Modify: 2026-12-14 16:54:52`) returning **two different bad checksums**:

```text
E1214 16:55:32.546862 ... leveldb/table: corruption on data-block (pos=6366886): checksum mismatch, want=0xe7834aec got=0x4fa17741 [file=000257.ldb]
E1214 16:55:32.547626 ... leveldb/table: corruption on data-block (pos=6366886): checksum mismatch, want=0xe7834aec got=0xecac5085 [file=000257.ldb]
```

* **Three consecutive `sha256sum` runs** on that unmodified file produced **three different hashes**:
  1. `a723f5688507518b94e1b1926111289880f7943830dfae568d16287e635d2bce`
  2. `3a3ed035299f984603b0537747c0aeb53eb45bbb4f8fc0104b8debc2761ef92a`
  3. `4bae59b6bd019635873c1dff3d60bd929e416742b76fd30d2f4d308f601e0847`
* **Byte-by-byte `cmp -l` between two consecutive copies** (`/dev/shm/a` vs. `/dev/shm/b`) found **24 differing bytes**, spanning two 4 KiB pages (0-based offsets `6373885`–`6381501`), and **24/24 were again at `offset % 64 == 61`**.

### 4. SeaweedFS Volume Server CRC Errors & Repair-Script Hazard

`seaweedfs-mount`'s `/tmp/weed.ERROR` also recorded HTTP 500 CRC errors served by `thor-01`'s own SeaweedFS volume server (`100.76.228.16:8080`):

* `train-00111-of-01000.parquet` (chunk `106,d838ad4d1267`): `invalid CRC for needle d838 (got 19b7a5fe, want 6807da4b), data on disk corrupted: needle data corrupted`
* `train-00114-of-01000.parquet` (chunk `107,db46f30a598d`): `ReadNeedleData checksum 1162768203 expected 3403484155`

> **Warning — Do not run `scripts/verify_and_repair_dataset.py` on `thor-01`:** Running verification on `thor-01` reads healthy shards through `thor-01`'s faulty RAM (producing false-positive "corrupt" detections) and stages replacement downloads in `/tmp` (which is mounted on `tmpfs` in RAM) before writing them back to SeaweedFS — risking corrupting previously clean shards. Always run verification/repair from a healthy node such as `thor-02`.

### 5. Corroborating Host Instability

* **Spontaneous Go runtime panics:** Local commands running on `thor-01` intermittently crashed inside Go's garbage collector and runtime (`runtime/mgc.go:1751`, `runtime/mfinal.go:172`, `base/go/log_file.go:247`).
* **Unexpected recent reboot:** `uptime` on 2026-12-14 showed `thor-01` had rebooted ~21 hours earlier, whereas `thor-02` (16d 23h) and `zagreus-01..03` (26d 20h) remained continuously up.

---

## Remediation Plan

### Option A: Fix `thor-01` Hardware (Recommended)

1. **Identify the faulty DIMM with `memtest86+`:**
   * Boot `thor-01` into `memtest86+` (from GRUB if installed, or a bootable USB) and let it run until it reports failing address ranges.
   * If multiple DDR4 DIMMs are installed, test them individually (one stick at a time) to isolate the bad module.
2. **Replace or remove the faulty DIMM.**
3. **Temporary software workaround (only if physical replacement is delayed):**
   * Record the failing physical address/mask ranges from `memtest86+` and exclude them from Linux via GRUB (`GRUB_BADRAM="0x<addr>,0x<mask>"` in `/etc/default/grub`, or `memmap=<size>$<start>` in `GRUB_CMDLINE_LINUX_DEFAULT`).
   * Apply with `sudo update-grub && sudo reboot` and confirm the excluded range in `dmesg | grep -iE 'badram|reserve|e820'`.
4. **Post-repair cleanup & integrity check:**
   * Restart `seaweedfs-mount` on `thor-01` to discard its corrupted LevelDB cache under `/tmp/b7023d75/meta/`:
     ```bash
     docker restart seaweedfs-mount
     ```
   * Run dataset verification **from `thor-02`** (not `thor-01` until RAM is confirmed clean) to verify that no shards stored in `thor-01`'s SeaweedFS volumes suffered on-disk corruption:
     ```bash
     uv run python scripts/verify_and_repair_dataset.py --workers 8
     ```

### Option B: Temporary 4-Node Failover (Bypass `thor-01`)

If benchmarks must run before `thor-01` is repaired:

1. Remove `thor-01` from [`configs/cluster.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/cluster.yaml) and promote `thor-02` (`100.106.57.105`) to `head` / `master_ip`.
2. Update `expected_nodes: 4`, `xgb.num_workers: 4`, `ray.inference_actors: 4`, and `spark.master` / `spark.driver_host` (`100.106.57.105`) in [`configs/benchmark_pu200.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/benchmark_pu200.yaml) and [`configs/dev_pu0.yaml`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/configs/dev_pu0.yaml).
3. Launch `./run.sh` from `thor-02` across the 4 healthy nodes (`thor-02`, `zagreus-01`, `zagreus-02`, `zagreus-03`).
4. **SeaweedFS caveat:** `thor-01` currently hosts `seaweedfs-server` (master, filer, and ~100+ local volume shards). If `thor-01` remains online with bad RAM, avoid writing critical results through it or drain/migrate `seaweedfs-server` to `thor-02`.

---

## Related Pipeline Fixes Applied in the Same Session

While diagnosing `/tmp/full_run.log`, a separate software bottleneck in Ray Data ETL was also identified and fixed in [`src/cern_colliderml_bigdata/ray_pipeline/etl.py`](https://github.com/jualmac/CERN-ColliderML-BigData/blob/main/src/cern_colliderml_bigdata/ray_pipeline/etl.py) (verified with `uv run pytest tests/ray_pipeline/test_ray_pipeline.py -v`, 4/4 passed):

* Added `explode_and_filter_particles_batch` to push down the top-8 `pdg_id` filter and downcast `pdg_id` to `int16` before the shuffle join (cutting `ttbar_pu200` particle shuffle volume by ~50% while preserving Spark/Polars parity).
* Bounded `read_parquet` and `map_batches` concurrency to `effective_total_cpus(cfg)` so Ray Data no longer queues ~975 concurrent particle tasks (`332 GiB` requested vs. `21 GiB` object store budget) and storms SeaweedFS.
* Removed the redundant `.repartition(num_parts)` after `JoinShuffleReduce`.

## See Also

* [Cluster Orchestration](Cluster-Orchestration)
* [SeaweedFS](SeaweedFS)
* [Benchmark Protocol](Benchmark-Protocol)
