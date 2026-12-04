# Execution Guide: Running the Ray vs. Apache Spark Benchmark

Step-by-step guide to running the CERN ColliderML Particle Identification (PID) benchmark, from local smoke tests to full 7-node cluster runs.

For the underlying rules, per-node caps, and metric definitions, see [`benchmark_protocol.md`](benchmark_protocol.md).

---

## Part 1 — Local Verification (Single Machine)

1. **Run the unit test suite** (no dataset download required):
   ```bash
   uv run pytest -v -m "not integration and not cluster"
   ```

2. **Run a local end-to-end smoke test** against a local `ttbar_pu0` sample using [`configs/local_smoke.yaml`](../configs/local_smoke.yaml):
   ```bash
   export COLLIDERML_INPUT_DIR=/home/jualmac/.cache/colliderml/CERN__ColliderML-Release-1

   uv run python -m cern_colliderml_bigdata.ray_pipeline.main \
     --config configs/local_smoke.yaml --run-id local-ray

   uv run python -m cern_colliderml_bigdata.spark_pipeline.main \
     --config configs/local_smoke.yaml --run-id local-spark
   ```

3. **Compare the local runs** (writes Markdown and CSV):
   ```bash
   uv run python scripts/compare_runs.py \
     --results-root .bench/results --out .bench/comparison.md
   cat .bench/comparison.md
   ```

---

## Part 2 — Full 7-Node Cluster Execution (from `thor-01`)

### Prerequisites (once)

* **SeaweedFS** is running and `/mnt/shared` is mounted via FUSE on all 7 nodes (see [`docker/start-seaweedfs.sh`](../docker/start-seaweedfs.sh) and [`seaweedfs.md`](seaweedfs.md)).
* **Passwordless SSH** works from `thor-01` to all 7 hostnames defined in [`configs/cluster.yaml`](../configs/cluster.yaml).
* **Dataset is already pulled** into `/mnt/shared` (the pipelines only read Parquet and never download data):
  * For a cluster sanity check (`dev_pu0.yaml`), pull `ttbar_pu0` via [`src/cern_colliderml_bigdata/./scripts/sample_ttbar_pu0.sh`](../src/cern_colliderml_bigdata/./scripts/sample_ttbar_pu0.sh) into `/mnt/shared/colliderml_sample`.
  * For the full benchmark (`benchmark_pu200.yaml`), pull `ttbar_pu200` (`tracks` and `particles`) into `/mnt/shared/colliderml_pu200`.

### Step 1 — Sync Code & Build the Compute Image on All 7 Nodes

```bash
uv run python scripts/cluster.py sync
uv run python scripts/cluster.py build
```

> [!TIP]
> Pass `--dry-run` to any `scripts/cluster.py` or `scripts/run_benchmark.py` command first to preview the SSH and Docker commands without executing them.

### Step 2 — Start the Resource Monitor on All 7 Nodes

Keep the monitor running across all benchmark runs so CPU, RAM, GPU, Tailscale network, and disk usage are sampled at 1 Hz into `/mnt/shared/telemetry/raw/`:

```bash
uv run python scripts/cluster.py up monitor
uv run python scripts/cluster.py status
```

### Step 3 — Cluster Sanity Check on `pu0` (Recommended First)

Run one Ray pass and one Spark pass on [`configs/dev_pu0.yaml`](../configs/dev_pu0.yaml) to confirm all 7 nodes register and emit valid reports:

```bash
uv run python scripts/run_benchmark.py --framework ray   --config configs/dev_pu0.yaml --repetition 1
uv run python scripts/run_benchmark.py --framework spark --config configs/dev_pu0.yaml --repetition 1
```

### Step 4 — Run the `pu200` Benchmark (Interleaved ABBA Order)

[`scripts/run_benchmark.py`](../scripts/run_benchmark.py) acquires an exclusive lock, verifies the other framework is completely stopped on all 7 nodes, starts the target framework, drops page caches, records a 60 s idle baseline, runs the pipeline inside Docker, waits 30 s, tears down the framework, and runs the resource summarizer:

```bash
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 1
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 1
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 2
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 2
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --repetition 3
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --repetition 3
```

* To run the optional **GPU variant** on `thor-01` and `thor-02`, add `--variant gpu`.
* Live Web UIs while a framework is running:
  * **Ray Dashboard:** `http://100.76.228.16:8265`
  * **Spark Master UI:** `http://100.76.228.16:8090`

### Step 5 — Generate the Final Ray vs. Spark Comparison Table

```bash
uv run python scripts/compare_runs.py \
  --results-root /mnt/shared/results \
  --out /mnt/shared/results/comparison.md
```

This writes both `comparison.md` and `comparison.csv` with median and IQR across repetitions for stage wall times, cluster CPU core-seconds, peak RAM, GPU utilization, and test metrics (`macro_f1`, `mlogloss`, `accuracy`). Per-run artifacts are stored under `/mnt/shared/results/<framework>/<run_id>/` (`report.json`, `resources.json`, `protocol.json`).

### Stopping the Monitor When Finished

```bash
uv run python scripts/cluster.py down monitor
```
