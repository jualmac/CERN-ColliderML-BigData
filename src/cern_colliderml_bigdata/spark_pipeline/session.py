"""SparkSession lifecycle management for separate ETL and XGBoost training sessions."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from pathlib import Path

import pyspark
from pyspark import SparkContext
from pyspark.sql import SparkSession

from cern_colliderml_bigdata.common.config import PipelineConfig


def _ensure_jdk4py_shim(real_java_home: Path, repo_root: Path) -> Path:
    """Create a java wrapper stripping --add-modules=jdk.incubator.vector for jdk4py."""
    shim_dir = repo_root / ".tools" / "jdk4py-shim"
    shim_bin = shim_dir / "bin"
    shim_bin.mkdir(parents=True, exist_ok=True)
    wrapper = shim_bin / "java"
    real_java = real_java_home / "bin" / "java"
    script = (
        "#!/usr/bin/env bash\n"
        f'REAL_JAVA="{real_java}"\n'
        "ARGS=()\n"
        'for arg in "$@"; do\n'
        '  if [[ "$arg" == "--add-modules=jdk.incubator.vector" ]]; then\n'
        "    continue\n"
        "  fi\n"
        '  ARGS+=("$arg")\n'
        "done\n"
        'exec "$REAL_JAVA" "${ARGS[@]}"\n'
    )
    if not wrapper.exists() or wrapper.read_text(encoding="utf-8") != script:
        wrapper.write_text(script, encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim_dir


def ensure_java_home() -> str | None:
    """Configure SPARK_HOME, PySpark Python paths, and JAVA_HOME (with jdk4py fallback)."""
    os.environ.setdefault("SPARK_HOME", str(Path(pyspark.__file__).resolve().parent))
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    existing = os.environ.get("JAVA_HOME")
    if existing and (Path(existing) / "bin" / "java").exists():
        return existing

    if shutil.which("java"):
        return os.environ.get("JAVA_HOME")

    repo_root = Path(__file__).resolve().parents[3]
    for candidate in sorted((repo_root / ".tools").glob("jdk-*")):
        if (candidate / "bin" / "java").exists():
            os.environ["JAVA_HOME"] = str(candidate)
            os.environ["PATH"] = f"{candidate / 'bin'}:{os.environ.get('PATH', '')}"
            return str(candidate)

    try:
        import jdk4py

        real_home = Path(jdk4py.JAVA_HOME)
        if (real_home / "bin" / "java").exists():
            shim_dir = _ensure_jdk4py_shim(real_home, repo_root)
            os.environ["JAVA_HOME"] = str(shim_dir)
            os.environ["PATH"] = f"{shim_dir / 'bin'}:{os.environ.get('PATH', '')}"
            return str(shim_dir)
    except ImportError:
        pass

    return None


def stop_session(spark: SparkSession | None) -> None:
    """Stop a SparkSession and clear active SparkContext state for clean rebuild."""
    if spark is not None:
        spark.stop()
    if getattr(SparkContext, "_active_spark_context", None) is not None:
        SparkContext._active_spark_context = None
    if getattr(SparkSession, "_instantiatedSession", None) is not None:
        SparkSession._instantiatedSession = None
    if getattr(SparkSession, "_activeSession", None) is not None:
        SparkSession._activeSession = None


def build_session(
    cfg: PipelineConfig,
    *,
    kind: str = "etl",
    variant: str = "cpu",
    app_name: str | None = None,
) -> SparkSession:
    """Create a SparkSession tuned either for 1-core ETL tasks or multi-core XGBoost."""
    if kind not in ("etl", "train"):
        raise ValueError(f"Unsupported Spark session kind {kind!r}; expected 'etl' or 'train'.")

    ensure_java_home()
    builder = SparkSession.builder.appName(app_name or f"colliderml-spark-{kind}")

    if cfg.local:
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        master = f"local[{cfg.spark.local_cores}]"
        builder = (
            builder.master(master)
            .config("spark.driver.host", cfg.spark.driver_host)
            .config("spark.driver.bindAddress", cfg.spark.driver_host)
            .config("spark.task.cpus", "1")
            .config("spark.ui.enabled", "false")
        )
    else:
        builder = (
            builder.master(cfg.spark.master)
            .config("spark.driver.host", cfg.spark.driver_host)
            .config("spark.driver.bindAddress", cfg.spark.driver_host)
            .config("spark.driver.port", str(cfg.spark.driver_port))
            .config("spark.blockManager.port", str(cfg.spark.blockmanager_port))
            .config("spark.local.dir", cfg.spark.local_dir)
            .config("spark.eventLog.enabled", "true")
            .config("spark.eventLog.dir", cfg.spark.event_log_dir)
            .config("spark.executor.cores", str(cfg.spark.executor_cores))
        )
        Path(cfg.spark.event_log_dir).mkdir(parents=True, exist_ok=True)
        if kind == "etl":
            # Each PU200 Parquet shard stores 100 events in a single row group
            # (~17.7M nested particles/shard), so default/512 vectorized batches
            # load an entire shard (~1.5 GiB of OnHeapColumnVector) per task.
            # A small batch size bounds per-task vectorized reader memory by ~20x.
            builder = (
                builder.config("spark.task.cpus", "1")
                .config("spark.executor.memory", cfg.spark.etl_executor_memory)
                .config("spark.sql.parquet.columnarReaderBatchSize", "8")
            )
        else:
            cores_max = int(cfg.xgb.num_workers) * int(cfg.spark.executor_cores)
            builder = (
                builder.config("spark.task.cpus", str(cfg.spark.executor_cores))
                .config("spark.cores.max", str(cores_max))
                .config("spark.deploy.spreadOut", "true")
                .config("spark.executor.memory", cfg.spark.train_executor_memory)
            )
            if variant == "gpu":
                builder = builder.config(
                    "spark.executor.resource.gpu.amount", "1"
                ).config("spark.task.resource.gpu.amount", "1")

    builder = (
        builder.config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.shuffle.partitions", str(cfg.spark.shuffle_partitions))
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.driver.memory", cfg.spark.driver_memory)
    )
    return builder.getOrCreate()


def wait_for_executors(
    spark: SparkSession,
    expected_executors: int,
    timeout_sec: float = 120.0,
) -> int:
    """Wait until at least `expected_executors` Spark executors register with the driver."""
    if spark.sparkContext.master.startswith("local"):
        return 1

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        # getExecutorMemoryStatus includes the driver itself, so subtract 1.
        registered = max(0, spark.sparkContext._jsc.sc().getExecutorMemoryStatus().size() - 1)
        if registered >= expected_executors:
            return registered
        time.sleep(1.0)

    registered = max(0, spark.sparkContext._jsc.sc().getExecutorMemoryStatus().size() - 1)
    raise TimeoutError(
        f"Timed out waiting for {expected_executors} Spark executors (found {registered})."
    )
