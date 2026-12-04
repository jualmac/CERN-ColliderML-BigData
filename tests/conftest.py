"""Shared pytest fixtures, JAVA_HOME setup, and deterministic synthetic dataset."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_AUTH_MODE", "disabled")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import ray

from cern_colliderml_bigdata.common.constants import PDG_TO_LABEL
from cern_colliderml_bigdata.spark_pipeline.session import ensure_java_home

ensure_java_home()

LARGE_UINT64_ID = (1 << 63) + 42


def _make_expected_row(
    *,
    event_id: int,
    d0: float,
    z0: float,
    phi: float,
    theta: float,
    qop: float,
    n_hits: int,
    pdg_id: int,
    split: str,
) -> dict[str, Any]:
    d0_32 = float(np.float32(d0))
    z0_32 = float(np.float32(z0))
    phi_32 = float(np.float32(phi))
    theta_32 = float(np.float32(theta))
    qop_32 = float(np.float32(qop))
    p_64 = abs(1.0 / float(np.float64(np.float32(qop))))
    pt_64 = p_64 * math.sin(float(np.float64(np.float32(theta))))
    eta_64 = -math.log(math.tan(float(np.float64(np.float32(theta))) / 2.0))
    return {
        "d0": d0_32,
        "z0": z0_32,
        "phi": phi_32,
        "theta": theta_32,
        "qop": qop_32,
        "n_hits": float(np.float32(n_hits)),
        "p": float(np.float32(p_64)),
        "pt": float(np.float32(pt_64)),
        "eta": float(np.float32(eta_64)),
        "label": int(PDG_TO_LABEL[pdg_id]),
        "event_id": int(event_id),
        "split": split,
    }


def _build_synthetic_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build synthetic events covering all 8 classes, splits, uint64 > 2**63, and edge cases."""
    tracks_events: list[dict[str, Any]] = []
    particles_events: list[dict[str, Any]] = []
    expected_rows: list[dict[str, Any]] = []

    def add_valid_event(event_id: int, split: str, entries: list[tuple[int, int, float, float, float, float, float, int]]) -> None:
        m_ids, d0s, z0s, phis, thetas, qops, hits, tids = [], [], [], [], [], [], [], []
        p_ids, pdgs, masses = [], [], []
        for idx, (pid, pdg, d0, z0, phi, theta, qop, nh) in enumerate(entries):
            m_ids.append(pid)
            d0s.append(d0)
            z0s.append(z0)
            phis.append(phi)
            thetas.append(theta)
            qops.append(qop)
            hits.append(list(range(1, nh + 1)))
            tids.append(idx)
            p_ids.append(pid)
            pdgs.append(pdg)
            masses.append(0.13957)
            expected_rows.append(
                _make_expected_row(
                    event_id=event_id,
                    d0=d0,
                    z0=z0,
                    phi=phi,
                    theta=theta,
                    qop=qop,
                    n_hits=nh,
                    pdg_id=pdg,
                    split=split,
                )
            )
        tracks_events.append(
            {
                "event_id": event_id,
                "majority_particle_id": m_ids,
                "d0": d0s,
                "z0": z0s,
                "phi": phis,
                "theta": thetas,
                "qop": qops,
                "hit_ids": hits,
                "track_id": tids,
            }
        )
        particles_events.append(
            {
                "event_id": event_id,
                "particle_id": p_ids,
                "pdg_id": pdgs,
                "mass": masses,
            }
        )

    # Train events (event_id % 100 < 70), including uint64 > 2**63
    add_valid_event(
        1,
        "train",
        [
            (LARGE_UINT64_ID, 211, 0.01, -0.5, 0.4, 1.1, 0.25, 8),
            (102, -211, -0.02, 0.6, -0.5, 1.3, -0.30, 7),
        ],
    )
    add_valid_event(
        2,
        "train",
        [
            (201, 321, 0.12, 1.1, 1.0, 0.9, 0.15, 6),
            (202, -321, -0.15, -1.2, -1.1, 1.8, -0.18, 9),
        ],
    )
    add_valid_event(
        3,
        "train",
        [
            (301, 2212, 0.30, 2.0, 0.2, 0.7, 0.10, 10),
            (302, -2212, -0.28, -2.1, -0.3, 2.1, -0.12, 11),
        ],
    )
    add_valid_event(
        4,
        "train",
        [
            (401, -11, 0.05, 0.2, 2.2, 1.5, 0.50, 5),
            (402, 11, -0.06, -0.3, -2.1, 1.6, -0.45, 5),
        ],
    )
    # Event 5 mixes 4 valid train tracks with all 6 invalid/filtered edge cases
    tracks_events.append(
        {
            "event_id": 5,
            "majority_particle_id": [501, 502, 503, 504, 505, 506, 507, 508, 999999, 509],
            "d0": [0.02, -0.03, 0.11, -0.14, 0.1, 0.1, 0.1, float("nan"), 0.1, 0.1],
            "z0": [-0.4, 0.5, 1.0, -1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "phi": [0.3, -0.4, 0.9, -1.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
            "theta": [1.05, 1.35, 0.85, 1.9, 1.0, 0.0, float(np.float32(math.pi)), 1.0, 1.0, 1.0],
            "qop": [0.22, -0.28, 0.14, -0.16, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2],
            "hit_ids": [[1, 2, 3]] * 10,
            "track_id": list(range(10)),
        }
    )
    particles_events.append(
        {
            "event_id": 5,
            "particle_id": [501, 502, 503, 504, 505, 506, 507, 508, 509],
            "pdg_id": [211, -211, 321, -321, 211, 211, 211, 211, 13],
            "mass": [0.14] * 9,
        }
    )
    for pid, pdg, d0, z0, phi, theta, qop in [
        (501, 211, 0.02, -0.4, 0.3, 1.05, 0.22),
        (502, -211, -0.03, 0.5, -0.4, 1.35, -0.28),
        (503, 321, 0.11, 1.0, 0.9, 0.85, 0.14),
        (504, -321, -0.14, -1.1, -1.0, 1.9, -0.16),
    ]:
        expected_rows.append(
            _make_expected_row(
                event_id=5,
                d0=d0,
                z0=z0,
                phi=phi,
                theta=theta,
                qop=qop,
                n_hits=3,
                pdg_id=pdg,
                split="train",
            )
        )

    add_valid_event(
        6,
        "train",
        [
            (601, 2212, 0.25, 1.8, 0.25, 0.75, 0.11, 10),
            (602, -2212, -0.26, -1.9, -0.35, 2.05, -0.13, 11),
            (603, -11, 0.04, 0.15, 2.1, 1.45, 0.48, 4),
            (604, 11, -0.05, -0.25, -2.0, 1.65, -0.42, 6),
        ],
    )

    # Val event (event_id = 75 -> bucket 75) with all 8 classes
    add_valid_event(
        75,
        "val",
        [
            (701, 211, 0.01, -0.5, 0.4, 1.1, 0.24, 8),
            (702, -211, -0.02, 0.6, -0.5, 1.3, -0.29, 7),
            (703, 321, 0.13, 1.05, 1.0, 0.88, 0.15, 6),
            (704, -321, -0.14, -1.15, -1.05, 1.85, -0.17, 9),
            (705, 2212, 0.28, 1.95, 0.22, 0.72, 0.10, 10),
            (706, -2212, -0.27, -2.05, -0.32, 2.08, -0.12, 11),
            (707, -11, 0.05, 0.18, 2.15, 1.48, 0.51, 5),
            (708, 11, -0.06, -0.28, -2.05, 1.62, -0.44, 5),
        ],
    )

    # Test event (event_id = 90 -> bucket 90) with all 8 classes
    add_valid_event(
        90,
        "test",
        [
            (801, 211, 0.015, -0.45, 0.35, 1.12, 0.23, 8),
            (802, -211, -0.025, 0.55, -0.45, 1.32, -0.31, 7),
            (803, 321, 0.115, 1.02, 0.95, 0.92, 0.16, 6),
            (804, -321, -0.145, -1.18, -1.08, 1.82, -0.19, 9),
            (805, 2212, 0.29, 1.98, 0.21, 0.68, 0.105, 10),
            (806, -2212, -0.29, -2.08, -0.31, 2.12, -0.115, 11),
            (807, -11, 0.045, 0.22, 2.18, 1.52, 0.49, 5),
            (808, 11, -0.055, -0.32, -2.12, 1.58, -0.46, 5),
        ],
    )
    return tracks_events, particles_events, expected_rows


def write_synthetic_parquet(root: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Write the synthetic dataset under `root` matching the real ColliderML layout."""
    tracks_events, particles_events, expected_rows = _build_synthetic_records()

    tracks_schema = pa.schema(
        [
            ("event_id", pa.uint32()),
            ("majority_particle_id", pa.list_(pa.uint64())),
            ("d0", pa.list_(pa.float32())),
            ("z0", pa.list_(pa.float32())),
            ("phi", pa.list_(pa.float32())),
            ("theta", pa.list_(pa.float32())),
            ("qop", pa.list_(pa.float32())),
            ("hit_ids", pa.list_(pa.list_(pa.uint32()))),
            ("track_id", pa.list_(pa.uint16())),
        ]
    )
    particles_schema = pa.schema(
        [
            ("event_id", pa.uint32()),
            ("particle_id", pa.list_(pa.uint64())),
            ("pdg_id", pa.list_(pa.int64())),
            ("mass", pa.list_(pa.float32())),
        ]
    )

    t_dir = root / "ttbar_pu0_tracks" / "data" / "ttbar_pu0_tracks"
    p_dir = root / "ttbar_pu0_particles" / "data" / "ttbar_pu0_particles"
    t_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)

    pq.write_table(pa.Table.from_pylist(tracks_events, schema=tracks_schema), t_dir / "part-0.parquet")
    pq.write_table(pa.Table.from_pylist(particles_events, schema=particles_schema), p_dir / "part-0.parquet")
    return root, expected_rows


@pytest.fixture()
def synthetic_dataset(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Provide a deterministic synthetic dataset directory and hand-derived expected rows."""
    return write_synthetic_parquet(tmp_path / "synthetic_input")


@pytest.fixture(scope="session")
def ray_session():
    """Session-scoped local Ray cluster with 2 CPUs and 0 GPUs."""
    tmp_ray = tempfile.mkdtemp(prefix="ray-pytest-")
    started = False
    if not ray.is_initialized():
        ray.init(
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            ignore_reinit_error=True,
            _temp_dir=tmp_ray,
        )
        started = True
    yield
    if started and ray.is_initialized():
        ray.shutdown()


@pytest.fixture(scope="session")
def spark_session():
    """Session-scoped local SparkSession (skips only if no Java runtime is available)."""
    java_home = ensure_java_home()
    if java_home is None and not os.environ.get("JAVA_HOME"):
        pytest.skip("No Java runtime found for PySpark local tests.")

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    from pyspark.sql import SparkSession
    from cern_colliderml_bigdata.spark_pipeline.session import stop_session

    spark = (
        SparkSession.builder.appName("colliderml-pytest")
        .master("local[2]")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield spark
    stop_session(spark)


@pytest.fixture()
def sample_input_dir() -> Path:
    """Return local sample directory from COLLIDERML_INPUT_DIR or skip integration tests."""
    val = os.environ.get("COLLIDERML_INPUT_DIR", "").strip()
    if not val or not Path(val).exists():
        pytest.skip("Set COLLIDERML_INPUT_DIR to a valid ColliderML sample directory.")
    return Path(val)
