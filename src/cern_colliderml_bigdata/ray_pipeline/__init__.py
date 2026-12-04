"""Ray ML pipeline (Ray Data, Ray Train, Ray Tune) for CERN ColliderML PID."""

from __future__ import annotations

import os

# Ray 2.60 enables token auth by default, which requires writable ~/.ray and shared tokens.
os.environ.setdefault("RAY_AUTH_MODE", "disabled")
# Disable uv run runtime_env auto-hook so `uv run` executes directly against .venv.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
