#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

DRY_RUN=""
SKIP_DEV=0
VARIANT="cpu"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN="--dry-run"
      shift
      ;;
    --skip-dev)
      SKIP_DEV=1
      shift
      ;;
    --variant)
      VARIANT="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: ./run.sh [--dry-run] [--skip-dev] [--variant cpu|gpu]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

SECONDS=0
trap 'elapsed=$SECONDS; printf "\nTotal elapsed: %02dh %02dm %02ds (%ds)\n" $((elapsed/3600)) $(((elapsed%3600)/60)) $((elapsed%60)) "$elapsed"' EXIT

echo "=== Step 1: Sync & Build ==="
uv run python scripts/cluster.py sync $DRY_RUN
uv run python scripts/cluster.py build $DRY_RUN

echo "=== Step 2: Start Resource Monitor ==="
uv run python scripts/cluster.py up monitor $DRY_RUN
uv run python scripts/cluster.py status $DRY_RUN

# if [[ "$SKIP_DEV" -eq 0 ]]; then
#   echo "=== Step 3: Cluster Sanity Check (dev_pu0) ==="
#   uv run python scripts/run_benchmark.py --framework ray   --config configs/dev_pu0.yaml --variant "$VARIANT" --repetition 1 $DRY_RUN
#   uv run python scripts/run_benchmark.py --framework spark --config configs/dev_pu0.yaml --variant "$VARIANT" --repetition 1 $DRY_RUN
# fi

echo "=== Step 4: Full Benchmark (benchmark_pu200, ABBA order) ==="
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --variant "$VARIANT" --repetition 1 $DRY_RUN
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --variant "$VARIANT" --repetition 1 $DRY_RUN
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --variant "$VARIANT" --repetition 2 $DRY_RUN
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --variant "$VARIANT" --repetition 2 $DRY_RUN
uv run python scripts/run_benchmark.py --framework ray   --config configs/benchmark_pu200.yaml --variant "$VARIANT" --repetition 3 $DRY_RUN
uv run python scripts/run_benchmark.py --framework spark --config configs/benchmark_pu200.yaml --variant "$VARIANT" --repetition 3 $DRY_RUN

if [[ -z "$DRY_RUN" ]]; then
  echo "=== Step 5: Generate Comparison Table ==="
  uv run python scripts/compare_runs.py \
    --results-root /mnt/shared/results \
    --out /mnt/shared/results/comparison.md
else
  echo "[DRY-RUN] uv run python scripts/compare_runs.py --results-root /mnt/shared/results --out /mnt/shared/results/comparison.md"
fi

echo "=== Stopping Resource Monitor ==="
uv run python scripts/cluster.py down monitor $DRY_RUN
