#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  source "$REPO_ROOT/.env"
  set +a
fi

SECONDS=0
trap 'elapsed=$SECONDS; printf "\nElapsed: %02dh %02dm %02ds (%ds)\n" $((elapsed/3600)) $(((elapsed%3600)/60)) $((elapsed%60)) "$elapsed"' EXIT

# Used to pull a certain sample from the ColliderML dataset. Needs to be expanded;
colliderml download \
  --channels ttbar \
  --pileup pu0 \
  --objects tracks,particles \
  --max-events 200 \
  --out /mnt/shared/colliderml_sample