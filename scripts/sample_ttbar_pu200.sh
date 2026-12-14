#!/usr/bin/env bash
set -euo pipefail

# Export ./.env (required for HF's token);
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  source "$REPO_ROOT/.env"
  set +a
fi

# Tracks how long the script takes to run;
SECONDS=0
trap 'elapsed=$SECONDS; printf "\nElapsed: %02dh %02dm %02ds (%ds)\n" $((elapsed/3600)) $(((elapsed%3600)/60)) $((elapsed%60)) "$elapsed"' EXIT

# Pull a sample from the ColliderML dataset with pileup of 200. Change --max-events for the number of observations;
colliderml download \
  --channels ttbar \
  --pileup pu200 \
  --objects tracks,particles \
  --max-events 100000 \
  --out /mnt/shared/colliderml_pu200