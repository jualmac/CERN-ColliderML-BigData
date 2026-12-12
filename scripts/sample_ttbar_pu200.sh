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

# Used to pull a certain sample from the ColliderML dataset. Needs to be expanded -> Change max events;
colliderml download \
  --channels ttbar \
  --pileup pu200 \
  --objects tracks,particles \
  --max-events 1000 \
  --out /mnt/shared/colliderml_full