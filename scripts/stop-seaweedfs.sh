#!/usr/bin/env bash
set -euo pipefail

# Disabled nodes: thor-01 mithras-01 mithras-02
for h in zagreus-01 zagreus-02 zagreus-03 thor-02; do
  ssh -o ConnectTimeout=5 "$h" "docker rm -f seaweedfs-mount seaweedfs-volume seaweedfs-server 2>/dev/null || true; sudo umount -l /mnt/shared 2>/dev/null || true" || true
done