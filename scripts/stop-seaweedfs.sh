#!/usr/bin/env bash
set -euo pipefail

for h in thor-02 mithras-01 mithras-02 zagreus-01 zagreus-02 zagreus-03 thor-01; do
  ssh "$h" "docker rm -f seaweedfs-mount seaweedfs-volume seaweedfs-server 2>/dev/null || true; sudo umount -l /mnt/shared 2>/dev/null || true"
done