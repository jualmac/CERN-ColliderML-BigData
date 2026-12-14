#!/usr/bin/env bash
set -euo pipefail

# Start SeaweedFS services across active UFRGS cluster nodes over SSH.
#   - thor-02: seaweedfs-server + seaweedfs-mount
#   - workers: seaweedfs-volume + seaweedfs-mount
#   (thor-01 disabled due to faulty RAM)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER_DIR="$(cd "${SCRIPT_DIR}/../docker" && pwd)"
REMOTE_DIR="${REMOTE_DIR:-~/seaweedfs-docker}"

MASTER_HOST="thor-02"
MASTER_IP="100.106.57.105"

# Worker nodes: "ssh_host:tailscale_ip"
WORKERS=(
  # "thor-01:100.76.228.16"
  # "mithras-01:100.83.26.41"
  # "mithras-02:100.74.208.127"
  "zagreus-01:100.111.234.100"
  "zagreus-02:100.124.193.87"
  "zagreus-03:100.92.15.99"
)

SSH_OPTS=(-o BatchMode=no -o ConnectTimeout=10)
if [[ -t 0 ]]; then
  SSH_TTY_OPTS=(-t)
else
  SSH_TTY_OPTS=()
fi

log() {
  printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

sync_docker_files() {
  local host="$1"
  log "Syncing Docker files to ${host}:${REMOTE_DIR}"
  ssh "${SSH_OPTS[@]}" "$host" "mkdir -p ${REMOTE_DIR}"
  scp -q "${SSH_OPTS[@]}" \
    "${DOCKER_DIR}/docker-compose.yml" \
    "${DOCKER_DIR}/Dockerfile.seaweedfs" \
    "${DOCKER_DIR}/Dockerfile.seaweedfs-mount" \
    "${host}:${REMOTE_DIR}/"
}

prepare_node() {
  local host="$1"
  local remote_cmd
  read -r -d '' remote_cmd <<'EOF' || true
set -euo pipefail

# Remove any legacy non-Compose seaweedfs containers so Compose can take over cleanly
# (does NOT touch /var/seaweedfs/data)
for cname in seaweedfs-mount seaweedfs-volume seaweedfs-server; do
  if docker inspect "$cname" >/dev/null 2>&1; then
    project="$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project" }}' "$cname" 2>/dev/null || true)"
    if [[ -z "$project" ]]; then
      echo "Removing legacy non-Compose container: $cname"
      docker rm -f "$cname" >/dev/null
    fi
  fi
done

# Clear any stale /mnt/shared FUSE mount(s) BEFORE checking/creating /mnt/shared
# (a stale FUSE mount causes `[[ ! -d /mnt/shared ]]` and `mkdir -p` to fail with ENOTCONN)
if ! docker ps --format '{{.Names}}' | grep -qx 'seaweedfs-mount'; then
  while mount | grep -q ' on /mnt/shared '; do
    sudo umount -l /mnt/shared 2>/dev/null || break
  done
fi

# Ensure local data dir and FUSE mount point exist
if [[ ! -d /var/seaweedfs/data || ! -d /mnt/shared ]]; then
  sudo mkdir -p /var/seaweedfs/data /mnt/shared
fi

# Ensure /mnt is a shared mount point so FUSE mounts propagate from the container to the host
if ! findmnt -no PROPAGATION /mnt 2>/dev/null | grep -qw shared; then
  sudo mount --bind /mnt /mnt
  sudo mount --make-rshared /mnt
fi
EOF

  log "Preparing directories, /mnt rshared propagation, and checking legacy containers on ${host}"
  ssh "${SSH_OPTS[@]}" "${SSH_TTY_OPTS[@]}" "$host" "bash -c $(printf '%q' "$remote_cmd")"
}

wait_for_master_and_filer() {
  log "Waiting for SeaweedFS Master (${MASTER_IP}:9333) and Filer (${MASTER_IP}:8888) on ${MASTER_HOST}"
  ssh "${SSH_OPTS[@]}" "$MASTER_HOST" bash -s -- "$MASTER_IP" <<'EOF'
set -euo pipefail
master_ip="$1"

for i in $(seq 1 30); do
  if curl -sf "http://${master_ip}:9333/dir/status" >/dev/null 2>&1 && \
     curl -sf "http://${master_ip}:8888/" >/dev/null 2>&1; then
    echo "Master and Filer are ready."
    exit 0
  fi
  sleep 1
done

echo "ERROR: Timed out waiting for SeaweedFS Master/Filer on ${master_ip}" >&2
exit 1
EOF
}

start_master_node() {
  sync_docker_files "$MASTER_HOST"
  prepare_node "$MASTER_HOST"

  log "Starting seaweedfs-server on ${MASTER_HOST} (${MASTER_IP})"
  ssh "${SSH_OPTS[@]}" "$MASTER_HOST" \
    "cd ${REMOTE_DIR} && MASTER_IP=${MASTER_IP} NODE_IP=${MASTER_IP} docker compose --profile storage-server up -d --build seaweedfs-server"

  wait_for_master_and_filer

  log "Starting seaweedfs-mount on ${MASTER_HOST}"
  ssh "${SSH_OPTS[@]}" "$MASTER_HOST" \
    "cd ${REMOTE_DIR} && MASTER_IP=${MASTER_IP} NODE_IP=${MASTER_IP} docker compose --profile storage-server up -d --build seaweedfs-mount"

  local chmod_cmd
  read -r -d '' chmod_cmd <<'EOF' || true
set -euo pipefail
for i in $(seq 1 15); do
  if mount | grep -q ' on /mnt/shared '; then
    sudo chmod 777 /mnt/shared
    exit 0
  fi
  sleep 1
done
echo "WARNING: /mnt/shared not yet mounted on $(hostname); skipping chmod 777" >&2
EOF

  log "Ensuring /mnt/shared is writable on ${MASTER_HOST}"
  ssh "${SSH_OPTS[@]}" "${SSH_TTY_OPTS[@]}" "$MASTER_HOST" "bash -c $(printf '%q' "$chmod_cmd")"
}

start_worker_node() {
  local host="$1"
  local node_ip="$2"

  sync_docker_files "$host"
  prepare_node "$host"

  log "Starting seaweedfs-volume and seaweedfs-mount on ${host} (${node_ip})"
  ssh "${SSH_OPTS[@]}" "$host" \
    "cd ${REMOTE_DIR} && MASTER_IP=${MASTER_IP} NODE_IP=${node_ip} docker compose --profile storage-worker up -d --build"
}

verify_cluster() {
  log "Verifying SeaweedFS cluster topology on ${MASTER_HOST}"
  ssh "${SSH_OPTS[@]}" "$MASTER_HOST" bash -s -- "$MASTER_IP" <<'EOF'
set -euo pipefail
master_ip="$1"
status_json="$(curl -sf "http://${master_ip}:9333/dir/status")"
if command -v jq >/dev/null 2>&1; then
  printf '%s\n' "$status_json" | jq -r '.Topology.DataCenters[].Racks[].DataNodes[] | "\(.Url)\tVolumes: \(.Volumes)/\(.Max)"'
else
  printf '%s\n' "$status_json"
fi
EOF

  log "Verifying /mnt/shared FUSE mount on all nodes"
  local all_hosts=("$MASTER_HOST")
  local entry
  for entry in "${WORKERS[@]}"; do
    all_hosts+=("${entry%%:*}")
  done

  local host
  local failed=0
  for host in "${all_hosts[@]}"; do
    if ssh "${SSH_OPTS[@]}" "$host" "for i in \$(seq 1 10); do mount | grep -q ' on /mnt/shared ' && exit 0; sleep 1; done; exit 1"; then
      printf '  [OK]   %s: /mnt/shared mounted\n' "$host"
    else
      printf '  [FAIL] %s: /mnt/shared NOT mounted\n' "$host" >&2
      failed=1
    fi
  done

  return "$failed"
}

main() {
  start_master_node

  local entry host node_ip
  for entry in "${WORKERS[@]}"; do
    host="${entry%%:*}"
    node_ip="${entry##*:}"
    start_worker_node "$host" "$node_ip"
  done

  verify_cluster
  log "SeaweedFS cluster startup complete."
}

main "$@"
