#!/usr/bin/env bash
# 30_build_sandbox.sh — build the rust:1-sandbox verification image.
# Idempotent: rebuilds only if the image is missing or the Dockerfile changed.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

need docker
docker info >/dev/null 2>&1 || die "docker daemon not running"

IMAGE="rust:1-sandbox"
DF="$SELFED_DIR/scripts/sandbox.Dockerfile"

# Rebuild if image missing or Dockerfile newer than image creation.
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  img_time=$(docker image inspect -f '{{.Created}}' "$IMAGE")
  df_time=$(date -u -d "@$(stat -c %Y "$DF")" +%Y-%m-%dT%H:%M:%SZ)
  if [[ "$img_time" < "$df_time" ]]; then
    log "Dockerfile changed since image build — rebuilding"
    docker build -t "$IMAGE" -f "$DF" "$SELFED_DIR/scripts"
  else
    log "image $IMAGE up to date"
  fi
else
  log "building $IMAGE..."
  docker build -t "$IMAGE" -f "$DF" "$SELFED_DIR/scripts"
fi

docker image inspect -f 'image: {{.RepoTags}} size: {{.Size}}' "$IMAGE" >/dev/null
log "done: $IMAGE ready"