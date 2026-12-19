#!/usr/bin/env bash
set -euo pipefail

# One-command model rollback per page 15: ./deploy/rollback.sh child2 v3
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <child1|child2|child3> <version_tag>" >&2
  exit 1
fi

SERVICE="$1"
VERSION="$2"
ENV_FILE="${SWARM_VERSIONS_FILE:-deploy/.env.versions}"
COMPOSE_FILE="${SWARM_COMPOSE_FILE:-deploy/docker-compose.yml}"

case "$SERVICE" in
  child1) VAR="CHILD1_VERSION" ;;
  child2) VAR="CHILD2_VERSION" ;;
  child3) VAR="CHILD3_VERSION" ;;
  *)
    echo "Unknown child service: $SERVICE (expected child1, child2, or child3)" >&2
    exit 1
    ;;
esac

MODEL_BASE="${SWARM_MODEL_ROOT:-/opt/swarm/models}"
if [[ -d "${MODEL_BASE}/${SERVICE}" && ! -d "${MODEL_BASE}/${SERVICE}/${VERSION}" ]]; then
  echo "Target version directory does not exist: ${MODEL_BASE}/${SERVICE}/${VERSION}" >&2
  exit 1
fi

touch "$ENV_FILE"
if grep -q "^${VAR}=" "$ENV_FILE"; then
  sed -i.bak "s|^${VAR}=.*|${VAR}=${VERSION}|" "$ENV_FILE" && rm -f "${ENV_FILE}.bak"
else
  echo "${VAR}=${VERSION}" >> "$ENV_FILE"
fi

echo "Updated ${VAR}=${VERSION} in ${ENV_FILE}"
if [[ -n "${SWARM_SKIP_COMPOSE_UP:-}" ]]; then
  echo "SWARM_SKIP_COMPOSE_UP set; version pinned in ${ENV_FILE} without redeploying."
elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" up -d --no-deps "$SERVICE"
else
  echo "Docker daemon not active; version pinned in ${ENV_FILE} for next compose up."
fi
