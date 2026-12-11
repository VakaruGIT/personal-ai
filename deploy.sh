#!/usr/bin/env bash
# Optional, setup 3: sync the repo to a remote host (e.g. a Raspberry Pi) and (re)build there.
# Reads DEPLOY_HOST / DEPLOY_DIR from the local .env. The remote host needs its own .env
# (BIND_IP, CHAT_OLLAMA_URL, ...); remote data/ and .env are never touched.
set -euo pipefail

cd "$(dirname "$0")"
if [[ -f .env ]]; then
  set -a; source .env; set +a
fi
HOST="${DEPLOY_HOST:?set DEPLOY_HOST in .env (an SSH host)}"
DIR="${DEPLOY_DIR:-docker/personal-ai}"

# The remote .env must set these, otherwise the app binds only to 127.0.0.1 there
# and indexing waits for an embedding model.
missing=$(ssh "$HOST" "cd $DIR 2>/dev/null && for k in BIND_IP EMBED_MODEL EMBED_DIM; do
  grep -Eq \"^\$k=.+\" .env 2>/dev/null || echo \$k; done" || true)
if [[ -n "$missing" ]] || ! ssh "$HOST" "test -f $DIR/.env"; then
  echo "error: $HOST:$DIR/.env is missing or lacks: ${missing:-the file itself}" >&2
  echo "create or complete it first (see .env.example)" >&2
  exit 1
fi
bind=$(ssh "$HOST" "sed -n 's/^BIND_IP=//p' $DIR/.env | tail -1")
bind="${bind%%#*}"                       # drop a trailing comment
bind=$(printf '%s' "$bind" | tr -d " \t\r\"'")  # drop spaces, CR and quotes
bind="${bind:-127.0.0.1}"                # compose's default when unset
if [[ "$bind" == 127.* || "$bind" == localhost || "$bind" == ::1 ]]; then
  echo "error: BIND_IP=$bind on $HOST is reachable only from $HOST itself." >&2
  echo "set it to $HOST's home-network or Tailscale IP" >&2
  exit 1
fi
rsync -az --delete \
  --exclude '.git/' --exclude '.venv/' --exclude 'data/' --exclude '.env' \
  --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude 'tests/' \
  ./ "$HOST:$DIR/"
ssh "$HOST" "cd $DIR && docker compose up -d --build --remove-orphans && docker image prune -f >/dev/null"
echo "deployed to $HOST:$DIR"
