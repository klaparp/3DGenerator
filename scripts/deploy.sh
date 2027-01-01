#!/usr/bin/env bash
# Deploy 3D Generator to myserver (port 3300) as a systemd *user* service. Idempotent.
# Never overwrites the env file (API key) or the data folder. Needs: checks passed (`pnpm test`, `pnpm e2e`).
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${DEPLOY_HOST:-myserver}
export PATH="$HOME/.local/share/fnm:$PATH"; command -v fnm >/dev/null && eval "$(fnm env)"
pnpm -s build

ssh "$HOST" 'mkdir -p ~/3d-generator/web'
rsync -az --delete --exclude .venv --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude /tests server/ "$HOST:3d-generator/server/"
rsync -az --delete web/dist/ "$HOST:3d-generator/web/dist/"
scp -q docs/3d-generator.env.example "$HOST:3d-generator/"

ssh "$HOST" bash -s <<'REMOTE'
set -euo pipefail
PORT=3300; APP=3d-generator
export PATH="$HOME/.local/bin:$PATH" XDG_RUNTIME_DIR="/run/user/$(id -u)"
if ss -ltnH "sport = :$PORT" | grep -q . && ! systemctl --user is-active -q $APP.service; then
  echo "STOP: port $PORT is used by something else" >&2; exit 1
fi
before=$(ss -ltnH | awk '{print $4}' | grep -v ":$PORT$" | sort -u)
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1
cd ~/$APP/server && uv sync --frozen --no-dev --python 3.13 --quiet
.venv/bin/python -m compileall -q app

mkdir -p -m 700 ~/.config/$APP ~/$APP/data
ENVF=~/.config/$APP/$APP.env
[ -f "$ENVF" ] || ( umask 077; cp ~/$APP/$APP.env.example "$ENVF"; echo "created $ENVF" )
chmod 600 "$ENVF"
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/$APP.service <<UNIT
[Unit]
Description=3D Generator (LAN only)
After=network-online.target

[Service]
WorkingDirectory=%h/$APP/server
Environment=DATA_DIR=%h/$APP/data WEB_DIR=%h/$APP/web/dist PYTHONUNBUFFERED=1
# Few threads and low priority: the host is shared with other services
Environment=OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
EnvironmentFile=%h/.config/$APP/$APP.env
ExecStart=%h/$APP/server/.venv/bin/uvicorn --factory app.main:create_app --host 0.0.0.0 --port $PORT --no-access-log --no-server-header
Restart=always
RestartSec=3
TimeoutStopSec=20
UMask=0077
MemoryHigh=1700M
MemoryMax=2G
CPUWeight=15
Nice=10

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable -q $APP.service
systemctl --user restart $APP.service
for _ in $(seq 1 40); do curl -fs localhost:$PORT/api/health >/dev/null && break; sleep 0.5; done
echo "health: $(curl -fsS localhost:$PORT/api/health)"
after=$(ss -ltnH | awk '{print $4}' | grep -v ":$PORT$" | sort -u)
[ "$before" = "$after" ] && echo "other ports unchanged" || { echo "OTHER PORTS CHANGED"; diff <(echo "$before") <(echo "$after") || true; exit 1; }
REMOTE
