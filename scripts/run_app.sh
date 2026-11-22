#!/usr/bin/env bash
# Serve the dashboard on http://localhost:5001 (loads results/, never trains).
#   ./scripts/run_app.sh             start the server
#   ./scripts/run_app.sh --restart   stop whatever is on the port first
#   PORT=5002 ./scripts/run_app.sh   use another port
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="$HOME/aimlel-venv/bin/python"
PORT="${PORT:-5001}"
[ -x "$PY" ] || { echo "✗ $PY not found — run scripts/setup_fhe_env.sh first"; exit 1; }
[ -f results/metrics.json ] || { echo "✗ No results yet — run scripts/run_experiments.sh first"; exit 1; }

BUSY="$(lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null || true)"
if [ -n "$BUSY" ]; then
  if [ "${1:-}" = "--restart" ]; then
    echo "▶ Stopping the server already on port $PORT (pid $BUSY)"
    kill $BUSY 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      lsof -ti "tcp:$PORT" -sTCP:LISTEN >/dev/null 2>&1 || break
      sleep 0.5
    done
  else
    echo "✗ Port $PORT is already in use (pid $BUSY)."
    echo "  Restart it with:  ./scripts/run_app.sh --restart"
    echo "  Or use another:   PORT=5002 ./scripts/run_app.sh"
    exit 1
  fi
fi
export PORT
exec "$PY" -u -m webapp.server
