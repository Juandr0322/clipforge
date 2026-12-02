#!/usr/bin/env bash
# ClipForge web app for WSL, Linux or macOS: ./start.sh [port]
# Ctrl+C stops it. The first run sets up .venv and installs requirements.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
    echo "First run: setting up ClipForge. This takes a few minutes."
    python3 -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

# Best highlight model unless .env or the environment already set one.
if [ -z "${CLIPFORGE_HL:-}" ] && ! grep -q '^CLIPFORGE_HL=' .env 2>/dev/null; then
    export CLIPFORGE_HL="anthropic:claude-sonnet-5-5"
fi

# Port: first argument, else CLIPFORGE_PORT (environment, then .env), else 8100.
# A busy port is an error; ClipForge never picks another one.
PORT="${1:-${CLIPFORGE_PORT:-}}"
if [ -z "$PORT" ]; then
    PORT="$(sed -n 's/^CLIPFORGE_PORT=//p' .env 2>/dev/null | tail -n 1 | tr -d '\r\t ' || true)"
fi
PORT="${PORT:-8100}"
URL="http://localhost:${PORT}"

open_browser() {
    # wait up to 60 s for the server, then open the page
    for _ in $(seq 1 120); do
        if .venv/bin/python -c "import socket,sys; socket.create_connection(('127.0.0.1', int(sys.argv[1])), 1)" "$PORT" 2>/dev/null; then
            if command -v explorer.exe >/dev/null 2>&1; then
                explorer.exe "$URL" >/dev/null 2>&1 || true   # WSL: Windows browser
            elif command -v xdg-open >/dev/null 2>&1; then
                xdg-open "$URL" >/dev/null 2>&1 || true
            elif command -v open >/dev/null 2>&1; then
                open "$URL" >/dev/null 2>&1 || true
            fi
            return
        fi
        sleep 0.5
    done
}
open_browser &

echo "Starting ClipForge on ${URL}  (Ctrl+C to stop)"
exec .venv/bin/python -m clipforge.cli serve --port "$PORT"
