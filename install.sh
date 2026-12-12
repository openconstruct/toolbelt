#!/usr/bin/env bash
# Build the venv, write a starter config.json.
set -euo pipefail
cd "$(dirname "$0")"

command -v python3 >/dev/null || { echo "need python3"; exit 1; }
command -v bwrap >/dev/null || echo "warning: bubblewrap missing; Bash tool is off until: sudo apt install bubblewrap"
command -v rg >/dev/null || echo "note: ripgrep missing; Grep/Glob fall back to grep (sudo apt install ripgrep)"
command -v pdftotext >/dev/null || echo "note: poppler-utils missing; PDF reading is off"

[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt

if [ ! -f config.json ]; then
    printf '{\n  "ip": "127.0.0.1:8080",\n  "endpoint": "/v1",\n  "key": ""\n}\n' > config.json
    chmod 600 config.json
    echo "wrote config.json -- set ip (host:port of your inference server)"
fi
echo "done. run: ./tb"
