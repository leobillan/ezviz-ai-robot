#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating Python 3.12 virtual environment..."
  uv venv --python 3.12 .venv
  uv pip install -r requirements.txt
fi

source .venv/bin/activate
echo "Starting EZVIZ C6/H6c AI Hunter Tracker at http://localhost:8000"
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
