#!/usr/bin/env bash
set -e

python3 -m uvicorn app.main:app \
  --host "${APP_HOST:-192.168.88.62}" \
  --port "${APP_PORT:-9070}" \
  --reload
