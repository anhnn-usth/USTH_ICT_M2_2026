#!/usr/bin/env bash
# Start a local MLflow Tracking Server inside the active Python virtual environment.
set -euo pipefail

mkdir -p mlflow_server/artifacts

HOST="${MLFLOW_HOST:-127.0.0.1}"
PORT="${MLFLOW_PORT:-5000}"

echo "Starting MLflow Tracking Server on http://${HOST}:${PORT} ..."
exec mlflow server \
  --host "${HOST}" \
  --port "${PORT}" \
  --backend-store-uri "sqlite:///mlflow_server/mlflow.db" \
  --artifacts-destination "./mlflow_server/artifacts" \
  --serve-artifacts
