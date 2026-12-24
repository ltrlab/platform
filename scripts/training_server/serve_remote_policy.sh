#!/usr/bin/env bash
# Serve a language-conditioned policy (SmolVLA first, then Isaac GR00T, or hold_still for LAN link checks) on the
# local LAN GPU host (e.g. 10 GB RTX 3080) over ZeroMQ for Minerva's RemotePolicy worker.
#   BACKEND=smolvla MODEL=/path/to/pretrained_model [PORT=5580] [VENV=$HOME/aizee-sim/.venv-smolvla] \
#       serve_remote_policy.sh [extra remote_policy serve flags]
set -euo pipefail
BACKEND=${BACKEND:-smolvla}
PORT=${PORT:-5580}
BIND=${BIND:-tcp://0.0.0.0:$PORT}
GPU=${GPU:-0}
DTYPE=${DTYPE:-bfloat16}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
S=${AIZEE_SIM:-$HOME/aizee-sim}
if [ -z "${VENV:-}" ]; then
    if [ "$BACKEND" = "groot" ] && [ -x "$S/.venv-groot/bin/python" ]; then
        VENV="$S/.venv-groot"
    elif [ -x "$S/.venv-smolvla/bin/python" ]; then
        VENV="$S/.venv-smolvla"
    else
        VENV="$REPO_ROOT/.venv-dev"
    fi
fi
PY="$VENV/bin/python"
[ -x "$PY" ] || {
    echo "no Python interpreter at $PY (set VENV=/path/to/venv)" >&2
    exit 1
}
ARGS=(--bind "$BIND" --backend "$BACKEND" --dtype "$DTYPE")
if [ -n "${MODEL:-}" ]; then
    ARGS+=(--model "$MODEL")
fi
exec env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$REPO_ROOT/src:${PYTHONPATH:-}" \
    PYTHONUNBUFFERED=1 "$PY" -m robot_platform.data.remote_policy serve "${ARGS[@]}" "$@"
