#!/usr/bin/env bash
# Build an isolated .venv-smolvla environment for SmolVLA fine-tuning (coolserver) and LAN serving (10 GB RTX 3080),
# keeping .venv-lerobot untouched at openpi's pinned revision for ACT and LeRobot v2.1 dataset export.
set -euo pipefail
S=${AIZEE_SIM:-$HOME/aizee-sim}
mkdir -p "$S"
cd "$S"
python3.12 -m venv .venv-smolvla
. .venv-smolvla/bin/activate
pip install --upgrade pip wheel
pip install "lerobot[smolvla]" pyzmq msgpack pillow numpy
python -c "import lerobot, torch, zmq, msgpack; from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; print('OK smolvla', lerobot.__version__, torch.__version__, 'cuda=', torch.cuda.is_available())"
