#!/usr/bin/env bash
# Fine-tune SmolVLA (lerobot/smolvla_base) on an exported Minerva multi-task LeRobot dataset in .venv-smolvla,
# in a detached tmux session named $NAME on GPU $GPU.
#   NAME=smolvla-handoff DATA=$AIZEE_SIM/data/lerobot/minerva-multitask [GPU=0] [STEPS=20000] [BATCH=16] \
#       train_smolvla.sh [extra lerobot-train flags]
# Serve the resulting pretrained_model directory on the 10 GB RTX 3080 LAN box with serve_remote_policy.sh.
set -euo pipefail
: "${NAME:?set NAME}" "${DATA:?set DATA}"
S=${AIZEE_SIM:-$HOME/aizee-sim}
GPU=${GPU:-0}
STEPS=${STEPS:-20000}
BATCH=${BATCH:-16}
BASE_MODEL=${BASE_MODEL:-lerobot/smolvla_base}
if [ -e "$S/ckpt/$NAME" ]; then
    echo "$S/ckpt/$NAME exists: pick another NAME" >&2
    exit 1
fi
SESSION=${NAME//./_}
if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "tmux session $SESSION exists" >&2
    exit 1
fi
[ -f "$DATA/meta/info.json" ] || {
    echo "no LeRobot dataset at $DATA" >&2
    exit 1
}
[ -x "$S/.venv-smolvla/bin/python" ] || {
    echo "no $S/.venv-smolvla: run setup_smolvla.sh" >&2
    exit 1
}
mkdir -p "$S/ckpt" "$S/logs" "$S/tmp"
TRAIN_MOD="lerobot.scripts.lerobot_train"
if ! "$S/.venv-smolvla/bin/python" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$TRAIN_MOD') else 1)"; then
    TRAIN_MOD="lerobot.scripts.train"
fi
cmd=(env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_HOME="$S/torch-home" TMPDIR="$S/tmp"
    PYTHONUNBUFFERED=1 nice -n 10 "$S/.venv-smolvla/bin/python" -m "$TRAIN_MOD"
    --policy.path="$BASE_MODEL" --policy.device=cuda --dataset.repo_id="minerva/$(basename "$DATA")"
    --dataset.root="$DATA" --batch_size="$BATCH" --steps="$STEPS" --save_freq=2000 --log_freq=25
    --seed=1000 --num_workers=4 --eval_freq=0 --wandb.enable=false --job_name=smolvla
    --output_dir="$S/ckpt/$NAME" "$@")
printf -v line '%q ' "${cmd[@]}"
tmux new-session -d -s "$SESSION" "cd $S && { echo \"started \$(date -Is): $line\"; $line; echo \"exit \$? at \$(date -Is)\"; } 2>&1 | tee -a $S/logs/$NAME.log"
echo "started tmux session $SESSION (tmux attach -t $SESSION); log $S/logs/$NAME.log; checkpoints $S/ckpt/$NAME"
