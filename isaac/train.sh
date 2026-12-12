#!/usr/bin/env bash
# Train a RoboMining locomotion policy with the local Isaac Lab install.
#   isaac/train.sh go2|a2|g1 [extra isaaclab train args, e.g. --num_envs 2048 --max_iterations 500]
# Logs and checkpoints: isaac/logs/rsl_rl/robomining_<robot>/<date>/
set -e
ROBOT=${1:?robot (go2|a2|g1)}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
ISAACLAB=${ISAACLAB:-$HOME/IsaacLab}
TASK="RoboMining-Velocity-${ROBOT^}"
cd "$HERE"
PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
  uv run --project "$ISAACLAB" isaaclab train --rl_library rsl_rl --task "$TASK" \
  --external_callback robomining_rl.register "$@"
