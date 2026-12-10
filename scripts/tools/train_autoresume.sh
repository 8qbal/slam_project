#!/usr/bin/env bash
# Train a high level (LSTM) from scratch and relaunch from the latest checkpoint whenever Isaac Sim dies, until epoch
# MAX. The same --seed is passed on every launch. Only run folders named ${NAME}_<n> are resumed, so give every
# training its own NAME. Stops after 4 quick failures in a row. Logs: output/train_logs/${NAME}_<n>.log.
#
#   TASK=Spot-Nav-WarehouseMaze-Depth-v0 NAME=nav_lstm_gt_s43 SEED=43 bash scripts/tools/train_autoresume.sh
#
# Start it in its own tmux session (systemd-oomd kills a whole tmux scope, the loop included), and check the
# "Iteration time" in the log now and then: a hung run stays alive, so the loop cannot see it.
cd "$(dirname "$0")/../.." || exit 1
export SPOT_VSLAM_LOW_LEVEL_CKPT=${SPOT_VSLAM_LOW_LEVEL_CKPT:-policies/walls_soft_mirror_turn/model.pth} SPOT_VSLAM_HL_LSTM=1
TASK=${TASK:?set TASK}
NAME=${NAME:?set NAME}
SEED=${SEED:?set SEED}
MAX=${MAX:-7500}
NUM_ENVS=${NUM_ENVS:-16}
D=logs/rl_games/spot_navigation_ppo
mkdir -p output/train_logs
quick=0
while true; do
  CK=$(ls "$D/$NAME"_*/nn/last_*.pth 2>/dev/null | sed -E 's/.*_ep_([0-9]+)_.*/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
  EP=$(echo "$CK" | sed -nE 's/.*_ep_([0-9]+)_.*/\1/p')
  EP=${EP:-0}
  [ "$EP" -ge "$MAX" ] && { echo "$(date '+%m-%d %H:%M') DONE ep $EP: $CK"; break; }
  n=1
  while [ -e "output/train_logs/${NAME}_$n.log" ]; do n=$((n + 1)); done
  resume=()
  [ -n "$CK" ] && resume=(--checkpoint "$CK")
  echo "$(date '+%m-%d %H:%M') launch #$n from ep $EP ${CK:-(from scratch)}"
  t0=$(date +%s)
  uv run --no-sync python scripts/rl_games/train.py --task "$TASK" --cameras --num_envs "$NUM_ENVS" --seed "$SEED" \
    --max_iterations "$MAX" "${resume[@]}" "agent.params.config.full_experiment_name=${NAME}_$n" \
    > "output/train_logs/${NAME}_$n.log" 2>&1
  code=$?
  dt=$(($(date +%s) - t0))
  echo "$(date '+%m-%d %H:%M') exited with $code after $dt s"
  [ $dt -lt 300 ] && quick=$((quick + 1)) || quick=0
  [ $quick -ge 4 ] && { echo "STOP: 4 quick failures"; break; }
  sleep 20
done
