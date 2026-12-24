#!/usr/bin/env bash
# The "20 new worlds" evaluation (docs/EVAL_RESULTS.md): small maze and warehouse, seeds 11-20, cuVSLAM pose, one
# jittered start per world (RUN_SEED, the same for every policy), 900 steps, camera noise 0 and 5 (noise seed =
# world seed). 40 runs, about 2 h. Needs SPOT_VSLAM_HL_LSTM=1 policies.
#
#   bash scripts/tools/eval_new_worlds.sh <checkpoint.pth> <out dir> <label>
#
# Results: <out dir>/results.log, one line "<label> s<noise> <world><seed>: PROTO RESULT ...". Safe to start again:
# finished runs are skipped; a run without a result is tried up to 3 times; 15 min timeout per run.
# RUN_SEED=2 draws another start for every world (default 42 = start 1 in the docs, 2 and 3 = starts 2 and 3); use another <out dir> for each start.
# SEEDS="11", WORLDS="wh" or SIGMAS="0" limit the runs (for a quick check). VIDEO=1 also records each run (top view) to
# <out dir>/<label>_s<noise>_<world><seed>/videos/clip_0000.mp4; recording changes the run (without it, runs are
# deterministic), so keep the results of an evaluation without VIDEO as the official ones.
cd "$(dirname "$0")/../.." || exit 1
CK=${1:?checkpoint}
O=${2:?out dir}
L=${3:?label}
[ -f "$CK" ] || { echo "no checkpoint $CK"; exit 1; }
export SPOT_VSLAM_HL_LSTM=1 SPOT_VSLAM_LOW_LEVEL_CKPT=${SPOT_VSLAM_LOW_LEVEL_CKPT:-policies/walls_soft_mirror_turn/model.pth}
mkdir -p "$O"; touch "$O/results.log"; echo "$CK" > "$O/checkpoint_$L.txt"
for seed in ${SEEDS:-11 12 13 14 15 16 17 18 19 20}; do
  for world in ${WORLDS:-maze wh}; do
    case $world in
      maze) task=Spot-Nav-SmallMaze-cuVSLAM-Depth-Play-v0; var=SPOT_VSLAM_MAZE_SEED; view="0 -8 20 --lookat 0 -1 0" ;;
      wh) task=Spot-Nav-Warehouse-cuVSLAM-Depth-Play-v0; var=SPOT_VSLAM_WAREHOUSE_SEED; view="0 -16 36 --lookat 0 -3 0" ;;
    esac
    for sigma in ${SIGMAS:-0 5}; do
      key="$L s$sigma $world$seed:"
      grep -q "^$key PROTO RESULT" "$O/results.log" && continue
      line=
      extra=() uvw=()
      if [ -n "$VIDEO" ]; then
        rm -rf "$O/${L}_s${sigma}_$world$seed"
        extra=(--video_dir "$O/${L}_s${sigma}_$world$seed" --eye $view)
        uvw=(--with "moviepy<2" --with imageio-ffmpeg)
      fi
      for try in 1 2 3; do
        line=$(env $var=$seed timeout 1500 uv run --no-sync "${uvw[@]}" python scripts/tools/eval_nav_protocol.py "${extra[@]}" --task $task \
          --num_envs 1 --max_steps 900 --checkpoint "$CK" --jitter_xy 0.5 --jitter_yaw 0.5 --run_seed ${RUN_SEED:-42} \
          --cam_noise $sigma --noise_seed $seed --trace_npz "$O/${L}_s${sigma}_$world$seed.npz" 2>&1 \
          | grep -E "PROTO (RESULT|SLAM)" | tr '\n' ' ')
        [ -n "$line" ] && break
        echo "$(date '+%m-%d %H:%M') $key no result, try $try" >> "$O/retries.log"
      done
      echo "$key ${line:-NO RESULT}" | tee -a "$O/results.log"
    done
  done
done
echo "ALLDONE $L" | tee -a "$O/results.log"
