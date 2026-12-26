# Scripts

Run everything from the repo root. Use `uv run --no-sync python` (or `~/IsaacLab/isaaclab.sh -p`) if the Isaac Lab
venv is not active. Isaac Lab 3.0 is headless by default: add `--viz kit` for a window. Every task has a depth camera,
so pass `--cameras` (`isaaclab train` has no camera flag; use `scripts/rl_games/train.py`).

## Setup (for anything with ORB-SLAM3 / ROS 2)

```bash
source /opt/ros/jazzy/setup.bash
source ~/orbslam3/ws/install/setup.bash
export ORB_SLAM3_ROOT=~/orbslam3/ORB_SLAM3
# start ORB-SLAM3 in a second terminal before playing a policy with SLAM
ros2 launch source/spot_vslam/ros2/spot_orbslam3/launch/orbslam3_rgbd.launch.py robot_index:=0
# or stereo (left + right image, tasks Spot-Nav-Map{A,B}-Stereo-Play-v0):
# ros2 launch source/spot_vslam/ros2/spot_orbslam3/launch/orbslam3_stereo.launch.py robot_index:=0
```

## Current high level (LSTM)

Commands: top of [`RUN_COMMANDS.txt`](RUN_COMMANDS.txt) (play, 23-run check) and
[`TRAIN_COMMANDS.txt`](TRAIN_COMMANDS.txt) (training). Set `SPOT_VSLAM_HL_LSTM=1` for all of them.

## Paper policies and the older high level (Maps A / B: obsolete)

```bash
# 1. Low level (~13 h). Output: logs/rl_games/spot_paper_ppo/<run>/nn/spot_paper_ppo.pth
python scripts/rl_games/train.py --task Spot-Paper-v0 --num_envs 512 --cameras
python scripts/rl_games/play.py  --task Spot-Paper-Play-v0 --cameras --checkpoint <low-level .pth> --viz kit

# 2. High level (manager-based, 16 envs, ~500k steps). The frozen low level comes from SPOT_VSLAM_LOW_LEVEL_CKPT.
#    Output: logs/rl_games/spot_navigation_ppo/<run>/nn/
export SPOT_VSLAM_LOW_LEVEL_CKPT=policies/walls_soft_mirror_turn/model.pth  # the low level LOW_LEVEL_TASK is set for
python scripts/rl_games/train.py --task Spot-Nav-MapA-v0 --cameras

# 3. Play the high level: with ORB-SLAM3 (start it first, see Setup) or with the GT pose
python scripts/rl_games/play.py --task Spot-Nav-MapA-Play-v0    --cameras --checkpoint <high-level .pth> --viz kit
python scripts/rl_games/play.py --task Spot-Nav-MapA-GT-Play-v0 --cameras --checkpoint <high-level .pth> --viz kit
```

### SB3 high level (the current paper high-level checkpoint, and the paper tables)

```bash
python scripts/high_level/train_high_level_ppo.py --paper --task Spot-Paper-high-level-MapA-v0 \
  --low_level_task Spot-Paper-high-level-MapA-v0 --checkpoint <low-level .pth>
# --no_ros2 = no SLAM (GT pose); --enable_dense_mapping --dense_pose_source gt = TSDF map; --navigation_test = stop at goal
python scripts/high_level/load_high_level.py --paper --viz kit \
  --low_level_task Spot-Paper-high-level-MapA-Play-v0 --low_level_checkpoint <low-level .pth> \
  --high_level_checkpoint output/checkpoints/high_level_paper/high_level_policy.zip --deterministic_policy --steps 3000
```

## Tables and plots (`tools/`)

These use the SB3 high level and start ORB-SLAM3 themselves. Set `LOW_CKPT` and `HIGH_CKPT`.

```bash
bash scripts/tools/run_navigation_test.sh    # Table 9: success %, collisions, steps, time (Map A and B)
bash scripts/tools/run_system_load_test.sh   # Tables 7-8: FPS, CPU, RAM, disk for RL / +VSLAM / +TSDF
python scripts/tools/summarize_system_load.py output/system_load_test   # re-print Tables 7-8
```

LSTM high level (A / B): long training with automatic restarts, and the 20-new-worlds evaluation (40 runs, ~2 h).

```bash
TASK=Spot-Nav-WarehouseMaze-Depth-v0 NAME=nav_lstm_gt_s43 SEED=43 bash scripts/tools/train_autoresume.sh
bash scripts/tools/eval_new_worlds.sh <checkpoint.pth> output/new_worlds_s43 A43
RUN_SEED=2 bash scripts/tools/eval_new_worlds.sh <checkpoint.pth> output/new_worlds_start2 A43   # another start
WORLDS=wh SIGMAS=0 bash scripts/tools/eval_new_worlds.sh <checkpoint.pth> output/check A43   # only some of the runs
```

SLAM error vs success of the 480 A / B runs, no simulation except `probe_a43_turn.py` (`docs/SLAM_ERROR_ANALYSIS.md`):

```bash
uv run --no-sync python scripts/analysis/slam_error_analysis.py --from_csv   # without the flag: from the raw output/ files
uv run --no-sync --with imageio-ffmpeg python scripts/analysis/a43_warehouse_analysis.py
SPOT_VSLAM_HL_LSTM=1 SPOT_VSLAM_LOW_LEVEL_CKPT=policies/walls_soft_mirror_turn/model.pth \
  uv run --no-sync python scripts/analysis/probe_a43_turn.py --conditions A43 "A43>B43"   # Isaac Sim, 2.5 min per condition
uv run --no-sync python scripts/analysis/a43_turn_summary.py
uv run --no-sync --with imageio-ffmpeg python scripts/analysis/make_doc_images.py   # docs/GALLERY.md, needs the local videos
```

A vs B at several checkpoints (`docs/CHECKPOINT_COMPARISON.md`):

```bash
# Isaac Sim, 20 worlds in one simulation, 5-6 min per policy, start and noise level; finished files are skipped
SPOT_VSLAM_HL_LSTM=1 SPOT_VSLAM_LOW_LEVEL_CKPT=policies/walls_soft_mirror_turn/model.pth \
  uv run --no-sync python scripts/analysis/eval_checkpoints.py --policy A43e6900=<.pth> --starts 1 2 --noise 0 5 \
  --out output/checkpoints_ab
uv run --no-sync python scripts/analysis/checkpoint_summary.py --from_csv   # without the flag: from the raw output/ files
uv run --no-sync --with imageio-ffmpeg python scripts/analysis/checkpoint_videos.py   # collects recordings in videos/checkpoints/
```

Figures of the paper (PDF and EPS in `paper/figures/`, captions in its README), no simulation:

```bash
uv run --no-sync python scripts/analysis/paper_figures.py                     # 1-3
uv run --no-sync python scripts/analysis/checkpoint_summary.py                # 4, 6 (6 needs the raw output/ files)
uv run --no-sync python scripts/analysis/slam_error_analysis.py --from_csv    # 5
```

## Folders

| Folder | What |
| --- | --- |
| `rl_games/` | train / play any task with rl_games (low level, navigation) |
| `high_level/` | SB3 high level on a frozen low level (the paper checkpoint) |
| `slam/` | ORB-SLAM3 / Nav2 test loops on `Spot-test180-v0` (`test_rotate_180.py`: ORB-SLAM3 stress test, 2 full spins then a straight line, SLAM vs GT), cuVSLAM checks |
| `tools/` | tables and plots |
| `analysis/` | analysis of finished evaluation runs |
| `legacy/` | old scripts, not part of the pipeline (see its README) |
