# Spot Visual SLAM (Isaac Lab 3.0)

[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0-silver.svg)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/)
[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-green.svg)](https://docs.ros.org/en/jazzy/)

**Spot Visual SLAM** studies what happens to a learned quadruped navigation policy when the robot's pose comes from a
visual SLAM system instead of the simulator. It runs on the Boston Dynamics Spot in [Isaac Lab](https://isaac-sim.github.io/IsaacLab)
3.0. It uses the draft *System-Level Performance Analysis of Visual SLAM and Reinforcement Learning Integration for
Quadruped Navigation* (Li & Jeong, not yet published, `references/main.pdf`) as a reference.

The system has two policies and one pose source:

```
goal (known exactly)        depth image 80x60
        |                    |            |
        v     5 sectors      v            v
 high-level policy  <--------+     low-level policy  -->  12 joint targets  -->  Spot
   (14 inputs, LSTM)      --(vx, wz)-->  (353-dim obs, frozen)
        ^
        |  pose x, y, yaw
 pose source:  ground truth  |  cuVSLAM (in process)  |  ORB-SLAM3 (ROS 2)
```

## Key Features

- **Two-level navigation.** A frozen low-level locomotion policy (walks at a commanded velocity, sees depth ahead) under
  a recurrent (LSTM) high-level policy that reaches a goal in random layouts of mazes and warehouses.
- **Three pose sources, one policy.** Ground truth, cuVSLAM stereo (one tracker per environment, so training runs with
  SLAM in the loop), and ORB-SLAM3 RGB-D or stereo over ROS 2. The pose is the only observation that is swapped.
- **Paper evaluation protocol.** `scripts/tools/eval_nav_protocol.py` runs Table 9 (3000 steps, collisions counted,
  success = goal radius), with random starts and SLAM pose error against ground truth. The current LSTM policies are checked
  with `scripts/tools/run_eval_set.sh` instead.
- **Procedural training worlds.** Random mazes and warehouses (rack rows and aisles), built from terrain tiles.

## Getting Started

### Installation

1. Install Isaac Lab 3.0 (this machine: `~/IsaacLab`) and the Isaac Sim asset pack (`ISAACSIM_ASSET_ROOT`).
2. Install this package: `uv sync` (or `~/IsaacLab/isaaclab.sh -p -m pip install -e source/spot_vslam`).
3. For ORB-SLAM3 and Nav2 only: `source /opt/ros/jazzy/setup.bash` and build the ORB-SLAM3 ROS 2 nodes in `source/spot_vslam/ros2` (see `scripts/README.md`).
   cuVSLAM and ground truth need no ROS 2.

### Run

Every high-level run needs the frozen low level, and the current (LSTM) policies need `SPOT_VSLAM_HL_LSTM=1`:

```bash
export SPOT_VSLAM_LOW_LEVEL_CKPT=policies/walls_soft_mirror_turn/model.pth
export SPOT_VSLAM_HL_LSTM=1

# Watch the current high level in a window (ground-truth pose, small maze)
uv run --no-sync python scripts/rl_games/play.py --task Spot-Nav-SmallMaze-GT-Depth-Play-v0 --cameras \
  --checkpoint policies/nav_lstm_ep7400/model.pth --viz kit

# The 23-run check on the small maze and the warehouse (about 40 min)
CKPT=policies/nav_lstm_ep7400/model.pth POSE=GT bash scripts/tools/run_eval_set.sh
```

Isaac Lab 3.0 runs headless by default; add `--viz kit` for a window and pass `--cameras` to `train.py`. Only one Isaac
Sim fits on a 15 GB machine at a time. Commands for play, evaluation and SLAM tests are in
[`scripts/RUN_COMMANDS.txt`](scripts/RUN_COMMANDS.txt), for training in
[`scripts/TRAIN_COMMANDS.txt`](scripts/TRAIN_COMMANDS.txt); more in [`scripts/README.md`](scripts/README.md).

### Documentation

| File | Content |
| --- | --- |
| [`docs/SYSTEM.md`](docs/SYSTEM.md) | System diagram, each policy's inputs and outputs |
| [`docs/README.md`](docs/README.md) | Index of all docs, and the words used in them |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | What is still open |
| [`docs/HISTORY.md`](docs/HISTORY.md) | What was done, by topic |
| [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md) | Why each choice was made, and what is only a guess |
| [`docs/EVAL_RESULTS.md`](docs/EVAL_RESULTS.md) | All evaluation results, newest first |
| [`docs/PAPER_OUTLINE.md`](docs/PAPER_OUTLINE.md) | Paper outline: claims, experiments, configuration, limits |
| [`docs/low_level_reward.md`](docs/low_level_reward.md) | Low-level reward, PPO settings, gait fixes (mirror loss) |
| [`docs/cuvslam.md`](docs/cuvslam.md) | cuVSLAM setup, frames, accuracy against ground truth |
| [`references/README.md`](references/README.md) | Paper settings and where they live in the code |
| [`policies/README.md`](policies/README.md) | Trained checkpoints, source runs, SHA-256 |

## Tasks

| Task ID | What |
| --- | --- |
| `Spot-Paper-v0`, `Spot-Paper-Walls{,Soft,SoftMirror,SoftMirrorTurn}-v0` | Low level (353-dim obs); the one used is `WallsSoftMirrorTurn` |
| `Spot-Nav-WarehouseMaze-Depth-v0` | **Current high level**, condition A: ground-truth pose (14 inputs) |
| `Spot-Nav-WarehouseMaze-cuVSLAM-Depth-v0` | Condition B: cuVSLAM pose in training (14 inputs) |
| `Spot-Nav-{SmallMaze,Warehouse}-{GT,cuVSLAM}-Depth-Play-v0` | Evaluation of A and B |
| `Spot-Nav-HallRacks-v0`, `-cuVSLAM-v0` | Oct 2026 study: MLP high level, A / B |
| `Spot-Nav-Map{A,B}-GT-Play-v0` / `-cuVSLAM-Play-v0` / `-Play-v0` / `-Stereo-Play-v0` | Paper maps A and B with GT, cuVSLAM, ORB-SLAM3 RGB-D, ORB-SLAM3 stereo (9-dim policies) |
| `Spot-Nav-Maze-v0`, `Spot-Nav-Hall-v0` | Earlier high-level training worlds |
| `Spot-Paper-high-level-*` | The SB3 high level |
| `Spot-test180-v0` | SLAM test env |

Task ids of trained policies never change. Config files are under `source/spot_vslam/spot_vslam/tasks/`.

## Results so far

**Current study (Nov 2026):** LSTM high level, warehouse + maze worlds, 23-run evaluation; two training seeds since Dec 2026 (last table).

| Policy (pose in the evaluation) | Best checkpoint | Range over checkpoints |
| --- | --- | --- |
| A: GT pose in training (true pose) | 19/23 | 6-19 (8 checkpoints) |
| B: cuVSLAM pose in training (cuVSLAM) | 15/23 | 7-15 (6 checkpoints) |

The two rows use different pose sources, so they do **not** compare A with B. Same pose source (cuVSLAM), 15 runs,
2026-11-30:

| Policy | No noise | Camera noise 5 | Camera noise 15 |
| --- | --- | --- | --- |
| A: GT pose in training | 11/15 | 3/15 | 6/15 |
| B: cuVSLAM pose in training | 10/15 | 10/15 | 4/15 |

Mixed: B is ahead only at noise 5 (22 vs 11 of 45 over three noise sequences, mostly from one maze). One training
seed and five worlds. On 20 new worlds: no noise A 13/20, B 14/20; noise 5 A 8/20, B 10/20 (no clear difference).
The 15 runs are repeats of one start per world (a seeding bug, fixed 2026-12-23).

Two training seeds, the same 20 new worlds, three starts per world (2026-12-23), success of 60:

| Policy | No noise, seed 42 | No noise, seed 43 | Noise 5, seed 42 | Noise 5, seed 43 |
| --- | --- | --- | --- | --- |
| A: GT pose in training | 38 | 19 | 30 | 16 |
| B: cuVSLAM pose in training | 43 | 46 | 28 | 27 |

Without noise B did better with both seeds (clearly only with seed 43); with noise there is no consistent difference.
This is an observation from two training runs per condition, not a general rule.
Details in `docs/EVAL_RESULTS.md`.

**Earlier study (Oct 2026):** MLP high level on halls with racks, paper maps A and B, cuVSLAM pose, random starts,
1300 extra epochs from `nav_hall_racks`. B has two training seeds, A has one.

| Policy | Map A | Map B |
| --- | --- | --- |
| A: GT pose in training (control, seed 2) | 20/24 | 19/24 (79 %) |
| B: cuVSLAM pose | 54/56 | 9/56 (28 % and 0 % per seed) |

Training with the SLAM pose did worse than training with the true pose on Map B. Full tables and caveats:
[`docs/EVAL_RESULTS.md`](docs/EVAL_RESULTS.md).

![Map B trajectories](docs/img/mapB_racks_policy_trajectories.png)

## Repository layout

```
docs/              system, roadmap, design decisions, paper outline, measurements
scripts/           rl_games/ (train, play), tools/ (evaluation, analysis), slam/ (SLAM tests), high_level/ (SB3), legacy/
policies/          final checkpoints with their yaml and SHA-256
references/        the paper, its bibliography, paper-vs-code notes
output/ logs/      git-ignored run outputs and training logs
source/spot_vslam/
  ros2/            ORB-SLAM3 RGB-D and stereo wrappers (C++), launch/ for Nav2
  spot_vslam/
    assets/        USD paths, Spot config, paper maps
    envs/          ManagerBasedRLEnv with optional ROS 2 / ORB-SLAM3 / cuVSLAM managers
    slam/          Ros2Manager, OrbSlamSubscriberManager, CuVslamManager, DenseMapManager (TSDF)
    tasks/         locomotion/, navigation/, slam_test/  (<task>_env_cfg.py, mdp/, config/spot/)
    legacy/        SB3 high-level wrappers
```

## Troubleshooting

- **cuVSLAM loses the pose** in plain grey worlds: the training worlds of condition B use a marble tile
  texture for that reason (median pose error 8.8 m without, 0.23 m with).
- **Depth-only camera blacks out RGB** in Isaac Lab 3.0: give the policy camera an RGB data type when an RGB camera is
  in the scene.
- **Out of memory** with 16 cuVSLAM envs on a 15 GB machine: use `--num_envs 8` for evaluation and close other apps.
- **`events = None` or `rewards = None`** on an env config crashes `sim.reset()`: use an empty configclass.
- More notes: `CLAUDE.md` ("Isaac Lab 3.0 migration notes") and `docs/ROADMAP.md`.

## Development

```bash
uvx ruff check source scripts
pre-commit run --all-files
```

There is no test suite. Verification means loading the task configs and running a short headless episode.

## License

No license file has been added to this repository yet. Isaac Lab is released under the BSD-3 license, and full-featured
workflows (PhysX, RTX rendering, ROS) require [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html),
which has its own license terms.

## Citation

This work builds on the paper below and on Isaac Lab:

```
@article{li2026systemlevel,
  author  = {You-Hao Li and Jaesik Jeong},
  title   = {System-Level Performance Analysis of Visual {SLAM} and Reinforcement Learning Integration for Quadruped Navigation},
  journal = {International Journal of Control, Automation, and Systems},
  year    = {2026}
}

@article{mittal2025isaaclab,
  title   = {Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning},
  author  = {Mayank Mittal and others},
  journal = {arXiv preprint arXiv:2511.04831},
  year    = {2025}
}
```

## Acknowledgement

The original author code of the paper (github.com/BernieMHao/slam_project) has no USD files; the robot is the stock
Isaac Sim Spot and the maps come from the Isaac Sim `Simple_Warehouse` assets. The mirror loss follows Mittal et al.,
*Symmetry Considerations for Learning Task Symmetric Robot Policies* (ICRA 2024). SLAM comes from
[ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) and NVIDIA cuVSLAM.
