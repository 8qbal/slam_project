# Paper outline (draft)

Working draft of our paper. All measured numbers with their tables are in [`EVAL_RESULTS.md`](EVAL_RESULTS.md); the reasons
behind each choice are in `DESIGN_DECISIONS.md`; the plan and open work are in `ROADMAP.md`. "Reference" means the
draft by Li & Jeong (`references/main.pdf`, not yet published). **TBD** = not measured yet.

## Working title

*Hierarchical reinforcement learning for quadruped navigation with visual SLAM*

## Pitch

Navigation policies are often trained with perfect position, but on a robot the position comes from visual SLAM, which
can drift or fail. We study this on Spot in Isaac Lab with two policies: a frozen low level that walks and a high level
that navigates. We (1) rebuild the low level so it walks symmetrically and turns in place, (2) give the high level depth
input and memory (LSTM) and train it on random mazes and warehouses, (3) run cuVSLAM during training, one tracker per
environment, and (4) compare a high level trained with the true pose (A) with one trained with the cuVSLAM pose (B),
both evaluated with the cuVSLAM pose.

## Main result so far

Success of 60 runs (20 unseen worlds x 3 starts), cuVSLAM pose in the evaluation:

| Policy | No noise, seed 42 | No noise, seed 43 | Camera noise 5, seed 42 | Camera noise 5, seed 43 |
| --- | --- | --- | --- | --- |
| A: trained with the true pose | 38 | 19 | 30 | 16 |
| B: trained with the cuVSLAM pose | 43 | 46 | 28 | 27 |

At these checkpoints B did better without noise with both training seeds, clearly only with seed 43 (p = 0.007; seed 42: p = 0.44).
With noise there is no consistent difference.

Over six checkpoints per policy (240 runs each), A vs B is 137 vs 124 (seed 42) and 88 vs 137 (seed 43) without noise, 112 vs 102 and
75 vs 93 at noise 5. So neither training pose is consistently better, and the result depends strongly on the checkpoint
([`CHECKPOINT_COMPARISON.md`](CHECKPOINT_COMPARISON.md)). This is an observation from two training runs per condition, not a general rule.
Details: [`EVAL_RESULTS.md`, section 1](EVAL_RESULTS.md#1-main-result-a-vs-b-two-training-seeds-three-starts-2026-12-23).

## Claims and status

| # | Claim | Evidence | Status |
| --- | --- | --- | --- |
| C1 | The Isaac Lab Spot reward functions and PPO settings make the reference's low level walk; its literal Eqs. 2-6 make it trot in place | `low_level_reward.md` (measurements table) | done |
| C2 | A reward that matches air and contact times only per foot pair can be satisfied by a limp (75 / 25 diagonal duty). A left-right mirror loss removes it (each foot down 49-54 %) without changing the reward | `low_level_reward.md`, "Limp" | done, one seed |
| C3 | Turning in place is rarely commanded in the standard command ranges; 20 % turn-in-place commands fix it (wz 0.60 / -0.30 at +-0.4 in place) | same, `MirrorTurn` table | done, small turns still weak |
| C4 | A high level trained on one fixed map memorizes its route (100 % on Map A, 0 % on Map B). Training on random worlds transfers: with racks, 94 % on Map A and 62 % on Map B (random start, GT pose) | `EVAL_RESULTS.md` section 6, E5 | done for the Oct setup; Map B fails from the fixed start (0 of 5). The current high level is not yet run on Maps A / B |
| C5 | cuVSLAM stereo drifts less than ORB-SLAM3 stereo on the same drive (mean error Map A 0.47 vs 1.6 m, Map B 0.19 vs 2.2-2.6 m) | `EVAL_2026-10-26.md` section 6, `cuvslam.md` | one drive per map |
| C6 | A high level trained with the SLAM pose (B) navigates better under SLAM than one trained with the true pose (A) | `EVAL_RESULTS.md` sections 1-6, `CHECKPOINT_COMPARISON.md` | **not shown as a general claim**: see the main result above. The Oct study (MLP, Map B) pointed the other way: B 16 % (2 seeds), A 79 % (1 seed) |

C1-C3 are low-level engineering results and can stand as one section or a short paper of their own. C6 is the main
question. It needs a high level that reaches the goal with the true pose (C4) and one cuVSLAM tracker per training env
(works with 16 envs, 55 env-steps/s, 6.5 of 7.6 GiB GPU; `cuvslam.md`).

## Section skeleton

1. **Introduction.** Disaster-site navigation with a legged robot; why visual SLAM and RL are combined; what the
   reference draft left open (limited training variety, GT pose in training, Map C failure); our contributions
   C1-C6.
2. **Related work.** Learned legged locomotion (see `references.bib`), symmetry in locomotion RL (Mittal et
   al., ICRA 2024: mirror loss), hierarchical navigation on a frozen low level, visual SLAM (ORB-SLAM3, cuVSLAM),
   navigation with SLAM in the loop. Bibliography starts from `references/references.bib`.
3. **System.** Isaac Lab 3.0, Spot, cameras (depth for the low level, RGB-D / stereo for SLAM), ROS 2 bridge for
   ORB-SLAM3, in-process cuVSLAM, one diagram (`docs/SYSTEM.md`). Rates: physics 500 Hz, low level 25 Hz, high
   level 12.5 Hz.
4. **Low-level locomotion.**
   1. Observation (353 dims), action, network.
   2. Reward: reference Table 3 weights on Isaac Lab functions, Eq. 5 wall term (our own); why the literal equations fail.
   3. Training terrain: flat + rough, obstacles, walls; soft contact costs.
   4. Gait symmetry: the limp, why the gait reward misses it, the mirror loss.
   5. Turning in place: command distribution.
5. **High-level navigation.** Observation (pose and goal in the start frame, depth sectors; Table 5 extended), LSTM,
   action and smoothing (Eq. 7), path-distance reward (ours), goal-distance curriculum, training on random mazes and
   warehouses, why not on the evaluation maps.
6. **SLAM in the loop.** ORB-SLAM3 RGB-D and stereo (ROS 2), cuVSLAM stereo (in-process), reset between episodes,
   pose-error measurement (evo), camera noise.
7. **Experiments.** Setup (maps, start / goal, protocol of Table 9, hardware), E1-E6 below.
8. **Results.** One subsection per experiment, tables and figures below.
9. **Discussion and limitations.** Simulation only, few training seeds (one per low level, two for A and B), the reference's Map C
   and training maze are lost, small number of trials, GT pose in training for condition A, base velocity
   taken from the simulator in both conditions, cuVSLAM and ORB-SLAM3 differ in more
   than the algorithm (inputs, loop closure, transport).
10. **Conclusion and future work.**

## Experiments

| # | Experiment | Fixed | Varied | Metrics | Status |
| --- | --- | --- | --- | --- | --- |
| E1 | Low level: reward | terrain, obs, PPO | literal Eqs. 2-6 / Isaac Lab functions | tracking error, gait pattern, falls | done |
| E2 | Low level: terrain | reward, PPO | reference / rough / obstacles / walls | speed error, turn, wall contact, resets | done (walls chosen) |
| E3 | Low level: symmetry and turning | walls terrain | plain / diagonal penalty / foot-duty penalty / mirror loss / + turn commands | foot duty, swing time, wz at vx 0 and 0.5 | done, one seed each |
| E4 | cuVSLAM vs ORB-SLAM3 | drive, cameras | SLAM system | APE (evo), tracking loss, delay, CPU / GPU | done: one drive per map, no more planned |
| E5 | High level: training worlds | low level, PPO, reward | fixed Map A / random mazes / + halls / + racks | success, collisions, steps on Maps A and B | done (Oct setup) |
| E6 | High level: pose source in training (A / B) | low level, task, reward, budget | GT / cuVSLAM | success, SLAM pose error | done: two training seeds, 20 worlds, three starts, camera noise 0 and 5 |
| E7 | System load (reference Tables 7-8) | | RL / + VSLAM / + TSDF | FPS, CPU, RAM, disk | script exists, **rerun with new policies TBD** |

## Configuration summary

### Low level (`Spot-Paper-WallsSoftMirrorTurn-v0`, `policies/walls_soft_mirror_turn/`)

| Item | Value | Source |
| --- | --- | --- |
| Sim dt / decimation / control rate | 0.002 s / 20 / 25 Hz | reference Table 1 |
| Observation | 353 = lin vel 3, ang vel 3, gravity 3, joint pos 12, joint vel 12, last action 12, command 3, depth 15 x 20 = 300, depth stats 5 | reference Table 2 |
| Action | 12 joint position offsets, scale 0.2, no clipping | reference, Isaac Lab Spot |
| Network | actor / critic [512, 256, 128] ELU, separate | reference Table 4 |
| Reward | Table 3 weights on Isaac Lab Spot functions; Eq. 5 wall term ours; base-velocity sigma 0.25; contact costs instead of termination | `docs/low_level_reward.md` |
| PPO | rl_games a2c, lr 1e-3 adaptive (KL 0.01), horizon 24, 5 epochs, 4 minibatches, entropy 0.0025, 512 envs | Isaac Lab Spot settings |
| Mirror loss | coefficient 1.0 on action and value, signed-permutation mirror of the 353-dim obs | `spot_vslam/rl_games_mirror.py` |
| Commands | vx 0-1 m/s, wz +-0.4 rad/s, 10 % standing, 20 % turn in place (|wz| 0.1-0.4) | `mdp/commands.py` |
| Terrain | 5 x 5 tiles of 8 m: flat, rough, obstacles, wall tiles, terrain-level curriculum | `paper_env_cfg.py` |
| Training budget | WallsSoft 14000 epochs, Mirror to 21000, MirrorTurn to 24000 (fine-tuned in steps) | `policies/README.md` |

### High level, current (`Spot-Nav-WarehouseMaze-*`, Nov 2026)

| Item | Value | Source |
| --- | --- | --- |
| Rate, action | 12.5 Hz; vx 0-1 m/s, wz +-0.4 rad/s, EMA alpha 0.25 | reference Table 6, Eq. 7 |
| Observation | 14: 9 base, then 5 depth sectors. The base velocities come from the simulator in A and B | `mdp/observations.py` |
| Pose in training | A: ground truth + noise 0.01; B: cuVSLAM stereo, no added noise | `navigation_env_cfg.py` |
| Network | shared: [256, 128] ELU, LSTM 256 (layer norm), action and value heads | `rl_games_ppo_pathreward_lstm_cfg.yaml` |
| PPO | rl_games a2c, lr 3e-4 constant, horizon 128, sequence 32, minibatch 512, 4 epochs, entropy 0.002, bounds loss 0.05, initial std 0.37 | same file |
| Reward (ours) | +5 per metre of new best path distance, +10 success, -0.01 per step, -0.1 standing still, -0.05 action change, -0.3 body / leg contact, -5 fall | `RewardsPathCfg` |
| Episode end | goal, 800 steps, or a fall (bad orientation, base below 0.2 m); touching a wall does not end it | `TerminationsFallCfg` |
| Curriculum | goals 2-6 m growing to 6-18 m; up at 50 % success, down below 30 % (window 48) | `mdp/curriculums.py` |
| Worlds | 8 x 8 tiles of 22 x 24 m, half maze, half warehouse; 30 % of starts face a wall; half of warehouse episodes are aisle episodes; marble texture for cuVSLAM | `navigation_env_cfg.py` |
| Training | 16 envs (one epoch = 2048 samples), low level `walls_soft_mirror_turn` | run params |
| Evaluation | 20 unseen worlds (small maze and warehouse, seeds 11-20) x 3 starts, 900 steps, camera noise 0 and 5 | `scripts/tools/eval_new_worlds.sh` |

### High level, Oct 2026 setup (`Spot-Nav-Maze-v0`, `Hall`, `HallRacks`; MLP, 9 inputs)

| Item | Value | Source |
| --- | --- | --- |
| Rate | 12.5 Hz (decimation 2 on the 25 Hz low level), EMA alpha 0.25 | reference Table 6, Eq. 7 |
| Observation (9) | pose x, y, yaw in the start frame; goal dx, dy; goal heading error; base vx, vy; base wz | reference Table 5 |
| Action (2) | vx 0-1 m/s, wz +-0.4 rad/s (policy output in [-1, 1], scaled) | reference Table 6 |
| Reward (ours) | +5 per metre towards the goal, +10 on success, -0.01 per step, -5 on body / leg contact | `navigation_env_cfg.py` |
| PPO | rl_games a2c, lr 3e-4 constant, 16 envs x horizon 64 = 1024 per update, batch 128, 4 epochs, gamma 0.99, GAE 0.95, clip 0.2, entropy 0.01, [256, 128] ELU, no input normalization | reference Table 6 mapped from SB3 |
| Episode | 400 high-level steps in training (32 s), 3000 in evaluation | reference Tables 6, 9 |
| Training pose | ground truth + Gaussian noise 0.01 (condition A) | reference (trained without SLAM) |
| Training world | Map A or B (fixed start, goal), or random mazes | `Spot-Nav-Maze-v0` |
| Maze | 64 tiles of 21 x 21 m, 7 x 7 cells, random spanning tree + 30 % extra openings, walls 2.5 m high, start and heading random, goal 6-14 m away, goal radius 1 m | `tasks/navigation/mdp/maze.py` |
| Budget | 490 epochs = 500k steps (reference); runs here continued to 2000 epochs | `policies/README.md` |

### SLAM and evaluation

| Item | Value |
| --- | --- |
| ORB-SLAM3 | RGB-D (`-Play`), stereo (`-Stereo-Play`), ROS 2 node, one robot |
| cuVSLAM | stereo, in-process, one `Tracker` per env, loop closure on (`-cuVSLAM-Play`) |
| Maps | A "Room": (-9, -10) -> (-4, 15.5), radius 1 m; B "Warehouse": (-9, 17) -> (7, 0), radius 2 m; C lost |
| Start | map start facing the goal, no push (evaluation) |
| Pose error | evo APE against ground truth |

## Figures and tables to make

| Item | Content | Data |
| --- | --- | --- |
| Fig. 1 | System diagram: two policies, SLAM, ROS 2 / in-process paths | `docs/SYSTEM.md` |
| Fig. 2 | Foot contact timelines: limp vs mirror-loss gait | `scripts/tools/gait_check.py`, `jitter2.py` style plot |
| Fig. 3 | Training mazes (6 of 64) with start / goal; Map A and B top views | `output/maze_examples.png` |
| Fig. 4 | Training curves: success rate vs epoch, maze vs fixed map | rl_games summaries |
| Fig. 5 | Trajectories on Map A and B per policy, GT vs SLAM | run logs |
| Fig. 6 | Pose error over time, ORB-SLAM3 vs cuVSLAM | evo |
| Tab. 1 | Low-level reward: literal vs Isaac Lab | `docs/low_level_reward.md` |
| Tab. 2 | Gait symmetry: duty per foot and turn rates for each policy | same |
| Tab. 3 | High-level training worlds (E5): success, collisions, steps | `EVAL_RESULTS.md` section 6 |
| Tab. 4 | A / B comparison (E6) | `EVAL_RESULTS.md` section 1, `CHECKPOINT_COMPARISON.md` |
| Tab. 5 | System load (E7) | script exists |

## Limits to state in the paper

- Simulation only.
- A vs B: two training runs per condition, and A depends strongly on the training seed (38 vs 19 of 60 without noise).
  The A of seed 42 is a picked checkpoint (epoch 7400); the other three are epoch 7500, for seed 43 fixed in advance.
- Success changes strongly between checkpoints of one run (up to 13 of 20 in the warehouses within 200 epochs): report the mean and range
  over checkpoints.
- The three starts are the same three offsets in all 20 worlds.
- cuVSLAM hardly drifts in the training worlds without added noise, so the drift in the tests comes from synthetic image
  noise.
- The high level reads its base velocity from the simulator, so a policy with memory could partly make up for a wrong
  SLAM pose.
- One training seed per low-level policy: small differences between low-level variants are not claims.
- The reference's Map C and high-level training maze are lost, so there is no test on them. The high-level reward and
  the training worlds are ours; the reference gives neither.
- cuVSLAM and ORB-SLAM3 are compared on one drive per map only. A and B were trained and tested with cuVSLAM, not ORB-SLAM3.

## Still open

- E7: rerun with the current policies.
- The current high level (LSTM) on Maps A and B.
- A third training seed for A and B, only if the paper needs more than an observation.
- Write up; fill the TBD cells.
