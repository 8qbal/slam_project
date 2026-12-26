# Paper outline

The plan for our paper, section by section. The LaTeX is in [`../paper/`](../paper/README.md), one file per section. "Reference" = the draft by
Li & Jeong (`references/main.pdf`, not yet published).

**A** = high level trained with the ground-truth (GT) pose, **B** = trained with the cuVSLAM pose; A42, B43, ... = with the training seed.

## The paper in short

**Working title:** *Does training with visual SLAM in the loop help quadruped navigation?*

**Type of paper:** a comparison study, not a new system. Two training seeds per condition, so the result is reported as an observation.

**Question:** should a navigation policy be trained with the pose of the SLAM system it will use later, or is the true pose from the
simulator good enough?

**Answer:** in our tests neither is consistently better. The result depends on the training seed and strongly on the checkpoint, so a comparison
with one checkpoint per policy can mislead.

**Contributions**

1. A controlled comparison of A and B on a legged robot: both trained from scratch with the same low level, task, reward and training budget, and
   both tested with the cuVSLAM pose on 20 unseen worlds, with and without camera noise, two training seeds.
2. Evidence that the checkpoint matters as much as the training pose, with one failure traced to its cause.
3. Supporting: a two-level system for Spot in Isaac Lab with one cuVSLAM stereo tracker per training environment.

The low level (no limp, turns in place) is part of the method, not a contribution.

**What we do not claim:** that we are the first to train with SLAM in the loop or to compare the true pose with a SLAM pose (section 2), that B is better than A, that B copes better with SLAM drift, or anything about a real robot.

## Sections

### 1. Introduction

- Navigation policies are often trained with a perfect position. On a robot the position comes from visual SLAM, which drifts.
- Training with SLAM in the loop looks like the natural fix, but it is slower and it was not clear to us that it helps.
- Question, answer and contributions as above.
- Earlier work did this on wheeled or virtual agents, and some of it reports a benefit (section 2). We did not find it for a legged robot, nor with cuVSLAM
  inside RL training. Write "to our knowledge": the search was limited.

### 2. Related work

- Learned legged locomotion; symmetry in locomotion RL.
- Navigation on top of a frozen low level; recurrent navigation policies.
- Visual SLAM, and navigation that uses SLAM.
- Variance between seeds and checkpoints in deep RL.

Closest earlier work (searched 2026-12-25):

| Paper | Pose during training | Reported result | Read |
| --- | --- | --- | --- |
| McGhan et al. 2024 (TAROS), Habitat | trained policy fine-tuned on ORB-SLAM2 | success 0.71 to 0.85 | search excerpts |
| Gao et al. 2025, wheeled robot, iGibson | true pose vs ORB-SLAM2 RGB-D, plus a reward for good localisation | 61 % vs 33 %; their method 49 % | abstract, search excerpts |
| Lin et al. 2021 (TAROS), 2D simulation | particle filter, penalty when localisation fails | about 0.8 | full text |
| Arce Llobera et al. 2026, wheeled robots, Isaac Lab | LiDAR SLAM on the GPU, 750 robots in parallel, for exploration | shorter training | parts |
| Zhao et al. 2021, Habitat | true-pose policy fine-tuned with visual odometry | 69.8 to 71.7 % | parts |
| Datta et al. 2020, Habitat | policy re-trained with learned odometry, noisy motion | success 5.8 to 6.0 % | parts |

- McGhan et al. is closest to our question and reports a clear benefit; discuss why we see no consistent one (section 9).
- **Still to do:** read McGhan et al. (doi 10.1007/978-3-031-72059-8_8) and Gao et al. (doi 10.1049/csy2.70018) in full before quoting numbers: how many seeds
  and checkpoints, and was Gao's true-pose policy also tested with the SLAM pose?

### 3. System

- Isaac Lab 3.0, Spot, depth camera for the policies, stereo pair for cuVSLAM.
- Rates: physics 500 Hz, low level 25 Hz, high level 12.5 Hz.
- The pose is the only input that differs between A and B. Base velocity comes from the simulator in both.
- Source: `SYSTEM.md`.

### 4. Low-level locomotion

Short: it is the base, not the main question.

- Observation (353), action (12 joint targets), network, Isaac Lab Spot reward plus a wall term, wall terrain, soft contact costs.
- Limp: the gait reward accepts a 75 / 25 split between the diagonals. A mirror loss gives 49-54 % per foot with the same reward.
- Turning in place: 20 % turn-in-place commands raise it from 0.13 / -0.06 to 0.60 / -0.30 rad/s at commands +-0.4.
- One training seed; small turns (0.2) stay weak.
- Source: `low_level_reward.md`.

### 5. High-level navigation

- 14 inputs (pose and goal in the start frame, base velocity, 5 depth sectors), LSTM, forward speed and turn rate as output.
- Path-distance reward: only a new best distance is paid. Goal-distance curriculum.
- Training on random mazes and warehouses; the test worlds are never seen in training.
- Source: `DESIGN_DECISIONS.md`, settings below.

### 6. SLAM in the loop

- cuVSLAM stereo inside the simulator process, one tracker per environment, reset with the episode, loop closure on.
- The worlds need texture: in plain grey worlds the median pose error was 8.8 m, with a marble texture 0.23 m
  (measured in the training worlds of Oct 2026).
- Camera noise (Gaussian, 0-255 scale) on the images cuVSLAM gets, to make it drift in the test. Not used in training.
- Pose error = distance between the cuVSLAM and the true position, in the start frame.
- Source: `cuvslam.md`.

### 7. Experiments

- Four policies: A42, B42, A43, B43. All tested with the cuVSLAM pose.
- Worlds: 10 mazes and 10 warehouses, unseen. Success = goal reached within 900 steps (72 s).

| Test | Checkpoints | Starts | Noise | Runs |
| --- | --- | --- | --- | --- |
| Main test | one per policy (epoch 7400 for A42, 7500 for the others) | 3 | 0, 5 | 480 |
| Checkpoint test, planned after the main result | six per policy (6500-7500) | 2 | 0, 5 | 1920 |
| Turn test, a diagnosis with the GT pose | several | random, 20 warehouses | none | 64 per condition |

- Statistics: exact sign-flip test with the world as the unit, one test per seed and noise level, not corrected.
- Source: `EVAL_RESULTS.md` section 2, `CHECKPOINT_COMPARISON.md`.

### 8. Results

**8.1 A vs B, main test.** Success of 60:

| | No noise, seed 42 | No noise, seed 43 | Noise 5, seed 42 | Noise 5, seed 43 |
| --- | --- | --- | --- | --- |
| A | 38 | 19 | 30 | 16 |
| B | 43 | 46 | 28 | 27 |
| p | 0.44 | 0.007 | 0.88 | 0.21 |

Taken alone, this would suggest that B is better without noise.

**8.2 A vs B over six checkpoints.** Success of 240, range of the six checkpoints (of 40) in brackets:

| | No noise, seed 42 | No noise, seed 43 | Noise 5, seed 42 | Noise 5, seed 43 |
| --- | --- | --- | --- | --- |
| A | 137 (20-28) | 88 (9-23) | 112 (15-25) | 75 (6-20) |
| B | 124 (12-30) | 137 (15-29) | 102 (12-28) | 93 (9-19) |
| p | 0.51 | 0.002 | 0.72 | 0.29 |

No consistent winner. At epoch 6700 A is ahead in all four comparisons, at 7300 and 7500 B is. B is ahead in the mazes in all four, but this split was
not planned as a test.

**8.3 SLAM error and success.** Over the entire episode failed runs have a larger error; over the first 100 steps there is no clear difference. So the
early error does not predict failure, and the entire-episode difference may come from the longer failed runs.

**8.4 Why one policy fails in the warehouse.** A43 reaches the goal in 2 of 60 warehouse runs, also with little SLAM error. It lost the last left turn into the
goal aisle: 31 of 32 at epoch 6900, 0 of 32 at epoch 7500 (GT pose). The training reward hardly changed.

**8.5 B trained with camera noise.** One run, one seed: 11 of 20 without noise and 4 of 20 with noise 5, below A and B. One paragraph, no general claim.

Source: `EVAL_RESULTS.md`, `CHECKPOINT_COMPARISON.md`, `SLAM_ERROR_ANALYSIS.md`.

### 9. Discussion and limitations

- Why B is not clearly better: cuVSLAM hardly drifts in the training worlds, so B sees almost the true pose. Likely, not tested.
- McGhan et al. report a benefit from fine-tuning with the SLAM pose. Differences to discuss: robot, SLAM system, fine-tuning instead of training from
  scratch, and how much the SLAM drifts in training.
- Advice: report several checkpoints and seeds; the training reward does not show that a skill is lost.
- Limits: see the list below.

### 10. Conclusion

- The answer to the question, and what would settle it: more training seeds, drift during training, a real robot.

## Figures and tables

| Item | Content | Status |
| --- | --- | --- |
| Fig. 1 | System: two policies, pose source, cuVSLAM in training | ready: `paper/figures/system.pdf` |
| Fig. 2 | Example maze and warehouse from above | ready: `paper/figures/worlds.pdf` |
| Fig. 3 | Foot contacts before and after the mirror loss | ready: `paper/figures/foot_contacts.pdf` |
| Fig. 4 | Success by checkpoint, A vs B | ready: `paper/figures/success_by_checkpoint.pdf` |
| Fig. 5 | SLAM error of successful and failed runs | ready: `paper/figures/error_success_vs_failed.pdf` |
| Fig. 6 | Tracks of A43 over the checkpoints: the lost turn | ready: `paper/figures/tracks_warehouse_A43.pdf` |
| Tab. 1 | Training settings, A and B | numbers below |
| Tab. 2 | Low level: duty per foot, turn rate, before / after | numbers in `low_level_reward.md` |
| Tab. 3 | Main test (8.1) | ready |
| Tab. 4 | Checkpoint test (8.2) | ready |

Every figure is there as PDF (for LaTeX) and EPS (for submission); captions and scripts: `paper/figures/README.md`.

## Limits to state in the paper

- Simulation only.
- Two training seeds per condition: an observation, not a general rule.
- A42 uses a picked checkpoint (epoch 7400) in the main test. For seed 43 the checkpoint was fixed before training.
- Checkpoints of one run are not independent, so six checkpoints do not replace more seeds.
- The starts are the same offsets in all 20 worlds.
- The drift in the test comes from synthetic image noise.
- The base velocity comes from the simulator, so a policy with memory could partly make up for a wrong SLAM pose.
- One training seed for the low level.
- A trains with 0.01 noise on the true pose, B without added noise. The seed-42 run of A was set to 10000 epochs, the others to 7500; the
  learning rate is constant, so this only sets where training stops.

## Not in the paper

| What | Why |
| --- | --- |
| Maps A and B, and the claim that training on one map memorizes the route | Old high level (Oct 2026), obsolete (`EVAL_ARCHIVE.md`) |
| cuVSLAM vs ORB-SLAM3 | The project uses cuVSLAM; only one drive per map was compared |
| System load (FPS, CPU, RAM) | Measured with old policies only |
| Tracking-quality inputs (condition C) | Dropped on 2026-11-30 |

## Settings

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
| Commands | vx 0-1 m/s, wz +-0.4 rad/s, 10 % standing, 20 % turn in place (\|wz\| 0.1-0.4) | `mdp/commands.py` |
| Terrain | 5 x 5 tiles of 8 m: flat, rough, obstacles, wall tiles, terrain-level curriculum | `paper_env_cfg.py` |
| Training budget | WallsSoft 14000 epochs, Mirror to 21000, MirrorTurn to 24000 (fine-tuned in steps) | `policies/README.md` |

### High level (`Spot-Nav-WarehouseMaze-*`)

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
| Evaluation | 20 unseen worlds (small maze and warehouse, seeds 11-20) x 3 starts, 900 steps, camera noise 0 and 5; also six checkpoints per policy x 2 starts | `scripts/tools/eval_new_worlds.sh`, `scripts/analysis/eval_checkpoints.py` |

## What is left to do

1. Related work: read McGhan et al. and Gao et al. in full (section 2).
2. Write, easiest first: 7 and 8, then 3-6, then 9, 1, 2, 10 and the abstract.
3. Fill in authors, affiliation and keywords in `paper/main.tex`.

No new training or simulation runs are needed for this plan. The paper stays with two training seeds (decided 2026-12-25).
