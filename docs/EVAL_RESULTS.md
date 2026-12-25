# Evaluation results

Results of the current high level (LSTM). Older tests: [`EVAL_ARCHIVE.md`](EVAL_ARCHIVE.md).

| Name | Meaning |
| --- | --- |
| **A** | High-level policy trained with the ground-truth (GT) pose: the robot's true position from the simulator |
| **B** | High-level policy trained with the cuVSLAM pose: the position estimated from the cameras |
| **42, 43** | Training seed: the random number a training run starts from. Same setup, separate training run |
| **A42, A43, B42, B43** | Policy + training seed. A43 = trained with the GT pose, seed 43 |
| **Noise 0 / 5** | Without / with Gaussian noise (0-255 scale) on the camera images cuVSLAM gets, to make it drift |

Every number comes from a run in this repo; raw logs are in `output/` (git-ignored). Low-level results are in
`docs/low_level_reward.md`, SLAM-only results in `docs/cuvslam.md`, ORB-SLAM3 results for A / B in `docs/EVAL_2026-10-26.md`.

| Section | What | Date |
| --- | --- | --- |
| [1. Main result](#1-main-result-a-vs-b-two-training-seeds-three-starts-2026-12-23) | A vs B, two training seeds, 20 worlds, three starts | 2026-12-23 |
| [Additional questions](#additional-questions-2026-12-24) | SLAM error vs success, why A43 fails in the warehouse | 2026-12-24 |
| [Limit: the checkpoint](#limit-the-result-depends-on-the-checkpoint) | Six checkpoints per policy: no consistent winner | 2026-12-25 |
| [2. How it was tested](#2-how-it-was-tested) | Policies, protocol, rules set before the runs, seeding bug | Dec 2026 |
| [3. Steps that led to it](#3-steps-that-led-to-the-main-result) | Second training seed, 20 new worlds with one start | Dec 2026 |
| [4. B trained with camera noise](#4-b-trained-with-camera-noise-5-2026-12-08) | Did not help | 2026-12-08 |

## Conclusion

- **No consistent winner between A and B.** Over six checkpoints per policy they are about even with seed 42, and B is ahead with seed 43
  (clearly only without noise).
- **The result depends strongly on the checkpoint**, so one checkpoint per policy is not enough to compare them.
- With two training seeds per condition this is an observation, not a general rule.

## 1. Main result: A vs B, two training seeds, three starts (2026-12-23)

Four policies (A and B, training seeds 42 and 43), each tested with the cuVSLAM pose in the same 20 unseen worlds (10 mazes,
10 warehouses) from the same three starts: 60 runs per policy and noise level. Success = the goal is reached within 900 steps.

Starts 2 and 3 are 320 new runs, all with a result, no retries. The start distance is equal for the four policies in each checked world (maze 11,
warehouses 11 and 15). Raw data (git-ignored): `output/new_worlds_start2/`, `output/new_worlds_start3/`; start 1 is
`output/new_worlds/` and `output/new_worlds_s43/`.

| Success, starts 1-3 | Seed 42: A | Seed 42: B | Seed 43: A | Seed 43: B |
| --- | --- | --- | --- | --- |
| No noise, maze (30) | 19 | 20 | 17 | 22 |
| No noise, warehouse (30) | 19 | 23 | 2 | 24 |
| **No noise, total of 60** | **38** | **43** | **19** | **46** |
| Noise 5, maze (30) | 12 | 19 | 16 | 15 |
| Noise 5, warehouse (30) | 18 | 9 | 0 | 12 |
| **Noise 5, total of 60** | **30** | **28** | **16** | **27** |

| Success of 20 per start (1 / 2 / 3) | Seed 42: A | Seed 42: B | Seed 43: A | Seed 43: B |
| --- | --- | --- | --- | --- |
| No noise | 13 / 12 / 13 | 14 / 14 / 15 | 6 / 7 / 6 | 16 / 15 / 15 |
| Noise 5 | 8 / 8 / 14 | 10 / 8 / 10 | 7 / 5 / 4 | 7 / 9 / 11 |

| A vs B (sign-flip test over 20 worlds) | Starts 1-3: B - A | p | Only new starts 2-3 (of 40): A vs B | p |
| --- | --- | --- | --- | --- |
| Seed 42, no noise | +5 | 0.44 | 25 vs 29 | 0.41 |
| Seed 42, noise 5 | -2 | 0.88 | 22 vs 18 | 0.47 |
| Seed 43, no noise | +27 | 0.007 | 13 vs 30 | 0.017 |
| Seed 43, noise 5 | +11 | 0.21 | 9 vs 20 | 0.10 |

Observations (two training runs per condition, p values not corrected for the four comparisons):

- At these checkpoints B reaches the goal more often than A without noise, with both training seeds. With seed 42 the difference is small and
  not significant; with seed 43 it is large, and mostly from the warehouses, where A43 fails (2 of 30).
- With noise 5 there is no consistent difference: A is slightly ahead with seed 42, B with seed 43, neither significant.
- The two B policies score alike (43 and 46, 28 and 27 of 60); the two A policies do not (38 and 19, 30 and 16). Two
  seeds are too few to say that training with SLAM makes the result more stable.
- Seed 42 at noise 5 keeps its split (B ahead in mazes 19 vs 12, A ahead in warehouses 18 vs 9). Seed 43 does not show
  it (mazes 15 vs 16, warehouses 12 vs 0 for B).
- Without noise the scores hardly depend on the start (at most 1 of 20 between starts), so the large gap between A42
  and A43 comes from training, not from the start. At noise 5 they vary more (A42: 8, 8, 14).

### Additional questions (2026-12-24)

Answered with the same 480 runs; question 3 also uses extra simulation tests, no new training. The position error is taken over the entire
episode and over the first 100 steps, because failed runs last longer. Full analysis, scripts and CSV files:
[`SLAM_ERROR_ANALYSIS.md`](SLAM_ERROR_ANALYSIS.md).

**1. Do failed runs have a larger SLAM position error?** Over the entire episode yes, over the first 100 steps there is no clear
difference. Median over runs of the mean position error (m), both seeds together:

| Policy, camera noise | Entire episode: success / failed | First 100 steps: success / failed |
| --- | --- | --- |
| A, noise 0 | 0.13 / 0.35 | 0.060 / 0.061 |
| A, noise 5 | 0.60 / 1.15 | 0.18 / 0.16 |
| B, noise 0 | 0.16 / 0.32 | 0.058 / 0.072 |
| B, noise 5 | 0.67 / 2.17 | 0.19 / 0.20 |

This does not prove that SLAM error causes the failures: a failed run lasts the full 900 steps, so it also has more time to collect error.

**2. How does the success rate change with the SLAM error?** It falls as the entire-episode error grows, for both policies. In the first
100 steps there is no clear trend at the same camera noise. Successful runs / runs, both seeds and noise levels:

| Mean error, entire episode (m) | A | B |
| --- | --- | --- |
| 0-0.25 | 53 / 68 (78 %) | 83 / 97 (86 %) |
| 0.25-0.5 | 23 / 57 (40 %) | 18 / 24 (75 %) |
| 0.5-1 | 15 / 53 (28 %) | 30 / 45 (67 %) |
| 1-2 | 10 / 44 (23 %) | 7 / 33 (21 %) |
| 2-3 | 1 / 9 (11 %) | 6 / 21 (29 %) |
| > 3 | 1 / 9 (11 %) | 0 / 20 (0 %) |

![Success rate per error range](img/slam_error/success_by_error_range.png)

B is ahead below 1 m but not at 1-2 m, so this does not show that B tolerates a large error better. Part of the gap between 0.25 and 1 m is
A43 in the warehouse, which fails for another reason (question 3).

**3. Why does A43 (trained with the GT pose, seed 43) perform so poorly in the warehouse?** SLAM error does not explain it: A43 lost the last left turn into the goal aisle late
in training.

- **Not SLAM:** without noise, failed A43 runs have an error of 0.27 m when they first come within 4 m of the goal, successful B43 runs
  0.24 m. A43 also fails with the GT pose.
- **What happens:** it passes the entrance of the goal aisle about 3 m from the goal and goes back through another aisle.
- **The last turn is what fails** (GT pose, goal on the left): A43 alone reaches 0 of 32; if B43 takes over at the back cross aisle, 30 of 32.
- **It could do it before:** in the same test A43 reaches 31 of 32 at epoch 6900 and 0 of 32 at the reported epoch 7500.
- **Why training lost it is not proven.** Likely the reward hardly drops when the last turn is missed.

### Limit: the result depends on the checkpoint

Warehouse success changes a lot between checkpoints of the same training run (A43: 35 of 64 at
epoch 6900, 6 of 64 at epoch 7500; B43: 5 of 64 at epoch 6500, 41 of 64 at epoch 7500). The seed-43 warehouse gap depends on the
checkpoint and is not evidence for the training pose alone.

**Tested at six checkpoints per policy (2026-12-25, 1920 runs):** [`CHECKPOINT_COMPARISON.md`](CHECKPOINT_COMPARISON.md). Without noise,
A vs B is 137 vs 124 of 240 with seed 42 and 88 vs 137 with seed 43; at noise 5 it is 112 vs 102 and 75 vs 93. So "B is ahead without
noise with both seeds" holds for the checkpoints above, not for the average over checkpoints.

## 2. How it was tested

### Several starts per world (planned 2026-12-23, set before the runs)

One run per world is noisy (see "Second training seed: results"), so the four policies are tested from two more starts in each of the same 20 worlds.

- Policies: seed 42 A = `nav_lstm_ep7400`, B = `nav_lstm_cuvslam_ep7500`; seed 43 A = `nav_lstm_gt_s43_ep7500`,
  B = `nav_lstm_cuvslam_s43_ep7500`. No retraining, no other checkpoint.
- Protocol of "A / B on 20 new worlds" (900 steps, cuVSLAM pose, camera noise 0 and 5), with `--run_seed 2` and `3` after the fix (`RUN_SEED` in `scripts/tools/eval_new_worlds.sh`): 320 new runs without
  video. The noise seed stays the world seed. Each start is the same for the four policies.
- Report: success of 60 (starts 1-3) per policy and noise level, and starts 2-3 alone (of 40), because the results of
  start 1 were already known.
- Test, A vs B per training seed and noise level: runs in one world are not independent, so the unit is the world.
  Exact two-sided sign-flip test on the 20 differences in successes per world.
- More starts make the score of each policy firmer. They do not add training seeds, so it stays an observation.

### Correction: `--run_seed` did not change the start (found 2026-12-23)

`eval_nav_protocol.py` seeded the env with `--run_seed`, but the rl_games runner then reseeded torch with the yaml
seed (42) just before the first reset. So the random start was the same for every `--run_seed`. Seen in the traces: the
distance to the goal at the first step is equal (to 1 mm) for run seeds 1, 2 and 3 in every world. Fixed on 2026-12-23
(`--run_seed` now also sets the runner's seed). What it means for the older results:

- **Not affected:** A vs B on the 20 new worlds (one start per world, the same for all policies, as intended). It is
  one offset, the same in all 20 worlds.
- **Fewer different starts than stated:** the 23-run set and the 15-run noise tests ("x 3 random starts") are repeats
  of one start per world, so they have 5 different cases (plus the fixed-start runs), not 15 or 23. The ORB-SLAM3
  runs with seeds 1-10 also share one start. The Oct 2026 tests with 8 envs and evaluation seeds 2, 3, 4 have 8
  different starts per map, not 24 (the envs of one run do differ).
- The repeats still differ a little (other random draws at startup), and sometimes end differently, so they show the
  noise of a run, not the effect of the start.

## 3. Steps that led to the main result

### Second training seed (planned 2026-12-10, set before training)

Retrain A and B with a new training seed, choose the checkpoint in advance, and test both on the same
20 layouts with the same starts and goals, to see whether the pattern of "A / B on 20 new worlds" repeats.

- Training seed 43 for both (the first runs used 42). Same tasks, reward, 16 envs and budget as before:
  A = `Spot-Nav-WarehouseMaze-Depth-v0`, run name `nav_lstm_gt_s43`; B = `Spot-Nav-WarehouseMaze-cuVSLAM-Depth-v0`,
  run name `nav_lstm_cuvslam_s43`. Both with `--max_iterations 7500` (the first A ran with 10000; the learning rate
  is constant, so this only sets where training stops).
- Checkpoint: epoch 7500 for both, fixed now. No other epoch is used to pick; other epochs may only be shown as a spread.
- Evaluation: `scripts/tools/eval_new_worlds.sh`, the protocol of "A / B on 20 new worlds": maze and warehouse seeds
  11-20, `--run_seed 1` (the same jittered start for every policy; checked: the start distance to the goal matches to
  1 cm in all 10 runs of each world), 900 steps, cuVSLAM pose, camera noise 0 and 5, noise seed = world seed.
  Exact McNemar test, A vs B, per noise level.
- The seed sets network init and PPO sampling. The training worlds are drawn without a seed (Isaac Lab terrain seed is
  `None`), so every run, the first A and B included, saw different random worlds.
- The question is whether the seed-42 pattern repeats: B not better than A overall, and at noise 5 B better in the
  mazes and worse in the warehouses. Two seeds still show only whether it repeats, not a general rule.

### Second training seed: results (2026-12-19)

A43 = `policies/nav_lstm_gt_s43_ep7500` (trained 2026-12-10 to 12-12, no crash), B43 =
`policies/nav_lstm_cuvslam_s43_ep7500` (2026-12-13 to 12-17, 8 Isaac Sim crashes, resumed from the latest
checkpoint). Epoch 7500 for both, as set before training. Raw data (git-ignored): `output/new_worlds_s43/`.

| Success of 10 | Seed 42: A | Seed 42: B | **Seed 43: A** | **Seed 43: B** | Seed 43 rerun with video: A | B |
| --- | --- | --- | --- | --- | --- | --- |
| No noise, maze | 6 | 7 | **6** | **8** | 7 | 5 |
| No noise, warehouse | 7 | 7 | **0** | **8** | 1 | 5 |
| **No noise, total of 20** | 13 | 14 | **6** | **16** | 8 | 10 |
| Noise 5, maze | 2 | 7 | **7** | **4** | 5 | 4 |
| Noise 5, warehouse | 6 | 3 | **0** | **3** | 0 | 4 |
| **Noise 5, total of 20** | 8 | 10 | **7** | **7** | 5 | 8 |

The seed-43 columns are the evaluation set before training. The rerun is extra (see the video note below) and is not
pooled with them.

Observations (one training run per policy and seed, so not a general rule):

- The seed-42 pattern at noise 5 did not repeat. With seed 43, B is worse than A in the mazes (4 vs 7) and better in
  the warehouses (3 vs 0): the reverse of seed 42 (mazes 7 vs 2, warehouses 3 vs 6).
- Without noise, B43 beats A43 (16 vs 6, exact McNemar p = 0.002; B alone succeeds in 10 worlds, A alone in 0). This
  comes almost entirely from the warehouses, where A43 fails.
- A43 fails the warehouses: 0 of 20 runs (noise 0 and 5), and 0 of 3 with the GT pose (seeds 11-13), so this is the
  policy, not SLAM. It gets within 2-3 m of the goal and stops; the video shows it entering the aisle next to the
  goal aisle. The seed-42 A reached 7 of 10. Training seeds can give very different policies with the same setup.
- At noise 5 A43 and B43 are even (7 vs 7, p = 1.0).

Video rerun and determinism (checked 2026-12-20):

- Without video the evaluation is deterministic: the same run twice gives the same steps (GT pose: 342 and 342;
  cuVSLAM: 377 and 377, the same as in the evaluation).
- `--video_dir` (rendering a top view, RGB on the policy's depth camera) changes the run, and even the camera position
  changes it. All 80 runs were recorded this way (`output/new_worlds_s43_video/`); 13 of 80 results flipped against
  the evaluation, and B43's no-noise lead shrinks to 10 vs 8 (p = 0.73).
- So the videos illustrate the behaviour, but their success numbers are not the evaluation. And small changes to a run
  flip about one result in six, so one run per world (used for every A / B number here, seed 42 included) gives
  a noisy per-world result. Three starts per world: see section 1.

### A / B on 20 new worlds (2026-12-01)

Small maze and warehouse seeds 11-20, not used before (not to pick checkpoints or the noise level), one random start
each, 900 steps, cuVSLAM pose, noise seed = world seed. A = `policies/nav_lstm_ep7400`,
B = `policies/nav_lstm_cuvslam_ep7500`. Raw data (git-ignored): `output/new_worlds/`.

| Success | A, maze (10) | A, warehouse (10) | **A total** | B, maze (10) | B, warehouse (10) | **B total** |
| --- | --- | --- | --- | --- | --- | --- |
| No noise | 6 | 7 | **13/20** | 7 | 7 | **14/20** |
| Noise 5 | 2 | 6 | **8/20** | 7 | 3 | **10/20** |

- An observation from one training run per policy, not a general rule: B (trained with the SLAM pose) did not
  consistently beat A (trained with the true pose). At noise 5 B did better in the mazes (7 vs 2 of 10) and worse in
  the warehouses (3 vs 6 of 10). With training seed 43 it did not repeat (section "Second
  training seed").
- No clear difference between A and B. At noise 5, B alone succeeds in 6 worlds and A alone in 4 (exact McNemar
  p = 0.75; one run per world).
- Five of the 20 worlds are failed by both policies with and without noise.
- Noise hurts A mainly in the maze and B mainly in the warehouse. The same holds on the first five worlds:

| Success without noise -> noise 5 | First five worlds (noise 5: three sequences) | 20 new worlds |
| --- | --- | --- |
| A, maze | 6/6 -> 0/18 | 6/10 -> 2/10 |
| B, maze | 2/6 -> 9/18 | 7/10 -> 7/10 |
| A, warehouse | 5/9 -> 11/27 | 7/10 -> 6/10 |
| B, warehouse | 8/9 -> 13/27 | 7/10 -> 3/10 |

Why is not known. B was trained with cuVSLAM almost without drift (median 0.13-0.23 m), which may be the reason it does
not cope with drift (not tested).

## 4. B trained with camera noise 5 (2026-12-08)

`Spot-Nav-WarehouseMaze-cuVSLAM-Noise5-Depth-v0`: the same as B (task, reward, budget 7500 epochs, 16 envs, from scratch),
but the cuVSLAM images get Gaussian noise of 5 (0-255 scale) in training; the `env.yaml` / `agent.yaml` of the two runs differ
only in `image_noise_std: 5`. The run (`nav_lstm_cuvslam_noise5_1` ... `_12`, 2026-12-01 to 12-07) was restarted 11 times
from the latest checkpoint (9 Isaac Sim crashes with exit code 139, one OOM kill, one hang that was killed by hand).

Evaluation: the same 20 worlds and protocol as "A / B on 20 new worlds" (seeds 11-20, one jittered start each, 900 steps, cuVSLAM pose,
noise seed = world seed), run once each. Checkpoint rule, set before training: epoch 7500, not picked on seeds 11-20.
Epochs 7400 and 7460 were added afterwards, only to show how much the result depends on the epoch. B-noise5 = `policies/nav_lstm_cuvslam_noise5_ep7500`;
raw data (git-ignored): `output/new_worlds_b5/` (7500), `output/new_worlds_b5_ep7400/`, `output/new_worlds_b5_ep7460/`.

| Success | A | B | B-noise5, epoch 7400 | epoch 7460 | **epoch 7500** |
| --- | --- | --- | --- | --- | --- |
| No noise, maze (10) | 6 | 7 | 4 | 6 | 5 |
| No noise, warehouse (10) | 7 | 7 | 4 | 2 | 6 |
| **No noise, total** | **13/20** | **14/20** | **8/20** | **8/20** | **11/20** |
| Noise 5, maze (10) | 2 | 7 | 2 | 1 | 2 |
| Noise 5, warehouse (10) | 6 | 3 | 1 | 0 | 2 |
| **Noise 5, total** | **8/20** | **10/20** | **3/20** | **1/20** | **4/20** |

Reading: **training B with noise 5 did not help; it was worse than A and B in all three checkpoints, also at noise 5.**

- At noise 5 only 1-4 of 20 worlds succeed (A 8, B 10); without noise 8-11 (A 13, B 14).
- Against B (exact McNemar, one run per world, not corrected for 12 comparisons): epoch 7500 is not significant
  (p = 0.38 without noise, 0.15 at noise 5); epochs 7400 and 7460 are in 3 of 4 cases (without noise p = 0.03 / 0.07, at noise 5 p = 0.04 / 0.004).
  Against A: p = 0.06-0.62 without noise, 0.02-0.22 at noise 5.
- The three checkpoints are neighbours of one run, so they show the spread of that run, not three samples. Worlds that
  no B-noise5 checkpoint reaches: 7 of 20 without noise, 14 of 20 at noise 5.
- The cause is not known. Not tested: a second training seed, other noise levels in training, mixing clean and noisy
  episodes.

Limits: one training seed, one run per world, so this does not show that training with noise hurts, only that this run
did not help.
