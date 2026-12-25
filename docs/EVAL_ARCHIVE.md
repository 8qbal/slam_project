# Older evaluation results (archive)

**Obsolete: kept as a record.** The current results are in [`EVAL_RESULTS.md`](EVAL_RESULTS.md). A = trained with the ground-truth (GT)
pose, B = trained with the cuVSLAM pose.

| Section | What | Why it is old |
| --- | --- | --- |
| [1. Five-world tests](#1-five-world-tests-nov-2026) | First LSTM tests, camera noise levels, cuVSLAM drift | Replaced by 20 unseen worlds with three starts |
| [2. Earlier study](#2-earlier-study-mlp-high-level-on-maps-a-and-b-oct-2026) | MLP high level on Maps A and B, GT vs cuVSLAM vs ORB-SLAM3 | Other policies (no memory, 9 inputs) and other training worlds |

**Maps A and B are not used any more (decided 2026-12-25).** They are the two maps of the reference draft. The current LSTM policies were never
tested on them and this is not planned:

- A vs B is already tested on 20 worlds that no policy saw in training; two more maps would add little.
- On Map B the robot often gets stuck in the rack, also with the true pose, so the map measures the rack more than the SLAM pose.

The map tasks (`Spot-Nav-Map{A,B}-*`) stay in the code for the old policies.

## 1. Five-world tests (Nov 2026)

### A / B on warehouse + maze, LSTM high level (Nov 2026)

A newer setup than the HallRacks study (section 2); the two are not comparable. High level with LSTM
(`SPOT_VSLAM_HL_LSTM=1`), depth sectors, path-distance reward, goal-distance curriculum, trained from scratch on random
mazes + warehouses, 16 envs, low level `walls_soft_mirror_turn`. Evaluation: `scripts/tools/run_eval_set.sh` (23 runs).

- A: `Spot-Nav-WarehouseMaze-Depth-v0` (GT pose, 14 inputs), run `2026-11-17_17-48-14`.
- B: `Spot-Nav-WarehouseMaze-cuVSLAM-Depth-v0` (cuVSLAM pose, 14 inputs), to epoch 7500 (resumed several times,
  `output/train_logs/autoresume_B.log`), last run `2026-11-22_13-04-59`.

| Policy (pose in this evaluation) | Epoch | Total | Maze (10) | Warehouse, jittered (9) | Warehouse, fixed (4) |
| --- | --- | --- | --- | --- | --- |
| A best, **true pose** (`policies/nav_lstm_ep7400`, `_ep7460`) | 7400, 7460 | 19/23 | 10 | 6 | 3 |
| B, cuVSLAM | 4000 | 12/23 | 7 | 3 | 2 |
| B, cuVSLAM | 5000 | 9/23 | 2 | 6 | 1 |
| B, cuVSLAM | 6000 | 13/23 | 7 | 4 | 2 |
| B, cuVSLAM | 6500 | 7/23 | 6 | 0 | 1 |
| B, cuVSLAM | 7000 | 14/23 | 5 | 7 | 2 |
| B best, cuVSLAM (`policies/nav_lstm_cuvslam_ep7500`) | 7500 | 15/23 | 4 | 9 | 2 |

All A checkpoints evaluated (7000-10000, 8 of them): 6-19, mean about 14. B (6 checkpoints): 7-15, mean about 12.
**The rows are not a comparison under SLAM:** A was evaluated with the true pose, B with the cuVSLAM pose (the
same-pose comparison is the next part). Also: scores swing between checkpoints, one run per case, one training seed. The
A pick of 19/23 is a best of eight. Raw logs: `output/eval_lstm/`, `output/eval_lstm_B/` (git-ignored).

Videos (top view, seed 1 maze and warehouse, fixed start, 700 steps; git-ignored):
`output/videos/lstm_{A_gt,B_cuvslam}_{maze1,warehouse1}.mp4`. Steps to the first arrival, read from the robot position in the video: maze A 239, B 561 (detour);
warehouse A 359, B 353 (the fixed-start eval runs of this warehouse: 362 and 345).

**cuVSLAM drift in these training worlds** (B epoch 7500, 15 runs, 9362 steps, no added noise,
`output/slam_quality_train/`, git-ignored):

| | Median pose error | 90th percentile | Max | Steps above 1.5 m |
| --- | --- | --- | --- | --- |
| Maze | 0.13 m | 0.50 m | 0.92 m | 0 % |
| Warehouse | 0.23 m | 0.54 m | 2.81 m | 1.3 % |

All steps above 1.5 m come from one run (`wh0_r1`). Without added noise cuVSLAM hardly drifts in these worlds, so
the pose source has little effect to show.

### A / B with the same cuVSLAM pose, with and without camera noise (2026-11-30)

`eval_nav_protocol.py --cam_noise S` (`CuVslamManagerCfg.image_noise_std`) adds Gaussian noise (standard deviation S on
the 0-255 scale) to the images cuVSLAM tracks. Neither policy was trained with it.

Choosing the level (B, one run per level, median pose error at S = 0 / 5 / 15 / 30): maze 0.27 / 2.47 / 2.77 / 5.79 m,
warehouse 0.15 / 0.38 / 3.93 / 9.50 m; the warehouse run failed at 15 and 30. S = 5 was run first, S = 15 afterwards.

(Correction 2026-12-23: the 3 starts per world were the same start, see "Correction: `--run_seed`" in `EVAL_RESULTS.md` section 2.)

15 runs per cell: small maze seeds 1, 2 x 3 random starts and warehouse seeds 0, 1, 2 x 3 random starts (+-0.5 m,
+-0.5 rad), 900 steps. A = `policies/nav_lstm_ep7400`, B = `policies/nav_lstm_cuvslam_ep7500`.

| Pose in the evaluation | A: maze (6) | A: warehouse (9) | **A total** | B: maze (6) | B: warehouse (9) | **B total** |
| --- | --- | --- | --- | --- | --- | --- |
| True pose | 6 | 6 | 12/15 | not run | not run | not run |
| cuVSLAM, no noise | 6 | 5 | 11/15 | 2 | 8 | 10/15 |
| cuVSLAM, S = 5 | 0 | 3 | **3/15** | 3 | 7 | **10/15** |
| cuVSLAM, S = 15 | 2 | 4 | **6/15** | 3 | 1 | **4/15** |

cuVSLAM pose error in these runs (median, share of steps above 1.5 m); no step was without a pose:

| Runs | Maze | Warehouse |
| --- | --- | --- |
| A, no noise | 0.14 m, 0 % | 0.27 m, 7 % |
| A, S = 5 | 1.77 m, 69 % | 1.14 m, 43 % |
| A, S = 15 | 7.67 m, 86 % | 2.72 m, 56 % |
| B, no noise | 0.13 m, 0 % | 0.23 m, 1 % |
| B, S = 5 | 0.39 m, 16 % | 1.20 m, 43 % |
| B, S = 15 | 4.00 m, 81 % | 3.08 m, 68 % |

The noise seed is the same per start, but the error depends on the path and its length, so these rows do not compare
the two policies' drift.

**S = 5 with three noise sequences** (`--noise_seed`; sequence 1 is the one above; the same 15 starts):

| Noise sequence | A | B |
| --- | --- | --- |
| 1 | 3/15 | 10/15 |
| 2 | 3/15 | 6/15 |
| 3 | 5/15 | 6/15 |
| **Total** | **11/45** | **22/45** |

| World (9 runs each) | maze 1 | maze 2 | warehouse 0 | warehouse 1 | warehouse 2 |
| --- | --- | --- | --- | --- | --- |
| A | 0 | 0 | 0 | 2 | 9 |
| B | 9 | 0 | 1 | 7 | 5 |

Reading: **mixed. A general advantage of B under SLAM is not shown.**

- Without noise A and B are about even (11 vs 10 of 15): A is better in the maze, B in the warehouse.
- At S = 5 B is ahead on all three noise sequences (22 vs 11 of 45), but 9 of the 11 extra successes come from one
  world (maze 1). Without it: B 13, A 11 of 36.
- B does better in maze 1 with noise (9 of 9) than without (2 of 3), so that lead may come from where the drift happens
  to point rather than from B coping with a wrong pose. The traces store the size of the error, not its direction.
- At S = 15 (one noise sequence) B is not ahead (4 vs 6).
- At S = 15 the tracker still returns poses, but they can be wrong by tens to hundreds of metres. A reached the first
  maze's goal with 15-24 m pose error at arrival, so that success did not come from the pose.
- At S = 5, A's maze failures are near misses first (all six within 1.2-1.9 m of the goal, radius 1 m).
- B fails the second maze at every level: a weakness of the policy, not of SLAM.

Limits (this section): one training seed per policy, only five worlds (starts in one world mostly end the same way),
one noise sequence at S = 15, and both checkpoints were picked on evaluation sets that contain these starts. Level 5 was
picked on B's screening runs. A run with the same seeds repeats almost exactly.

Raw data (git-ignored): `output/slam_noise_A/` (A, S = 0 and 5), `output/slam_noise/` (B, S = 5),
`output/slam_noise_draws/` (S = 5, sequences 2 and 3), `output/slam_noise_15/` (S = 15), `output/slam_quality_train/`
(B without noise), `output/eval_lstm/ep7400_GT.log` (true pose).

## 2. Earlier study: MLP high level on Maps A and B (Oct 2026)

"Condition A" here is the GT-trained policy. This setup is not comparable with the LSTM policies (section 1 and `EVAL_RESULTS.md`).

### Training distribution (E5, 2026-10-19)

E5 protocol follows Table 9 of the reference draft: one run per trial, 3000 high-level steps, a contact is counted
and does not end the run, success when the goal radius is reached (Map A 1 m, Map B 2 m), ground-truth pose first.
Script: `scripts/tools/eval_nav_protocol.py`. Results (2026-10-19, ground-truth pose; "fixed start" = `-GT-Play`, a
deterministic policy, so its 5 runs are nearly one run; "random start" = training start, 16 runs):

| Policy (trained on) | Map | Start | Runs | Success | Collisions | Steps (failure = 3000) |
| --- | --- | --- | --- | --- | --- | --- |
| Map A | A | fixed | 5 | 100 % | 0 | 357 |
| Map A | B | fixed | 5 | 0 % | 520 | 3000 |
| random mazes | A | fixed | 5 | 100 % | 0 | 428 |
| random mazes | B | fixed | 5 | 20 % | 64 | 2475 |
| random mazes | A | random | 16 | 69 % | 75 +- 137 | 1327 |
| random mazes | B | random | 16 | 50 % | 34 +- 64 | 1711 |
| mazes + halls (`Spot-Nav-Hall-v0`) | A | fixed | 5 | 100 % | 0 | 445 |
| mazes + halls | B | fixed | 5 | 20 % | 136 | 2670 |
| mazes + halls | A | random | 16 | 81 % | 47 +- 141 | 922 |
| mazes + halls | B | random | 16 | 31 % | 100 +- 142 | 2213 |
| mazes + halls + racks (`Spot-Nav-HallRacks-v0`) | A | fixed | 5 | 100 % | 0 | 363 |
| mazes + halls + racks | B | fixed | 5 | 0 % | 70 | 3000 |
| mazes + halls + racks | A | random | 16 | 94 % | 22 +- 88 | 553 |
| mazes + halls + racks | B | random | 16 | 62 % | 53 +- 94 | 1381 |
| *reference draft, SLAM pose* | A / B | fixed | 5 | *80 % / 100 %* | *0 / 0.4* | *1540 / 1228* |

Reading: both policies transfer to Map A (hall fine-tuning: 69 % -> 81 % with random start) and fail on Map B. The
hall layout (wall rows with doorways, shelves, goals 8-22 m) did **not** fix Map B (random start 50 % -> 31 %, fixed
start still 1 of 5), so the cause is not what the first guess said. Cause (trajectories of 16 random starts,
`docs/img/mapB_hall_policy_trajectories.png`): 9 of the 11 failed runs end motionless inside the center shelf at the
y = 3 doorway (x -1.1..0.6, y 1.6..4.7), 2 stick against the pallet bin near the start. Map B's `Shelf_1` is an open
rack (482 collision meshes: boards 1.08 m wide from z = 0.96 m up, upright frames every 4 m), so crossing the
doorways means walking under the shelf, a squeeze that no training world contains. The successful runs (5 of 16)
make it through. Open racks (`Spot-Nav-HallRacks-v0`, boards from 0.85-1.1 m, 0.86-1.26 m between the posts) raised
Map B from 31 % to 62 % (random start) and Map A to 94 %, but the fixed start still sticks (0 of 5), always inside
the rack between y = 3 and 6 (`docs/img/mapB_racks_policy_trajectories.png`; all 9 failed runs of the trajectory
test end at x -1.0..-0.1, y 2.7..6.0). Cause found in the USD: Map B's rack posts are 0.2 m wide with 0.6 m between
them, narrower than our racks (0.86-1.26 m). Condition A is good enough on Map A, close on Map B (random start). A 400-step
test (the training length) was too short and is not comparable with Table 9.

### Pose source: GT vs SLAM (E6 part, condition A policy `nav_hall_racks`)

Table 9 protocol, fixed start facing the goal (`-GT-Play`, `-cuVSLAM-Play`), 5 runs, 3000 steps, 2026-10-19:

| Pose source | Map | Success | Collisions | Steps | SLAM position error, mean per run (m) | Steps without a pose |
| --- | --- | --- | --- | --- | --- | --- |
| GT | A | 100 % | 0 | 363 | | |
| cuVSLAM stereo | A | 100 % | 0 | 363 | 0.20-0.39 (max 1.0) | 0 % |
| GT | B | 0 % | 70 | 3000 | | |
| cuVSLAM stereo | B | 20 % | 28 | 2472 | 0.28 / 4.1 / 3.7 / 3.6 / 12.8 (max 14.6) | 0 % |

On Map A the SLAM pose costs nothing (same success, same steps, error under 0.4 m). On Map B GT is already stuck in the
rack, so the extra failures cannot be blamed on SLAM; but the four failed cuVSLAM runs also have 3.6-12.8 m error with
a pose still reported every step (`status` = 1), a case where a returned pose is not healthy tracking
(`docs/HISTORY.md` section 5). ORB-SLAM3 RGB-D, 5 runs per map, ORB-SLAM3 restarted for every run (2026-10-20,
`scripts/tools/run_nav_protocol_orbslam.sh`):

| Pose source | Map | Success | Collisions | Steps | SLAM position error, mean per run (m) | Steps without a pose |
| --- | --- | --- | --- | --- | --- | --- |
| ORB-SLAM3 RGB-D | A | 0 % | 0 | 3000 | 5.9 / 5.9 / 6.2 / 10.9 / 5.9 (max 6.6-27.9) | 0.7 % (run 4: 11 %) |
| ORB-SLAM3 RGB-D | B | 100 % | 0.2 | 398 | 3.9 (max 7.1-7.2) | 5 % |

Map A: the robot walks 25 m but stops about 4 m sideways of the goal. The SLAM error is 0.25 m sideways per metre
driven, so the policy believes it is near the goal. Map B: all 5 runs reach the goal, although the pose error is
3.9 m, and GT pose fails on the same start (stuck in the rack). So the wrong pose changes the route and, by chance,
avoids the rack: success on Map B with ORB-SLAM3 is not evidence of good tracking. The five runs are almost identical
(deterministic policy, fixed start), so they are one sample, not five. Paper (ORB-SLAM3): A 80 %, B 100 %.

### Random start (10 runs per cell, 2026-10-20)

(Correction 2026-12-23: the ten ORB-SLAM3 runs share one start, see "Correction: `--run_seed`" in `EVAL_RESULTS.md` section 2.)

Start +-0.5 m in x and y, heading +-0.5 rad around the goal direction, no push; every run has its own start. Same
starts for GT and cuVSLAM (seed 1, 10 envs); ORB-SLAM3 one run per seed 1-10, restarted each time. 3000 steps,
`scripts/tools/eval_nav_protocol.py --jitter_xy 0.5 --jitter_yaw 0.5`. Policy `nav_hall_racks`.

| Pose source | Map | Success | Collisions (mean) | Steps of successful runs | SLAM error, mean per run (m) |
| --- | --- | --- | --- | --- | --- |
| GT | A | 10/10 | 0 | 365 | |
| cuVSLAM stereo | A | 10/10 | 0.2 | 364 | 0.17-0.47 |
| ORB-SLAM3 RGB-D | A | 5/10 | 3.8 | 1382 (623-2940) | 7-22 |
| GT | B | 4/10 | 41 | 785 (346-2091) | |
| cuVSLAM stereo | B | 5/10 | 48 | 389 | 0.08-0.75 (successes), 1.7-15 (3 of 5 failures) |
| ORB-SLAM3 RGB-D | B | 8/10 | 22.6 | 523 (416-1181) | 6.5-12.8 |

Reading:

- **cuVSLAM matches GT** on Map A (10/10, error under 0.5 m) and is equal or slightly better on Map B (5/10 vs 4/10;
  with 10 runs that difference is noise). All 5 successful cuVSLAM runs on Map B have error under 0.8 m. Of the 5 failures,
  3 have drift of 1.7-15 m and 2 have low error (0.08, 0.75 m): those fail the same way GT does, stuck in the
  rack. So Map B failures have two causes, the rack and SLAM drift; only the second is a SLAM problem.
- **ORB-SLAM3 RGB-D** has a large error everywhere (7-22 m on Map A: it opens new maps after losing track, so the pose
  jumps back to the origin). Its successes on Map A (5/10) take 600-2900 steps and only follow by wandering with a wrong
  pose, the same order as the paper's 1228-1540 steps. Its Map B success (8/10) is also luck: GT pose fails 6/10 on the
  same starts. A success rate alone does not show good SLAM; the pose error must be reported with it.
- The fixed-start ORB-SLAM3 result (A 0 %, B 100 %) was one sample. With random starts it is A 50 %, B 80 %, a different
  picture from the 5 near-identical runs, so fixed-start numbers must not be used alone.
- The cuVSLAM status flag was 1 in every step, also in the drifting runs: a returned pose does not show that tracking
  is healthy.

### A / B, first test (300 epochs, 2026-10-21)

Both start from `nav_hall_racks` (epoch 7500); B trains 300 more epochs in textured HallRacks worlds with one cuVSLAM
stereo tracker per env (`Spot-Nav-HallRacks-cuVSLAM-v0`); A is `nav_hall_racks` itself (GT pose, no SLAM in training).
Evaluation: cuVSLAM stereo pose, 16 random starts per map (same starts for both, seed 2), 3000 steps, one seed per
policy. "Error" = SLAM position error per run (m).

| Policy | Map | Success | Collisions (mean) | Steps of successful runs | Error mean / median | Runs with error above 1.5 m |
| --- | --- | --- | --- | --- | --- | --- |
| A: GT pose | A | 16/16 | 0 | 369 | 0.31 / 0.28 | 0/16 |
| B: SLAM pose | A | 14/16 | 46 | 444 | 0.56 / 0.47 | 0/16 |
| A | B | 7/16 | 23 | 414 | 3.48 / 1.00 | 7/16 |
| B | B | 3/16 | 117 | 386 | 5.35 / 2.58 | 10/16 |

Reading (a first test, not a result):

- Training with SLAM in the loop (B) did not help in 300 epochs: slightly worse than A on both maps. The difference
  between 3/16 and 7/16 is within what 16 runs and one seed can give.
- The first B attempt (plain grey worlds) failed because cuVSLAM could not track there: median pose error 8.8 m, 83 %
  of the steps above 1.5 m. With the marble texture: 0.23 m, 5 %. A condition-B experiment needs a world the SLAM can
  track in; check this first for any new training world.

### A / B, final (epoch 8800, 2026-10-21)

B trained 1300 epochs in total after `nav_hall_racks` (epoch 7500 -> 8800: 300 + 1000). A is `nav_hall_racks`
unchanged. Evaluation: cuVSLAM stereo pose, random starts (+-0.5 m, +-0.5 rad), 3000 steps, evaluation seeds 2 and 3
(16 runs each). A cell with 24 runs instead of 32 had one 16-env evaluation killed by the kernel (out of memory, 15 GB
laptop) and repeated with 8 envs, so its starts differ. Raw logs: `output/full_{A,B}/` (git-ignored).

| Policy | Map | Success (runs) | Collisions (mean) | Runs with SLAM error above 1.5 m | Median over runs of the per-run mean error (m) |
| --- | --- | --- | --- | --- | --- |
| A: GT pose in training | A | 31/32 (97 %) | 17 | 0/32 | 0.38 |
| B: cuVSLAM pose | A | 32/32 (100 %) | 0 | 0/32 | 0.29 |
| A | B | 11/24 (46 %) | 28 | 10/24 | 0.77 |
| B | B | 9/32 (28 %) | 71 | 16/32 | 2.1 |

Reading:

- **Map A is solved by both** (97 and 100 %), with SLAM errors of about 0.3 m.
- **Map B: training with SLAM (B) is worse, 28 % against 46 %**, and half of its runs drift above 1.5 m (median error
  2.1 m against 0.77 m). Fisher exact test on the success counts p = 0.26 (rough: runs of one policy share the starts),
  one training seed each.
- Map B is limited by the rack for every policy, so Map B success mostly measures the rack, not SLAM.

### A / B, second training seed (seed 2, epoch 8800, 2026-10-22)

B was trained again from `nav_hall_racks` with `--seed 2` (epoch 7500 -> 8800, same settings). Evaluation: cuVSLAM
pose, 8 envs, random starts, evaluation seeds 2, 3, 4 (24 runs per cell). The GT control A with the same budget was
trained afterwards (next section). Raw logs: `output/seed2_B/` (git-ignored).

| Policy | Map | Training seed 1 | Training seed 2 | Both seeds |
| --- | --- | --- | --- | --- |
| B: cuVSLAM pose | A | 32/32 | 22/24 (92 %) | 54/56 (96 %) |
| A: GT pose (one seed) | A | 31/32 | - | 31/32 (97 %) |
| B | B | 9/32 (28 %) | **0/24 (0 %)** | 9/56 (16 %) |
| A (one seed) | B | 11/24 (46 %) | - | 11/24 (46 %) |

Runs with SLAM error above 1.5 m on Map B: B 16/32 and 17/24 (59 % in all). Median over runs of the per-run mean error
on Map B (seed 2): 4.6 m.

Reading: Map A is solved by both policies. B's Map B result depends strongly on the training seed (28 % vs 0 %).

### A / B, control A with the same budget (seed 2, 2026-10-23)

The tables above compare B (1300 extra epochs) with A at epoch 7500 (no extra epochs). The fair control is A fine-tuned
for the same 1300 epochs with the ground-truth pose (`Spot-Nav-HallRacks-v0`, `--seed 2`, epoch 7500 -> 8800, reward
30.3). Evaluation: cuVSLAM pose, 8 envs, random starts, evaluation seeds 2, 3, 4 (24 runs per cell). Raw logs:
`output/ctrl_A/` (git-ignored).

| Policy (Map B) | Success | Runs with SLAM error above 1.5 m | Median of per-run mean error |
| --- | --- | --- | --- |
| A, epoch 7500 (no extra epochs) | 11/24 (46 %) | 10/24 | 0.77 m |
| **A, +1300 epochs (control, seed 2)** | **19/24 (79 %)** | 2/24 | 0.28 m |
| B, +1300 epochs (2 seeds) | 9/56 (16 %) | 33/56 | 4.6 m (seed 2) |

Map A (+1300 epochs): A 20/24 (83 %), B 54/56 (96 %).

Reading:

- **A had fewer epochs than B, so the first comparison was not fair.** With the same budget the GT-trained policy rises
  from 46 % to 79 % on Map B.
- **In this setup training with the SLAM pose was clearly worse than training with the true pose** on Map B (16 % vs
  79 %).
- Unit of evidence is the training seed: B has two, A with extra epochs has one. A third seed for each, with the same
  epochs, is the minimum before a claim.
- The GT-trained policy has few drifting runs on Map B (2/24) because its runs mostly succeed early; SLAM error is
  measured on the run, so a policy that finishes fast has less time to drift. Compare drift with this in mind.
