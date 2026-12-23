# Paper outline (draft)

Working draft of our paper. It uses the draft by Li & Jeong (`references/main.pdf`, not yet published) as a reference. The
reasons behind each choice are in `docs/DESIGN_DECISIONS.md`; the experiment plan and open work are in
`docs/ROADMAP.md`. Numbers marked **TBD** are not measured yet. Everything else comes from a run in this repo.

**Two high-level studies are in here.** The one we work on now is **Nov 2026**: LSTM high level on warehouse + maze
worlds ("A / B on warehouse + maze" below). The **Oct 2026 HallRacks study** (MLP, paper maps A / B) is finished and
kept as the earlier result.

## Working title

*Hierarchical reinforcement learning for quadruped navigation with visual SLAM*

## One-paragraph pitch

Navigation policies are often trained with perfect position, but on a robot the position comes from visual SLAM, which
can drift or fail. We study this on Spot in Isaac Lab with two policies: a frozen low level that walks and a high level
that navigates. We (1) rebuild the low level so it walks symmetrically and turns in place, (2) give the high level depth
input and memory (LSTM) and train it on random mazes and warehouses, (3) run cuVSLAM during training, one tracker per
environment, and (4) compare a high level trained with the true pose (A) with one trained with the cuVSLAM pose (B),
both evaluated with the cuVSLAM pose.

## Claims and status

| # | Claim | Evidence | Status |
| --- | --- | --- | --- |
| C1 | The Isaac Lab Spot reward functions and PPO settings make the paper's low level walk; the literal Eqs. 2-6 make it trot in place | `docs/low_level_reward.md` (measurements table) | done |
| C2 | A reward that matches air and contact times only per foot pair can be satisfied by a limp (75 / 25 diagonal duty). A left-right mirror loss removes it (each foot down 49-54 %) without changing the reward | `docs/low_level_reward.md`, "Limp" | done, one seed |
| C3 | Turning in place is rarely commanded in the standard command ranges; 20 % turn-in-place commands fix it (wz 0.60 / -0.30 at +-0.4 in place) | same, `MirrorTurn` table | done, small turns still weak |
| C4 | A high level trained on one fixed map memorizes its route (Map A model: 100 % on Map A, 0 % on Map B). Random mazes train a policy that transfers: 100 % (fixed start) / 69-81 % (random start) on Map A, but only 20 % / 31-50 % on Map B | `Spot-Nav-Maze-v0`, E5 table below | measured (Oct setup); Map B not good enough. Current high level trains on mazes + warehouses, not yet run on Map A / B |
| C5 | cuVSLAM stereo drifts less than ORB-SLAM3 on the same drive (APE 0.57 m vs 3.4-5.0 m, one drive on Map A) | `docs/cuvslam.md` | one drive only |
| C6 | A high level trained with the SLAM pose (B) navigates better under SLAM than one trained with the true pose (A) | Oct: section "A / B, control A with the same budget"; Nov: section "A / B with the same cuVSLAM pose" | **Mixed.** Nov (LSTM, 15 runs, one seed each), A vs B: no noise 11/15 vs 10/15; camera noise 5: 3/15 vs 10/15; camera noise 15: 6/15 vs 4/15. Over three noise sequences at 5: 11/45 vs 22/45, mostly from one world. 20 new worlds: no noise 13/20 vs 14/20, noise 5: 8/20 vs 10/20, no clear difference. B trained with camera noise 5 is worse than both on these worlds (11/20 and 4/20 at epoch 7500; 8 and 3 at 7400; 8 and 1 at 7460). Seed 43 (2026-12-19): no noise A 6/20 vs B 16/20 (A fails every warehouse, also with the GT pose), noise 5: 7 vs 7; the seed-42 maze / warehouse pattern at noise 5 reversed. **Three starts per world (2026-12-23, of 60), A vs B: no noise 38 vs 43 (seed 42) and 19 vs 46 (seed 43); noise 5: 30 vs 28 and 16 vs 27.** One training run per policy and seed, so observations, not a general rule. Oct (MLP) pointed the other way: on Map B, B 16 % (2 seeds) vs 79 % for A with the same extra epochs (1 seed) |

C1-C3 are low-level engineering results and can stand as one section or a short paper of their own. C6 is the main
contribution and depends on C4 (a high level that reaches the goal with ground-truth pose) and on cuVSLAM running
one tracker per training env (tested with 16 envs: works, 55 env-steps/s, 6.5 of 7.6 GiB GPU; `docs/cuvslam.md`).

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
   2. Reward: paper Table 3 weights on Isaac Lab functions, Eq. 5 wall term (our own); why the literal equations fail.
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
9. **Discussion and limitations.** Simulation only, one seed per policy, Map C and the training maze of the original
   paper are lost, small number of trials, GT pose in training for condition A, base velocity
   taken from the simulator in both conditions, cuVSLAM and ORB-SLAM3 differ in more
   than the algorithm (inputs, loop closure, transport).
10. **Conclusion and future work.**

## Experiments

| # | Experiment | Fixed | Varied | Metrics | Status |
| --- | --- | --- | --- | --- | --- |
| E1 | Low level: reward | terrain, obs, PPO | literal Eqs. 2-6 vs Isaac Lab functions | tracking error, gait pattern, falls | done |
| E2 | Low level: terrain | reward, PPO | paper / rough / obstacles / walls | speed error, turn, wall contact, resets | done (walls chosen) |
| E3 | Low level: symmetry and turning | walls terrain | plain / diagonal penalty / foot-duty penalty / mirror loss / + turn commands | foot duty, swing time, wz at vx 0 and 0.5 | done, one seed each |
| E4 | cuVSLAM vs ORB-SLAM3 | drive, cameras | SLAM system | APE (evo), tracking loss, delay, CPU / GPU | one drive, **more runs TBD** |
| E5 | High level: training distribution | low level, PPO, reward | fixed Map A / random mazes | success, collisions, steps, time on A and B | first run done (table below); Map B fails |
| E6 | High level: pose source in training (A / B) | low level, task, reward, budget | GT / cuVSLAM | success (23-run set; Oct: Table 9 metrics), pose error | Oct study done; Nov study: A / B at camera noise 0 / 5 / 15 on five worlds and 0 / 5 on 20 new worlds, mixed; B trained with noise 5 done (worse than A and B on the 20 new worlds); second seed (43) done, the pattern did not repeat; three starts per world done: no noise B ahead with both seeds (clear only with seed 43), noise 5 no consistent difference |
| E7 | System load (paper Tables 7-8) | | RL / + VSLAM / + TSDF | FPS, CPU, RAM, disk | script exists, rerun with new policies |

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

## Pose source: GT vs SLAM (E6 part, condition A policy `nav_hall_racks`)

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
(`docs/ROADMAP.md` section 5). ORB-SLAM3 RGB-D, 5 runs per map, ORB-SLAM3 restarted for every run (2026-10-20,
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

(Correction 2026-12-23: the ten ORB-SLAM3 runs share one start, see "Correction: `--run_seed`" below.)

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

### A / B on warehouse + maze, LSTM high level (Nov 2026)

A newer setup than the HallRacks study above; the two are not comparable. High level with LSTM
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
same-pose comparison is further down). Also: scores swing between checkpoints, one run per case, one training seed. The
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

(Correction 2026-12-23: the 3 starts per world were the same start, see "Correction: `--run_seed`" below.)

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
  the warehouses (3 vs 6 of 10). A second training seed is planned to see whether this repeats (section "Second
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

### B trained with camera noise 5 (2026-12-08)

`Spot-Nav-WarehouseMaze-cuVSLAM-Noise5-Depth-v0`: the same as B (task, reward, budget 7500 epochs, 16 envs, from scratch),
but the cuVSLAM images get Gaussian noise of 5 (0-255 scale) in training; the `env.yaml` / `agent.yaml` of the two runs differ
only in `image_noise_std: 5`. The run (`nav_lstm_cuvslam_noise5_1` ... `_12`, 2026-12-01 to 12-07) was restarted 11 times
from the latest checkpoint (9 Isaac Sim crashes with exit code 139, one OOM kill, one hang that was killed by hand).

Evaluation: the same 20 worlds and protocol as above (seeds 11-20, one jittered start each, 900 steps, cuVSLAM pose,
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

### Second training seed (planned 2026-12-10, set before training)

Asked by Jaesik: retrain A and B with a new training seed, choose the checkpoint in advance, and test both on the same
20 layouts with the same starts and goals, to see whether the pattern above repeats.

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
  a noisy per-world result. Three starts per world: see "Several starts per world: results".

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

### Several starts per world (planned 2026-12-23, set before the runs)

One run per world is noisy (see above), so the four policies are tested from two more starts in each of the same 20 worlds.

- Policies: seed 42 A = `nav_lstm_ep7400`, B = `nav_lstm_cuvslam_ep7500`; seed 43 A = `nav_lstm_gt_s43_ep7500`,
  B = `nav_lstm_cuvslam_s43_ep7500`. No retraining, no other checkpoint.
- Protocol as above, with `--run_seed 2` and `3` after the fix (`RUN_SEED` in `scripts/tools/eval_new_worlds.sh`): 320 new runs without
  video. The noise seed stays the world seed. Each start is the same for the four policies.
- Report: success of 60 (starts 1-3) per policy and noise level, and starts 2-3 alone (of 40), because the results of
  start 1 were already known.
- Test, A vs B per training seed and noise level: runs in one world are not independent, so the unit is the world.
  Exact two-sided sign-flip test on the 20 differences in successes per world.
- More starts make the score of each policy firmer. They do not add training seeds, so it stays an observation.

### Several starts per world: results (2026-12-23)

320 new runs, all with a result, no retries. The start distance is equal for the four policies in each checked world (maze 11,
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

- Without noise B reaches the goal more often than A with both training seeds. With seed 42 the difference is small and
  not significant; with seed 43 it is large, and mostly from the warehouses, where A43 fails (2 of 30).
- With noise 5 there is no consistent difference: A is slightly ahead with seed 42, B with seed 43, neither significant.
- The two B policies score alike (43 and 46, 28 and 27 of 60); the two A policies do not (38 and 19, 30 and 16). Two
  seeds are too few to say that training with SLAM makes the result more stable.
- Seed 42 at noise 5 keeps its split (B ahead in mazes 19 vs 12, A ahead in warehouses 18 vs 9). Seed 43 does not show
  it (mazes 15 vs 16, warehouses 12 vs 0 for B).
- Without noise the scores hardly depend on the start (at most 1 of 20 between starts), so the large gap between A42
  and A43 comes from training, not from the start. At noise 5 they vary more (A42: 8, 8, 14).

## Configuration summary

### Low level (`Spot-Paper-WallsSoftMirrorTurn-v0`, `policies/walls_soft_mirror_turn/`)

| Item | Value | Source |
| --- | --- | --- |
| Sim dt / decimation / control rate | 0.002 s / 20 / 25 Hz | paper Table 1 |
| Observation | 353 = lin vel 3, ang vel 3, gravity 3, joint pos 12, joint vel 12, last action 12, command 3, depth 15 x 20 = 300, depth stats 5 | paper Table 2 |
| Action | 12 joint position offsets, scale 0.2, no clipping | paper, Isaac Lab Spot |
| Network | actor / critic [512, 256, 128] ELU, separate | paper Table 4 |
| Reward | Table 3 weights on Isaac Lab Spot functions; Eq. 5 wall term ours; base-velocity sigma 0.25; contact costs instead of termination | `docs/low_level_reward.md` |
| PPO | rl_games a2c, lr 1e-3 adaptive (KL 0.01), horizon 24, 5 epochs, 4 minibatches, entropy 0.0025, 512 envs | Isaac Lab Spot settings |
| Mirror loss | coefficient 1.0 on action and value, signed-permutation mirror of the 353-dim obs | `spot_vslam/rl_games_mirror.py` |
| Commands | vx 0-1 m/s, wz +-0.4 rad/s, 10 % standing, 20 % turn in place (|wz| 0.1-0.4) | `mdp/commands.py` |
| Terrain | 5 x 5 tiles of 8 m: flat, rough, obstacles, wall tiles, terrain-level curriculum | `paper_env_cfg.py` |
| Training budget | WallsSoft 14000 epochs, Mirror to 21000, MirrorTurn to 24000 (fine-tuned in steps) | `policies/README.md` |

### High level, current (`Spot-Nav-WarehouseMaze-*`, Nov 2026)

| Item | Value | Source |
| --- | --- | --- |
| Rate, action | 12.5 Hz; vx 0-1 m/s, wz +-0.4 rad/s, EMA alpha 0.25 | paper Table 6, Eq. 7 |
| Observation | 14: 9 base, then 5 depth sectors. The base velocities come from the simulator in A and B | `mdp/observations.py` |
| Pose in training | A: ground truth + noise 0.01; B: cuVSLAM stereo, no added noise | `navigation_env_cfg.py` |
| Network | shared: [256, 128] ELU, LSTM 256 (layer norm), action and value heads | `rl_games_ppo_pathreward_lstm_cfg.yaml` |
| PPO | rl_games a2c, lr 3e-4 constant, horizon 128, sequence 32, minibatch 512, 4 epochs, entropy 0.002, bounds loss 0.05, initial std 0.37 | same file |
| Reward (ours) | +5 per metre of new best path distance, +10 success, -0.01 per step, -0.1 standing still, -0.05 action change, -0.3 body / leg contact, -5 fall | `RewardsPathCfg` |
| Episode end | goal, 800 steps, or a fall (bad orientation, base below 0.2 m); touching a wall does not end it | `TerminationsFallCfg` |
| Curriculum | goals 2-6 m growing to 6-18 m; up at 50 % success, down below 30 % (window 48) | `mdp/curriculums.py` |
| Worlds | 8 x 8 tiles of 22 x 24 m, half maze, half warehouse; 30 % of starts face a wall; half of warehouse episodes are aisle episodes; marble texture for cuVSLAM | `navigation_env_cfg.py` |
| Training | 16 envs (one epoch = 2048 samples), low level `walls_soft_mirror_turn` | run params |
| Evaluation | 23 runs, 900 steps each, small maze and warehouse with fixed layout seeds | `scripts/tools/run_eval_set.sh` |

### High level, Oct 2026 setup (`Spot-Nav-Maze-v0`, `Hall`, `HallRacks`; MLP, 9 inputs)

| Item | Value | Source |
| --- | --- | --- |
| Rate | 12.5 Hz (decimation 2 on the 25 Hz low level), EMA alpha 0.25 | paper Table 6, Eq. 7 |
| Observation (9) | pose x, y, yaw in the start frame; goal dx, dy; goal heading error; base vx, vy; base wz | paper Table 5 |
| Action (2) | vx 0-1 m/s, wz +-0.4 rad/s (policy output in [-1, 1], scaled) | paper Table 6 |
| Reward (ours) | +5 per metre towards the goal, +10 on success, -0.01 per step, -5 on body / leg contact | `navigation_env_cfg.py` |
| PPO | rl_games a2c, lr 3e-4 constant, 16 envs x horizon 64 = 1024 per update, batch 128, 4 epochs, gamma 0.99, GAE 0.95, clip 0.2, entropy 0.01, [256, 128] ELU, no input normalization | paper Table 6 mapped from SB3 |
| Episode | 400 high-level steps in training (32 s), 3000 in evaluation | paper Tables 6, 9 |
| Training pose | ground truth + Gaussian noise 0.01 (condition A) | paper (trained without SLAM) |
| Training world | Map A or B (fixed start, goal), or random mazes | `Spot-Nav-Maze-v0` |
| Maze | 64 tiles of 21 x 21 m, 7 x 7 cells, random spanning tree + 30 % extra openings, walls 2.5 m high, start and heading random, goal 6-14 m away, goal radius 1 m | `tasks/navigation/mdp/maze.py` |
| Budget | 490 epochs = 500k steps (paper); runs here continued to 2000 epochs | `docs/ROADMAP.md` |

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
| Tab. 3 | High-level training distribution (E5): success, collisions, steps, time | table in the E5 section; Map B to redo |
| Tab. 4 | A / B comparison (E6) | Oct study measured; Nov study: five-world and 20-world results (mixed), B trained with noise 5 (worse, three checkpoints), two training seeds with three starts per world |
| Tab. 5 | System load (E7) | script exists |

## Order of work

1. E5: done once: Map A passes, Map B does not (20 % fixed start, 50 % random start).
2. Hall (3300 epochs): A 81 %, B 31 %. HallRacks (2200 epochs): A 94 %, B 62 % (random start); fixed start on B
   still 0 of 5. Next: racks with Map B's real opening (0.6-1.1 m between 0.2 m posts, new task id), fine-tune again,
   or keep Map B as an out-of-distribution test like the paper's Map C. Condition A is done when Map B is close to
   Map A.
3. cuVSLAM with 16 envs: done, works (55 env-steps/s).
4. SLAM in the loop for the finished high level (E4, then the pose-source part of E6).
5. Oct study: B trained and evaluated on Map A / B against A (done).
   Nov study (current):
   - A and B trained (done).
   - A and B compared with cuVSLAM at camera noise 0, 5 and 15, 15 runs (done): mixed.
   - Noise 5 repeated with two more noise sequences (done): B 22/45 vs A 11/45, mostly from one world.
   - The same comparison on 20 new worlds (done): A 8/20, B 10/20 at noise 5.
   - Retrain B with camera noise 5, then compare again (done 2026-12-08: worse than A and B, section "B trained with
     camera noise 5"). Open: a second training seed.
   - Option, not tested: more trackers (`--num_envs` above 16).
6. Write up; fill the TBD cells.

## Honest limits to state in the paper

- A vs B: two training runs per condition, and A depends strongly on the training seed (38 vs 19 of 60 without noise),
  so the results are observations, not a general rule. The A of seed 42 is a picked checkpoint (epoch 7400), the other
  three are epoch 7500. The three starts are the same three offsets in all 20 worlds.
- Map C and the original high-level training maze are lost; Map C results cannot be reproduced. A self-made
  corridor map can serve as an out-of-distribution test instead.
- One seed per low-level policy, two for the current A and B. Differences between low-level variants smaller than a seed-to-seed spread are not claims.
- Nov study: five worlds with one start each (the repeats used the same start), scores swing between checkpoints (A's 19/23 is the best of
  eight), and the training worlds hardly make cuVSLAM drift without added noise, so any A / B difference rests on
  synthetic image noise.
- The high level reads its base velocity from the simulator, so a policy with memory could partly make up for a wrong
  SLAM pose.
- Fixed start and a deterministic policy make repeated trials nearly identical; report random-start runs too.
- The high-level reward and the maze are ours; the original paper gives neither.
- cuVSLAM and ORB-SLAM3 are compared on one drive so far.
