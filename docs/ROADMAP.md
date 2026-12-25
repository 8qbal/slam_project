# Roadmap

What is still open, by topic. Finished work is in `HISTORY.md` (same section numbers), results in `EVAL_RESULTS.md`.

## Where we are (2026-12-25)

- **Low level:** done. `walls_soft_mirror_turn` walks without a limp and turns in place. It stays fixed.
- **High level:** A (trained with the true pose) and B (trained with the cuVSLAM pose) are trained with two seeds each.
- **A vs B:** measured on 20 unseen worlds with three starts, and at six checkpoints per policy (`CHECKPOINT_COMPARISON.md`).
  No consistent winner: over the checkpoints seed 42 is about even, with seed 43 B is ahead (clearly only without noise). The result
  depends strongly on the checkpoint. Reported as an observation.
- **Next:** write the paper (`PAPER_OUTLINE.md`; no new runs needed). More training seeds only if the paper needs more than an observation.

## Rules for every experiment

- Change one thing at a time. Keep the low level, task, rewards and training budget fixed unless that is what is tested.
- Compare policies under the same evaluation (worlds, starts, goals, SLAM system, commanded speed).
- Fix the checkpoint and the test before the runs, and also report the spread over several checkpoints.

## Comparisons

The paper uses 6, and a short summary of the low level. The others are background.

| # | Comparison | Varied | Status | Section |
| --- | --- | --- | --- | --- |
| 1 | Low level: old vs. new reward | literal Eqs. 2-6 / Isaac Lab Spot functions | measured; one table left | 1 |
| 2 | Low level: training terrain | reference / rough / obstacles / walls | done | 1 |
| 3 | Low level: depth and sensor noise | without / with noise | done (small check) | 1 |
| 4 | ORB-SLAM3 vs. cuVSLAM | SLAM system | closed: one drive per map, the reason for using cuVSLAM | 2 |
| 5 | High level with different pose sources | GT / cuVSLAM | done for the Oct policies only (`EVAL_ARCHIVE.md`) | 4 |
| 6 | High level: pose source in training (A / B) | GT / cuVSLAM | done, two seeds | 5 |

## 1. Low level

- [ ] Comparison 1, old vs. new reward: old results come from the original paper; new from `gait_check.py` at the
      same commanded speeds (gait pattern, speed error, falls). Rows for the new reward exist (`docs/low_level_reward.md`);
      still to do: put the paper's numbers next to them at the same commands.

## 2. SLAM benchmark

The project uses cuVSLAM. More ORB-SLAM3 tests were dropped on 2026-12-24; the October results stay
(`EVAL_2026-10-26.md` section 6).

- [ ] Online benchmark of cuVSLAM with a fixed policy: total latency (image capture → pose used by the policy), SLAM
      time per frame, CPU/GPU. Check whether sharing the GPU with Isaac Lab becomes the new bottleneck.

## 3. IMU and Kalman filter

- [ ] IMU in simulation: Isaac Lab's `Imu` sensor on the body (or the camera mount), or a ZED camera through the
      Stereolabs Isaac Lab integration (stereo + IMU, as on the real camera). Pick one in the design note.
- [ ] Later, optional (sim-to-real): low-level inputs from sensors instead of sim state (`docs/SYSTEM.md`): gyro and
      gravity from the `Imu` sensor with bias / drift, base lin vel estimated or dropped, encoder delay. Changes the
      observation, so the low level must be retrained.
- [ ] First test cuVSLAM's own visual-inertial mode on the recorded data (evo, tracking failures, recovery).
- [ ] Only then decide whether an extra Kalman filter is needed: which problem it solves (e.g. pose gaps when tracking
      is lost, delay between SLAM poses) and which measurements it fuses (SLAM pose, IMU, leg odometry). If yes,
      compare with and without it with evo and the same runs.

## 4. High level with different pose sources

Same low level, same high level (A), same worlds, start and goal (the 20 evaluation worlds; Maps A and B are dropped).

- [ ] Pose source in the evaluation: GT / cuVSLAM / cuVSLAM + IMU (+ Kalman filter if section 3 adds
      one). During GT runs keep SLAM running in the background so the compute load matches.
- [ ] Measure per pose source: success %, collisions, steps, time (Table 9), pose error (evo), tracking failures,
      latency, CPU/GPU/RAM (Tables 7-8).

## 5. Training with SLAM in the loop

- [ ] Optional: a third training seed for A and B (`scripts/tools/train_autoresume.sh`, then
      `scripts/tools/eval_new_worlds.sh` with `RUN_SEED` 42, 2 and 3). Nothing else on the GPU meanwhile.
- [ ] Optional, not tested: more cuVSLAM trackers (`--num_envs` above 16).

## Dropped

| What | Since | Why |
| --- | --- | --- |
| Current policies on Maps A and B | 2026-12-25 | Obsolete: the 20 unseen worlds answer A vs B, and Map B mostly measures the rack (`EVAL_ARCHIVE.md`) |
| A vs B on the 23-run set | 2026-12-23 | Replaced by the 20-world test with three starts |
| More ORB-SLAM3 tests | 2026-12-24 | The project uses cuVSLAM; the October results stay |
| Tracking-quality inputs (condition C) | 2026-11-30 | Not part of the paper; code and task ids stay |

## Engineering

- [ ] Physics presets (PhysX / Newton) via Isaac Lab 3.0 `PresetCfg`. Checked 2026-10-25 only: Isaac Lab 3.0 has `isaaclab_newton`
      (contact sensor, IMU, ray caster `NewtonRaycastSensorCfg`, `NewtonWarpRendererCfg`) and Hydra presets
      (`physics=newton_mjwarp renderer=newton_renderer`). Not done: every policy was trained on PhysX, so a Newton run needs
      retraining or a gait check, the RTX SLAM cameras under Newton are unverified, and each env cfg needs its `sim.physics` as a
      preset. A feature, not a fix: start it with a design note.
      Gait check 2026-10-26 (`play.py --physics newton`, `Spot-Paper-Play-v0`, `walls_soft_mirror_turn`, 4 envs, 250 steps):
      PhysX 0 body / 0 leg-contact terminations; Newton (Isaac Lab's Spot-velocity MJWarp settings) about 120 / 125, the robot
      collapses in the first steps. Newton `num_substeps=4`, stiffer contacts (`ke=1e6`, `kd=1e4`), elliptic cone and
      MuJoCo contacts did not help (105-143). Zero actions (hold default pose) are similar on both (Newton 6 / 27, PhysX 8 / 45),
      so the model, actuators and joints are fine: the PhysX-trained gait does not transfer. The depth camera and ROS 2 run under
      Newton (image quality not checked). Next: fine-tune from this policy on Newton, which needs `sim.physics` as a preset in
      the training cfg (`locomotion_env_cfg.py:419`).
