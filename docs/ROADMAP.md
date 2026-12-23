# Roadmap

What is still open, by topic. Finished work is in `HISTORY.md` (same section numbers), results in `EVAL_RESULTS.md`.

## Where we are (2026-12-24)

- **Low level:** done. `walls_soft_mirror_turn` walks without a limp and turns in place. It stays fixed.
- **High level:** A (trained with the true pose) and B (trained with the cuVSLAM pose) are trained with two seeds each.
- **A vs B:** measured on 20 unseen worlds with three starts. Without noise B is ahead with both seeds (clearly only with
  seed 43); with camera noise there is no consistent difference. Reported as an observation.
- **Next:** write up. A third training seed only if the paper needs more than an observation.

## Rules for every experiment

- Change one thing at a time. Keep the low level, task, rewards and training budget fixed unless that is what is tested.
- Compare policies under the same evaluation (worlds, starts, goals, SLAM system, commanded speed).
- Fix the checkpoint and the test before the runs.

## Paper comparisons

| # | Comparison | Varied | Status | Section |
| --- | --- | --- | --- | --- |
| 1 | Low level: old vs. new reward | literal Eqs. 2-6 / Isaac Lab Spot functions | measured; one table left | 1 |
| 2 | Low level: training terrain | reference / rough / obstacles / walls | done | 1 |
| 3 | Low level: depth and sensor noise | without / with noise | done (small check) | 1 |
| 4 | ORB-SLAM3 vs. cuVSLAM | SLAM system (IMU / Kalman filter optional) | one drive per map; benchmark open | 2, 3 |
| 5 | High level with different SLAM | GT / ORB-SLAM3 / cuVSLAM | done for the Oct policies, not for the current ones | 4 |
| 6 | High level: pose source in training (A / B) | GT / cuVSLAM | done, two seeds | 5 |

## 1. Low level

- [ ] Comparison 1, old vs. new reward: old results come from the original paper; new from `gait_check.py` at the
      same commanded speeds (gait pattern, speed error, falls). Rows for the new reward exist (`docs/low_level_reward.md`);
      still to do: put the paper's numbers next to them at the same commands.

## 2. SLAM benchmark

- [ ] Offline benchmark on the recorded data: ORB-SLAM3 vs. cuVSLAM with matched camera inputs and IMU use. evo
      ATE/RPE, tracking failures, recovery.
- [ ] Online benchmark with the same fixed policy: total latency (image capture → pose used by the policy), SLAM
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

## 4. High level with different SLAM

Same low level, same high level (A), same maps and start / goal.

- [ ] Pose source in `Spot-Nav-*-Play`: GT / ORB-SLAM3 / cuVSLAM / cuVSLAM + IMU (+ Kalman filter if section 3 adds
      one). During GT runs keep SLAM running in the background so the compute load matches.
- [ ] Measure per pose source: success %, collisions, steps, time (Table 9), pose error (evo), tracking failures,
      latency, CPU/GPU/RAM (Tables 7-8).

## 5. Training with SLAM in the loop

- [ ] Optional: a third training seed for A and B (`scripts/tools/train_autoresume.sh`, then
      `scripts/tools/eval_new_worlds.sh` with `RUN_SEED` 42, 2 and 3). Nothing else on the GPU meanwhile.
- [ ] Optional: the current policies on Maps A and B.
- [ ] Low value now: A vs B on the 23-run set (`run_eval_set.sh` cannot pass `--cam_noise`). The 20-world test with three
      starts replaced it.
- [ ] Optional, not tested: more cuVSLAM trackers (`--num_envs` above 16).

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
