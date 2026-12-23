# Roadmap

What to build next, in rough order. Tick items off as they land. Each bigger item gets its own design note when we
start it. Background: our proposal (cuVSLAM, SLAM benchmark, Kalman filter, depth noise, tracking signals in the
high-level observation, goal observation, hopping gait) and the advisor's feedback on it.

**The baseline is done and removed** (2026-10-26): `rl_vslam_v0` code is in commit `ea31fd0` (tag
`baseline/rl-vslam-v0`), its results archived outside the repo. The current work is the high level on warehouse + maze worlds (follow-up at the end
of section 5; see `docs/SYSTEM.md`):

| | Task | Policy | Reward |
| --- | --- | --- | --- |
| Low level | `Spot-Paper-v0` (`tasks/locomotion/config/spot/paper_env_cfg.py`) | 353-dim obs (80x60 depth), [512, 256, 128] ELU | Table 3 weights, Isaac Lab Spot functions + Eq. 5 wall (`docs/low_level_reward.md`) |
| High level (current, Nov 2026) | `Spot-Nav-WarehouseMaze-*` (`tasks/navigation/`), `SPOT_VSLAM_HL_LSTM=1` | 14 inputs (pose, goal, velocity, depth sectors), [256, 128] + LSTM 256 | path-distance progress + success, standing, action-change, contact and fall costs (ours) |

Rules for every experiment: change one thing at a time. Keep the low-level policy, task, rewards and training
budget fixed unless that is what is being tested. Compare policies under the same evaluation (same maps, start/goal,
SLAM system, commanded speed).

## Paper plan

| # | Comparison | Fixed | Varied | Section |
| --- | --- | --- | --- | --- |
| 1 | Low level: old vs. new reward | terrain, obs | literal Eqs. 2-6 (results in the original paper, no retrain) vs. Isaac Lab Spot functions | 1 |
| 2 | Low level: training terrain | reward, PPO, budget | paper terrain / rough / obstacles | 1 |
| 3 | Low level: depth noise | reward, PPO, terrain | without / with depth noise | 1 |
| 4 | SLAM: ORB-SLAM3 vs. cuVSLAM (± IMU / Kalman filter) | recorded data, policy | SLAM system | 2, 3 |
| 5 | High level with different SLAM | low level, high level, maps | GT / ORB-SLAM3 / cuVSLAM / cuVSLAM + IMU | 4 |
| 6 | High level: pose source in training (A/B) | low level, task, reward, budget | GT / cuVSLAM | 5 |

Proposal items → sections: 1 cuVSLAM → 2; 2 benchmark (evo) → 2; 3 Kalman filter / IMU → 3; 4 depth noise → 1;
5 tracking signals → 5 (dropped 2026-11-30); 6 goal observation → 0 (done); 7 hopping gait → 1.

**Next steps (current work):** the A / B result under camera noise is mixed (five worlds and 20 new worlds), and B
retrained with camera noise 5 is worse than A and B (2026-12-08). Second training seed and three starts per world are done
(2026-12-23): no noise B ahead with both seeds, noise 5 no consistent difference. Open: a third training seed, only if the
paper needs more than an observation.
Details at the end of section 5. Sections 0-4 are earlier work and the wider backlog.

## 0. Baseline, up to E0 (done)

- [x] Code, settings and trained policies saved (tag `baseline/rl-vslam-v0`, commit `ea31fd0`); removed from the repo on 2026-10-26.
- [x] System diagram and each policy's inputs/outputs: `docs/SYSTEM.md` (keep it up to date).
- [x] Goal information in the high level (proposal item 6): the paper high level gets goal dx, dy and heading error,
      one fixed start/goal per map (`assets/maps.py`), reward for progress toward the goal. This is a task change
      vs. `rl_vslam_v0` (no goal), documented in `docs/SYSTEM.md`.
- [x] High level as a manager-based env (`Spot-Nav-*`): frozen low level in `LowLevelPolicyAction`, goal as a command
      term, pose as an observation term with `pose_source="gt" | "slam"`, rl_games trainer.
- [x] Map A / B training is a memory test (fixed start and goal): the Map A policy reaches Map A 100 % and Map B 0 %.
      Condition A is now `policies/nav_hall_racks` (`Spot-Nav-HallRacks-v0`: random mazes + halls with wall rows,
      doorways, shelves and open racks; Table 9 protocol with GT pose: Map A 94 %, Map B 62 % with random starts, see
      `docs/PAPER_OUTLINE.md` E5). Map B's fixed start still sticks inside the rack (posts 0.6 m apart); a tight-rack
      version is optional and not needed for section 4.
- [x] Paper policies trained: low level `Spot-Paper-v0`, high level with GT pose (condition A).
- [x] E0, the current system measured: latency, pose error, tracking failures, CPU/GPU, navigation (Table 9),
      GT vs. SLAM pose with TSDF on and off. TSDF only builds a map; it does not feed control.
- [x] E0 redone 2026-10-13 (`output/paper_tables_e0_new/`): WallsSoft low level, same SB3 high level (trained on an
      older low level), ORB-SLAM3 RGB-D, 100 m far clip, start facing the goal. Success A 0 → 40 %, B 0 → 60 %;
      collisions 1 → 67 (A) / 39 (B); load unchanged (~6 FPS, +VSLAM +2 % CPU). Pose error 0.2 → 2-3.5 m: the old
      robot barely moved (stuck at the start), the new successful runs drift 4-7 m over the full path. Redo with a
      high level retrained on the new low level and with stereo SLAM; GPU and SLAM delay are still not logged.

## 1. Low level: fix the gait, then compare (proposal items 4, 7; paper comparisons 1-3)

The paper low level hopped in place. A hopping body shakes the camera and would hurt every SLAM measurement, so this
comes first. Details and result tables: `docs/low_level_reward.md`.

- [x] Diagnose (`scripts/tools/gait_check.py`): the policy trots in place and never moves. The literal Eq. 3 gait
      indicator (weight 12) pays more than speed tracking.
- [x] Reward switched to Isaac Lab's Spot functions (Eqs. 2-4, 6), same Table 3 weights; PPO settings match Isaac
      Lab's Spot (no action clipping, separate critic, no normalization, 20000 iterations).
**The five low-level policies used for comparisons 1-3 (decided 2026-10-12):**

| Policy | Role | Task / run | Status |
| --- | --- | --- | --- |
| Old paper | the paper with Eqs. 2-6 taken literally (trots in place) | `spot_paper_ppo/2026-10-05_16-01-15` (no longer loads; old network) | done |
| `paper-isaaclab-reward-reproduce` | the reference's settings: Table 3 weights on Isaac Lab's Spot rewards, Isaac Lab PPO and defaults, paper terrain | `Spot-Paper-v0`, `spot_paper_ppo/2026-10-08_11-08-43` | done |
| WallsSoft | ours, the main policy: speed and turn fixes, wall terrain, wall contact = penalty (no termination) | `Spot-Paper-WallsSoft-v0`, fine-tuned from `2026-10-12_01-26-58` ep 12000 → `2026-10-12_12-50-26` ep 14000 | done (turns right weaker: 20-80 % of the command) |
| Rough | ours, other terrain (Isaac Lab's Spot terrain), same reward as WallsSoft but contact ends the episode | `Spot-Paper-Rough-v0`, `2026-10-12_18-25-42` ep 12000 | done |
| WallsSoft + noise | WallsSoft with noise on every sensor (comparison 3): Isaac Lab's Spot joint / IMU noise, depth range noise, missing pixels, edge dropout | `Spot-Paper-WallsSoftNoise-v0`, from the same ep 12000 → `2026-10-13_11-29-20` ep 14000 | done (tracks well with noise, drifts without; pitch rate ~2x WallsSoft; left turns now weaker) |
| WallsSoft + even trot | WallsSoft + `diagonal_duty` penalty: every policy limps (FL+HR down 75 %, FR+HL 25 %; hind left leg stamps), see `docs/low_level_reward.md` | `Spot-Paper-WallsSoftSym-v0`, fine-tuned from WallsSoft ep 14000 → `2026-10-14_22-23-23` ep 16000 | trained: limp 74/27 → 65/36 %, but turning weaker (wz 0.4 → 0.09); from scratch → `2026-10-15_17-39-13` ep 14000: 8 Hz four-foot shuffle, no trot; neither adopted |
| WallsSoft + trot shape | WallsSoft + `foot_duty` (each foot ~50 % down, −5) + `short_swing` (swings ≥ 0.2 s, −30 per touchdown) | `Spot-Paper-WallsSoftTrot-v0`, fine-tuned from WallsSoft ep 14000 → `2026-10-16_09-01-40` ep 17000 | trained: duty 71/24 → 60/35 %, turning not better, training reward fell; not adopted |
| WallsSoft + mirror loss | WallsSoft reward, PPO with a left-right mirror loss (Mittal et al. 2024) | `Spot-Paper-WallsSoftMirror-v0`, WallsSoft ep 14000 → `2026-10-16_15-41-52` ep 18000 → `2026-10-16_19-10-05` ep 21000 → `policies/walls_soft_mirror/` | done: limp gone (feet 48-53 % down), reward ~195; turning in place weak (rarely commanded in training) |
| Mirror + turn in place | WallsSoftMirror with 20 % turn-in-place commands (vx = 0, \|wz\| 0.1-0.4; `mdp.TurnInPlaceVelocityCommandCfg`) | `Spot-Paper-WallsSoftMirrorTurn-v0`, fine-tuned from `policies/walls_soft_mirror` ep 21000 → `2026-10-16_23-38-11` ep 24000 → `policies/walls_soft_mirror_turn/` | done: turns in place (0.4 → 0.3-0.6), no limp; 0.2 turns weak, some envs stuck on obstacles. Now the navigation low level (`LOW_LEVEL_TASK`); high level to retrain |

`rl_vslam_v0` was removed from the repo (2026-10-26) and is not used in our paper: the baseline is the numbers reported in the original
paper (a rerun here would differ anyway), and the high level is retrained on the chosen low level.

Main comparison: `paper-isaaclab-reward-reproduce` vs. WallsSoft (reward and terrain changes as one package). The paper terrain is not retrained
with our reward: flat-floor training already failed near Map A's walls.

- [x] Train `Spot-Paper-v0` and check it with `gait_check.py`. If it still hops or tracks poorly, change one reward
      term at a time (Unitree / legged_gym rewards as reference).
- [ ] Comparison 1, old vs. new reward: old results come from the original paper; new from `gait_check.py` at the
      same commanded speeds (gait pattern, speed error, falls). Rows for the new reward exist (`docs/low_level_reward.md`);
      still to do: put the paper's numbers next to them at the same commands.
- [x] Comparison 2, training: `Spot-Paper-Rough-v0` (`policies/rough`) and `Spot-Paper-Obstacles-v0` (`2026-10-10_07-00-46`
      ep 8000, only in `logs/`) are trained. Not a pure terrain study: the policies come from different reward revisions
      (paper settings: before the speed and turn fixes; Obstacles: turn fix; Rough: both), see `docs/low_level_reward.md`.
- [x] Comparison 2, evaluation (2026-10-26): policies paper / rough / obstacles / WallsSoft on the paper, rough, obstacles
      and walls terrain, `gait_check.py`: `docs/EVAL_2026-10-26.md` section 1. WallsSoft has 0 resets everywhere; obstacles has 48
      on its own terrain.
- [x] Comparison 3, training: `Spot-Paper-WallsSoftNoise-v0` (`policies/walls_soft_noise`): Isaac Lab's Spot joint / IMU
      noise, depth range noise, missing pixels, edge dropout. A variant of WallsSoft (the chosen terrain), not of the best
      of comparison 2.
- [x] Comparison 3, evaluation with and without noise (2026-10-26): `docs/EVAL_2026-10-26.md` section 2. Noise did not hurt
      WallsSoft, and WallsSoftNoise was not better with noise on (one episode per command, a small check).
- [x] Pick the low level for everything below (checked 2026-10-26): `walls_soft_mirror_turn` (`LOW_LEVEL_TASK`), 353-dim
      observation kept; high level `nav_hall_racks` (condition A) trained on it. The training run does not record the low-level
      checkpoint (env var), so "trained on it" rests on the README and the dates.

## 2. cuVSLAM and the SLAM benchmark (proposal items 1, 2; paper comparison 4)

Goal: shorter perception delay and less CPU than ORB-SLAM3.

- [x] Sensor dataset recorded (2026-10-26, `scripts/slam/record_dataset.sh`, Map A and B, see `docs/cuvslam.md` "Dataset"): RGB, right image, depth, GT pose. No IMU yet (next item), stamps are not sim time.
- [x] cuVSLAM wrapper written (`slam/cuvslam_manager.py`, design in `docs/cuvslam.md`): in-process, RGB-D like
      ORB-SLAM3, loop closure on, one tracker per env, pose + tracking state + feature count + track time.
      Tasks `Spot-Nav-Map{A,B}-cuVSLAM-Play-v0`.
- [x] First run and frame check (`scripts/slam/cuvslam_frame_check.py`): pose follows GT in sign and scale.
- [x] Odometry jumps (RGB-D, `docs/cuvslam.md` frame check 2): cause not found in RGB-D; switched to stereo (frame
      check 3: 0.27 m mean error, no jumps). ORB-SLAM3 gets a stereo node too, for the same input.
- [x] First live comparison, stereo, one drive start → goal on Map A (`cuvslam_frame_check.py --to_goal`, evo;
      `docs/cuvslam.md`): cuVSLAM APE 0.57 m, ORB-SLAM3 3.4-5.0 m. Still to do: more runs, Map B, IMU (below).
- [ ] Offline benchmark on the recorded data: ORB-SLAM3 vs. cuVSLAM with matched camera inputs and IMU use. evo
      ATE/RPE, tracking failures, recovery.
- [ ] Online benchmark with the same fixed policy: total latency (image capture → pose used by the policy), SLAM
      time per frame, CPU/GPU. Check whether sharing the GPU with Isaac Lab becomes the new bottleneck.

## 3. IMU and Kalman filter (proposal item 3; paper comparison 4)

- [ ] IMU in simulation: Isaac Lab's `Imu` sensor on the body (or the camera mount), or a ZED camera through the
      Stereolabs Isaac Lab integration (stereo + IMU, as on the real camera). Pick one in the design note.
- [ ] Later, optional (sim-to-real): low-level inputs from sensors instead of sim state (`docs/SYSTEM.md`): gyro and
      gravity from the `Imu` sensor with bias / drift, base lin vel estimated or dropped, encoder delay. Changes the
      observation, so the low level must be retrained.
- [ ] First test cuVSLAM's own visual-inertial mode on the recorded data (evo, tracking failures, recovery).
- [ ] Only then decide whether an extra Kalman filter is needed: which problem it solves (e.g. pose gaps when tracking
      is lost, delay between SLAM poses) and which measurements it fuses (SLAM pose, IMU, leg odometry). If yes,
      compare with and without it with evo and the same runs.

## 4. High level with different SLAM (paper comparison 5)

Same low level, same high level (condition A), same maps (A, B) and start/goal.

- [x] SLAM resets cleanly between episodes (2026-10-25). The C++ node already restarted its map frame on `orbslam/reset`
      (`have_origin_`); the Python side never sent it (`Ros2Manager.reset()` had it commented out since the first upload), so
      after an env reset the pose jumped. Now `Ros2Manager.reset()` marks the env: no frame goes out in the reset step (the camera
      still shows the old view), the reset message goes out with the next fresh frame, and poses / "tracking" states of the old
      map (before the message, or stamped before it) are dropped. `Spot-Nav-MapA-Play-v0`, 1 env, 3 episodes of 120 steps:
      SLAM-vs-GT error in the first 15 tracked steps of episodes 2 and 3: 4.2 / 4.6 m before, 0.34 / 0.36 m after. Table 9
      (`run_navigation_test.sh`) still restarts ORB-SLAM3 for every run; that stays the protocol.
- [ ] Pose source in `Spot-Nav-*-Play`: GT / ORB-SLAM3 / cuVSLAM / cuVSLAM + IMU (+ Kalman filter if section 3 adds
      one). During GT runs keep SLAM running in the background so the compute load matches.
- [ ] Measure per pose source: success %, collisions, steps, time (Table 9), pose error (evo), tracking failures,
      latency, CPU/GPU/RAM (Tables 7-8).

## 5. Training with SLAM in the loop (paper comparison 6, main experiment)

Question: does a high level trained with the SLAM pose navigate better under SLAM than one trained with the true pose?

The tracking-quality inputs (condition C, proposal item 5) were dropped from the paper on 2026-11-30. Their code and
task ids remain in the repo.

- [x] Many envs with SLAM in the loop need one tracker per env (easier with in-process cuVSLAM).
- [x] Train two high-level policies with the same low level, task and reward (Oct 2026 study, MLP):
  - [x] A: GT pose (section 1's retrained high level): `policies/nav_hall_racks`, control `ctrl_A` with B's budget (`docs/PAPER_OUTLINE.md`).
  - [x] B (done 2026-10-21, results in `docs/PAPER_OUTLINE.md` "A / B, final"): SLAM pose (`pose_source="slam"`, with cuVSLAM). Task `Spot-Nav-HallRacks-cuVSLAM-v0`
        (2026-10-20): HallRacks worlds, one cuVSLAM stereo tracker per env (16), fine-tuned from `policies/nav_hall_racks`
        (epoch 7500). Smoke test: 5 epochs run, 62 fps (about 18 s per epoch, 2.4x slower than without SLAM), reward
        -2 -> 29 (GT run: 32-35). First test: 300 epochs (`--max_iterations 7800`, about 1.5 h), then Table 9 with
        random starts (`eval_nav_protocol.py --jitter_xy 0.5 --jitter_yaw 0.5`) against A.
        **First attempt failed (2026-10-20):** 300 epochs in the plain grey worlds gave Map A 7/16, Map B 4/16 (A policy
        with cuVSLAM: 16/16, 7/16), and the policy also failed with GT pose. Cause: cuVSLAM could not track the plain
        grey, dark walls (median error 8.8 m, 83 % of the steps above 1.5 m), so B trained on a wrong pose. Fix: textured
        terrain and light in the B training task (median 0.23 m, 5 % above 1.5 m); GT tasks are unchanged.
- [x] Evaluate A and B with the same SLAM system and scenarios (cuVSLAM, see PAPER_OUTLINE).
- [x] (2026-10-26) Also evaluate B with ORB-SLAM3 poses (`-Play` / `-Stereo-Play`) and with GT poses, no retraining
      (`docs/EVAL_2026-10-26.md` sections 4-5): does a policy trained on one SLAM carry over to another? ORB-SLAM3 is not
      used for training: it runs as one ROS 2 process for one robot, so it cannot give each of the parallel envs its own
      tracker.

**Follow-up (Nov 2026), warehouse + maze worlds with an LSTM high level** (`docs/PAPER_OUTLINE.md`, "A / B on warehouse +
maze"):

- [x] A (GT pose) trained and saved: `policies/nav_lstm_ep7400` / `_ep7460`, 19/23 with the true pose.
- [x] B (cuVSLAM) trained to epoch 7500: 15/23 with cuVSLAM, saved as `policies/nav_lstm_cuvslam_ep7500`.
- [x] cuVSLAM drift measured in the training worlds: it almost never drifts there.
- [x] Camera noise option (`eval_nav_protocol.py --cam_noise`, `CuVslamManagerCfg.image_noise_std`).
- [x] (2026-11-30) A and B with the cuVSLAM pose, 15 runs, A vs B: no noise 11/15 vs 10/15, noise 5: 3/15 vs
      10/15, noise 15: 6/15 vs 4/15. Mixed: no robust advantage of B.
- [x] (2026-11-30) Noise 5 with three noise sequences: A 11/45, B 22/45; 9 of the 11 extra successes from one world.
      (Correction 2026-12-23: this and the 15-run test have one start per world, not three.)
- [x] (2026-12-01) 20 new worlds (maze and warehouse seeds 11-20), A vs B: no noise 13/20 vs 14/20, noise 5: 8/20 vs
      10/20. No clear difference.
- [x] (2026-12-08) Retrain B with camera noise 5 (`Spot-Nav-WarehouseMaze-cuVSLAM-Noise5-Depth-v0`, otherwise as B;
      7500 epochs in 7 days, 12 launches), evaluated on seeds 11-20 under the rule set before training: epoch 7500, not
      picked on seeds 11-20; epochs 7400 and 7460 added afterwards as a spread only. Success of 20 without noise / at noise
      5: epoch 7500 11 / 4, 7400 8 / 3, 7460 8 / 1; A 13 / 8, B 14 / 10. Worse than A and B at both levels
      (`policies/nav_lstm_cuvslam_noise5_ep7500`, `docs/PAPER_OUTLINE.md` "B trained with camera noise 5").
- [ ] The comparison on the full 23-run set (`run_eval_set.sh` cannot pass `--cam_noise` yet).
- [x] Second training seed for A and B (asked by Jaesik, 2026-12-10), rules set before training
      (`docs/PAPER_OUTLINE.md` "Second training seed"): seed 43, epoch 7500 for both, the same 20 worlds and starts
      (`scripts/tools/eval_new_worlds.sh`), noise 0 and 5. Train one after the other with
      `scripts/tools/train_autoresume.sh`, with nothing else on the GPU (a second GPU job made cuVSLAM fail to start:
      `CUSOLVER_STATUS_INTERNAL_ERROR`). Done 2026-12-19: no noise A 6/20 vs B 16/20 (A43 fails every warehouse,
      also with the GT pose), noise 5: 7 vs 7; the seed-42 pattern at noise 5 (B better in mazes, worse in warehouses)
      reversed. `policies/nav_lstm_{gt,cuvslam}_s43_ep7500`.
- [x] (2026-12-23) Three starts per world, 20 worlds, A vs B of 60: no noise 38 vs 43 (seed 42), 19 vs 46 (seed 43);
      noise 5: 30 vs 28, 16 vs 27 (`docs/PAPER_OUTLINE.md` "Several starts per world: results").
- [x] (2026-12-23) Fixed: `eval_nav_protocol.py --run_seed` did not change the start (rl_games reseeded with the yaml
      seed). Older tests with several run seeds used one start per world.
- [ ] Optional, not tested: more cuVSLAM trackers (`--num_envs` above 16).

## Engineering backlog

- [x] One shared base config (2026-10-07): `tasks/locomotion/locomotion_env_cfg.py` + `config/spot/{paper,baseline_v0}_env_cfg.py`.
      Every kept task's resolved config was checked identical before/after, except intended changes. Dropped task
      ids are still in tag `baseline/rl-vslam-v0`.
- [x] `Spot-test180-v0` uses a generated flat floor (was a missing `default_ground_plane.usda`).
- [x] The manager-based `Spot-Nav-*` has no zero-command bug (the SB3 wrapper left Isaac Lab's velocity command
      generator running, ~5 % zero commands).
- [x] Spawn outside the warehouse in terrain-generator envs: no task mixes a terrain grid with the warehouse any more
      (map tasks: one map copy per env; `Spot-test180-v0`: one flat
      tile, robot at (0, 0)). If a grid task gets an arena, shrink the spawn area; don't scale the warehouse.
- [x] "RL only" runs (`--no_ros2`) attached `Ros2Manager` anyway, because the task cfg still had `ros2` set: `build_low_level`
      now clears `cfg.ros2` (2026-10-25). The Tables 7-8 "RL only" rows were measured before this fix.
- [x] open3d==0.19.0, pandas and psutil declared in `pyproject.toml`, `uv.lock` updated (open3d 0.20 breaks TSDF).
- [x] Arena as a parameter: already is one for the map tasks (`PAPER_MAPS[...].usd_path` under `{ENV_REGEX_NS}/Maze`; `scene.maze = None`
      drops it). Only `Spot-test180-v0` (`/World/EnvWalls`) names the
      warehouse directly; left as it is.
- [x] Lighting measured 2026-10-25 (one SLAM frame after 30 steps): `Spot-test180-v0` (dome 3000) mean grey 162, Map A Play
      (sky light 750 + warehouse lights) mean 112; 0.0 % pixels at 250 or above in both, 0.0-0.1 % at 10 or below. No clipping, so no
      change (B was trained and evaluated under this light).
- [x] Map A shows sky in the SLAM camera: not a missing roof (`warehouse.usd` has a roof and 9 m walls facing in);
  the SLAM camera's far clip was 10 m, so the far walls and the roof were cut. SLAM cameras now clip at 100 m
  (`SLAM_PINHOLE_CFG`; rl_vslam_v0 keeps 10 m). Earlier frame checks and replays used the 10 m clip.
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
- [x] ROS 2 topic prefixes and names: Python takes them from `slam/ros2_manager.py` (`TOPIC_PREFIX`, `ORB_*_TOPIC`); the explicit
      `topic_prefix="/spot"` in 5 configs is gone. The C++ node and the launch files cannot import them: comments say they must match.
- [x] One ORB-SLAM3 pose subscriber (2026-10-25): `Ros2Manager` subscribes (pose, state, optional `local_pc` via
      `enable_local_pc()`), `OrbSlamSubscriberManager` only copies its caches to the GPU (same buffers). `env.orb_slam_res` is
      unchanged and `local_pc` is off unless the slam_test subscriber asks, so the rl_vslam_v0 tables need no re-measurement.
      The `slam/test_*.py` scripts also built a second subscriber and never enabled cameras (Isaac Lab 3.0): both fixed.
- [x] `scripts/slam/test_nav2_loop.py` / `test_vslam.py`: `--task` is unused (they build `SlamTestEnvCfg`), default now `Spot-test180-v0`.
- [x] Height scanner removed from the base scene (default `None`); the `rl_vslam_v0` configs that set it were removed on 2026-10-26.
