# System overview

How the parts connect, and what each policy reads and outputs. Paper: `references/main.pdf`. Code paths are under
`source/spot_vslam/spot_vslam/`.

```mermaid
flowchart LR
    subgraph Isaac Lab
        DC[Depth camera 80x60<br/>train_camera, 25 Hz]
        RC[RGB-D camera 320x240<br/>tilted_camera]
        LL[Low-level policy<br/>rl_games, 25 Hz]
        HL[High-level policy<br/>12.5 Hz]
        GT[(GT pose)]
    end
    R2[Ros2Manager]
    ORB[orbslam3_rgbd_node<br/>ORB-SLAM3 RGB-D]
    TSDF[DenseMapManager<br/>TSDF, open3d]
    CV[CuVslamManager<br/>cuVSLAM stereo, in process]
    ORBS[orbslam3_stereo_node<br/>ORB-SLAM3 stereo]

    RC --> R2 -- "/spot0/camera/image_raw, depth, camera_info" --> ORB
    ORB -- "/spot0/orbslam/robot_pose, tracking_state" --> R2
    R2 -- "env.orb_slam_res (SLAM pose)" --> HL
    RC -. "stereo pair (Stereo / cuVSLAM tasks)" .-> CV
    CV -- "env.slam_res (pose + quality signals)" --> HL
    R2 -. "/spot0/camera/right/image_raw" .-> ORBS
    ORBS -. "robot_pose, tracking_state, orbslam/reset" .- R2
    GT -. "training: GT + noise" .-> HL
    HL -- "vx, wz command (EMA)" --> LL
    DC --> LL
    DC -- "5 depth sectors (WarehouseMaze tasks)" --> HL
    LL -- "12 joint targets" --> Robot((Spot))
    RC --> TSDF
    GT -- "pose (default)" --> TSDF
```

## Policies

| | Low level | High level (current) |
| --- | --- | --- |
| Task | `Spot-Paper-WallsSoftMirrorTurn-v0` (`policies/walls_soft_mirror_turn`) | `Spot-Nav-WarehouseMaze-{Depth,cuVSLAM-Depth,cuVSLAM-QualityDepth}-v0` |
| Code | `tasks/locomotion/` | `tasks/navigation/` |
| Input | 353 dims: base lin/ang vel, gravity, joint pos/vel, last action, velocity command, pooled depth, 5 depth stats | 14 dims (A, B) or 17 (C), see below |
| Output | 12 joint position targets | vx ∈ [0, 1] m/s, wz ∈ [−0.4, 0.4] rad/s |
| Goal | — | random start and goal; goal distance grows from 2–6 m to 6–18 m during training |
| Net | [512, 256, 128] ELU | [256, 128] ELU → LSTM 256 (layer norm) → action and value heads |

High-level inputs, in order (needs `SPOT_VSLAM_HL_LSTM=1` for the LSTM, in train, eval and play):

| Inputs | Dims | A | B | C |
| --- | --- | --- | --- | --- |
| Pose x, y, yaw (start frame); goal dx, dy; goal heading error; base vx, vy, wz | 9 | GT pose + 0.01 noise | cuVSLAM pose | cuVSLAM pose |
| cuVSLAM quality: tracked features, their average over ~10 steps, odometry vs loop-closure gap | 3 | — | — | yes |
| Depth sectors: nearest obstacle in 5 columns of the depth image, upper half, clamped at 5 m | 5 | yes | yes | yes |

A = `-Depth` (GT pose), B = `-cuVSLAM-Depth`, C = `-cuVSLAM-QualityDepth` (not trained yet). Training: random mazes and
warehouses, 800 steps per episode, path-distance reward (`docs/DESIGN_DECISIONS.md`). Results:
`docs/PAPER_OUTLINE.md`.

Older high levels, still loadable: the 9-dim `Spot-Nav-Map{A,B}-*` / `HallRacks` MLP policies (12-dim with quality
inputs; Oct 2026 study) and the SB3 `Spot-Paper-high-level-*` (`legacy/high_level/paper_vec_env.py`).

- **The low level reads no real sensors except depth.** Base lin/ang vel, gravity and joint pos/vel come straight
  from the simulator state (as in the original code and Isaac Lab's Spot): no `Imu` sensor, no encoder model (delay,
  resolution, bias, drift). Noise: uniform only (lin/ang vel ±0.1, gravity ±0.05, joint pos ±0.05, joint vel ±0.5;
  in `Spot-Paper-WallsSoftNoise-v0`). Joint pos/vel are close to a real Spot's encoders; base lin
  vel is the furthest from real (an IMU cannot give it; a real robot estimates it from IMU + leg odometry).
- **Pose source of the high level:** A trains on the GT pose, B and C train with one cuVSLAM stereo tracker per env.
  It is one observation parameter (`pose_source="gt" | "slam"`). Depth sectors come from the simulator's depth camera
  in all three. Rewards and success use the simulator's true position.
- In `Spot-Nav-*` the frozen low level runs inside the action term `tasks/navigation/mdp/actions.py`
  (`LowLevelPolicyAction`), which loads the rl_games `.pth` from `$SPOT_VSLAM_LOW_LEVEL_CKPT`.
- **TSDF only builds a map.** `DenseMapManager` (`slam/dense_map.py`) is created only in
  `scripts/high_level/load_high_level.py`; nothing from it goes into any observation. Its pose is GT
  (`--dense_pose_source gt`) or ORB-SLAM3.
- Timing: sim dt 0.002 s, low-level decimation 20 (25 Hz), high-level decimation 2 (12.5 Hz), command EMA α = 0.25.
  `Ros2Manager` publishes images and reads back SLAM poses once per env step, right before the observations.

## Where to measure latency

1. Image render time in Isaac Lab (sim step that produced the image).
2. `Ros2Manager` publishes the image (stamp it here).
3. `orbslam3_rgbd_node` receives it, `TrackRGBD` returns (SLAM processing time).
4. Pose message arrives back in `Ros2Manager` (`env.orb_slam_res`).
5. The high level reads the pose (`tasks/navigation/mdp/observations.py: robot_pose`).

End-to-end delay = 5 − 1. SLAM processing time = inside 3.
