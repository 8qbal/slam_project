"""A vs B at many checkpoints: the 20 evaluation worlds in one simulation, with the cuVSLAM pose.

``scripts/tools/eval_new_worlds.sh`` runs one world per process (about 3 min each), too slow for many checkpoints. Here
every env is one of its worlds (mazes 11-20 and warehouses 11-20, same layouts, starts 1-3 and goals, 900 steps,
contacts do not end a run), so 20 runs take one episode, about 5 min. The image noise is drawn differently and rendering
differs a little, so single runs can end differently from the reported ones.

    SPOT_VSLAM_HL_LSTM=1 SPOT_VSLAM_LOW_LEVEL_CKPT=policies/walls_soft_mirror_turn/model.pth \\
        uv run --no-sync python scripts/analysis/eval_checkpoints.py \\
            --policy A43e6900=<file.pth> --starts 1 2 --noise 0 5

Writes <out>/<name>_s<noise>_start<k>.npz (position on the tile, SLAM error, distance to the goal per step and env).
Finished files are skipped, so it can be started again.
"""

import argparse
import os
import time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--policy", nargs="+", required=True, help="NAME=checkpoint.pth")
p.add_argument("--starts", type=int, nargs="+", default=[1])
p.add_argument("--noise", type=float, nargs="+", default=[0.0])
p.add_argument("--out", default="output/checkpoints_ab")
p.add_argument("--max_steps", type=int, default=900)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.enable_cameras = a.headless = True
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper  # noqa: E402

from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import spot_vslam.tasks  # noqa: E402,F401
from spot_vslam.tasks.navigation.mdp import maze, warehouse  # noqa: E402

TASK = "Spot-Nav-WarehouseMaze-cuVSLAM-Depth-v0"
WORLDS = [("maze", s) for s in range(11, 21)] + [("wh", s) for s in range(11, 21)]
ROWS, COLS, SIZE = 4, 5, (20.0, 24.0)
MAZE = 12.0  # the 4 x 4 evaluation maze, in the south-west corner of its tile
N = len(WORLDS)
order = iter(WORLDS)


def next_world(difficulty, cfg):
    """Isaac Lab builds the tiles row by row, so tile k is WORLDS[k]."""
    kind, seed = next(order)
    if kind == "wh":
        return warehouse.warehouse_terrain(difficulty, warehouse.WarehouseTerrainCfg(seed=seed, size=SIZE))
    meshes, _ = maze.maze_terrain(difficulty, maze.MazeTerrainCfg(cells=4, seed=seed, loop_prob=0.3, size=(MAZE, MAZE)))
    return meshes, np.array([SIZE[0] / 2, SIZE[1] / 2, 0.0])


def nominal(kind, seed):
    """Start and goal in the tile corner frame."""
    if kind == "wh":
        (x, y, _), (gx, gy) = warehouse.warehouse_task(seed, 1, SIZE)
        return (x + SIZE[0] / 2, y + SIZE[1] / 2), (gx + SIZE[0] / 2, gy + SIZE[1] / 2)
    return (1.5, 1.5), (MAZE - 1.5, MAZE - 1.5)


START, GOAL = (torch.tensor(v, device="cuda:0") for v in zip(*(nominal(*w) for w in WORLDS)))
# start offset (x, y, yaw) of starts 1-3 of the reported evaluation (RUN_SEED 42, 2, 3), the same in every world
JITTER = {1: (0.113, -0.4899, -0.0175), 2: (-0.0746, 0.3305, 0.165), 3: (0.3167, -0.2953, -0.0207)}
jitter = torch.zeros(3, device="cuda:0")


def reset_fixed(env, env_ids):
    """Env i on tile i, at the evaluation start plus this condition's jitter."""
    terrain, robot = env.scene.terrain, env.scene["robot"]
    row, col = env_ids // COLS, env_ids % COLS
    terrain.env_origins[env_ids] = terrain.terrain_origins[row, col]
    corner = terrain.terrain_origins[row, col][:, :2] - torch.tensor(SIZE, device=env.device) / 2
    d = GOAL[env_ids] - START[env_ids]
    yaw = torch.atan2(d[:, 1], d[:, 0]) + jitter[2]
    pos = torch.zeros(len(env_ids), 3, device=env.device)
    pos[:, :2] = corner + START[env_ids] + jitter[:2]
    pos[:, 2] = robot.data.default_root_pose.torch[env_ids, 2]
    zero = torch.zeros_like(yaw)
    pose = torch.cat([pos, quat_from_euler_xyz(zero, zero, yaw)], dim=-1)
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids
    )
    goal = env.command_manager.get_term("goal")
    goal.goal_w[env_ids] = goal.final_goal_w[env_ids] = corner + GOAL[env_ids]


cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=N)
cfg.episode_length_s = (a.max_steps + 1) * 0.08
# what the one-world Play tasks of the evaluation set differently from the training task
cfg.scene.sky_light.spawn.intensity = 1500.0
cfg.actions.pre_trained_policy.low_level_observations.enable_corruption = False
cfg.curriculum = None
cfg.terminations.bad_orientation = cfg.terminations.base_too_low = None
cfg.rewards.fall = cfg.rewards.progress = None  # they need the terms above / the path field; rewards are not used
cfg.events.reset_base.func, cfg.events.reset_base.params = reset_fixed, {}
gen = cfg.scene.terrain.terrain_generator
sub = gen.sub_terrains["warehouse"]
sub.proportion, sub.function, sub.flat_patch_sampling = 1.0, next_world, None
gen.sub_terrains = {"warehouse": sub}
gen.size, gen.num_rows, gen.num_cols = SIZE, ROWS, COLS
agent_cfg = load_cfg_from_registry(TASK, "rl_games_cfg_entry_point")
env = RlGamesVecEnvWrapper(gym.make(TASK, cfg=cfg), "cuda:0", float("inf"), 1.0)
vecenv.register("IsaacRlgWrapper", lambda name, num_actors, **kw: RlGamesGpuEnv(name, num_actors, **kw))
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: env})
agent_cfg["params"]["config"]["num_actors"] = N
runner = Runner()
runner.load(agent_cfg)
u = env.unwrapped
cmd = u.command_manager.get_term("goal")
player = runner.create_player()
os.makedirs(a.out, exist_ok=True)


def run(noise, start):
    jitter[:] = torch.tensor(JITTER[start])
    u.cuvslam_manager.cfg.image_noise_std = noise
    u.cuvslam_manager.noise_rng.manual_seed(start)
    torch.manual_seed(start)
    with torch.inference_mode():
        obs = env.reset()
    obs = obs["obs"] if isinstance(obs, dict) else obs
    player.reset()
    _ = player.get_batch_size(obs, 1)
    player.init_rnn()
    corner = u.scene.terrain.env_origins[:, :2] - torch.tensor(SIZE, device="cuda:0") / 2
    done = torch.zeros(N, dtype=torch.bool, device="cuda:0")
    success = done.clone()
    log = {k: [] for k in ("xyyaw", "err", "dist", "live")}
    for _ in range(a.max_steps):
        xy, yaw = cmd.gt_pose_w()
        err = (u.slam_res["pose_xyyaw"][:, :2] - cmd.gt_pose_start_frame()[:, :2]).norm(dim=1)
        for k, v in zip(log, (torch.cat([xy - corner, yaw[:, None]], 1), err, cmd.distance(), ~done)):
            log[k].append(v.cpu().numpy())
        with torch.inference_mode():
            obs, _, dones, _ = env.step(player.get_action(player.obs_to_torch(obs), is_deterministic=True))
        obs = obs["obs"] if isinstance(obs, dict) else obs
        success |= u.termination_manager.get_term("goal_reached").bool() & ~done
        done |= dones.bool()
        if done.all():
            break
    return success.cpu().numpy(), {k: np.stack(v) for k, v in log.items()}


for start in a.starts:  # all checkpoints of one start first: a stopped run still compares them fairly
    for spec in a.policy:
        name, ckpt = spec.split("=", 1)
        player.restore(ckpt)
        for noise in a.noise:
            f = f"{a.out}/{name}_s{noise:g}_start{start}.npz"
            if os.path.exists(f):
                continue
            t0 = time.time()
            ok, log = run(noise, start)
            live = log["live"]
            err = (log["err"] * live).sum(0) / live.sum(0)
            np.savez_compressed(
                f, success=ok, kind=[w[0] for w in WORLDS], seed=[w[1] for w in WORLDS], goal=GOAL.cpu().numpy(),
                checkpoint=ckpt, **log,
            )  # fmt: skip
            print(
                f"CKPT {name} s{noise:g} start{start}: maze {ok[:10].sum()}/10 wh {ok[10:].sum()}/10"
                f" median mean SLAM error {np.median(err):.2f} m, {time.time() - t0:.0f} s",
                flush=True,
            )
env.close()
app.close()
