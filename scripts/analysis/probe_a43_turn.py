"""Why does A43 miss the goal aisle? Controlled warehouse runs with the ground-truth pose (no SLAM at all).

Many envs in one simulation, on the 10 evaluation warehouses (seeds 11-20) plus 10 more (21-30). The goal is one aisle
to the left or to the right of the start, half and half, so the side is not tied to the world. Every condition
gets the same worlds, starts and goals. A condition is one of:

  NAME            the policy with its mean action, as in the evaluation
  NAME~           with sampled actions, as during training
  NAME|mirror     inputs mirrored left-right and the turn command mirrored back: a left goal looks like a right goal
  NAME|turn3      the turn command multiplied by 3 (still limited to the normal range)
  NAME1>NAME2     NAME1 drives until the robot is in the back cross aisle, then NAME2 takes over
                  (its LSTM saw the whole run)

    SPOT_VSLAM_HL_LSTM=1 SPOT_VSLAM_LOW_LEVEL_CKPT=policies/walls_soft_mirror_turn/model.pth \\
        uv run --no-sync python scripts/analysis/probe_a43_turn.py \\
            --conditions A42 A43 "A43|mirror"

Writes <out>/<condition>.npz with, per step and env, the position on the tile, the 14 inputs and the actions.
"""

import argparse
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--conditions", nargs="+", required=True)
p.add_argument("--policy", nargs="*", default=[], help="extra policies, NAME=checkpoint.pth")
p.add_argument("--out", default="output/a43_probe")
p.add_argument("--num_envs", type=int, default=64)
p.add_argument("--max_steps", type=int, default=900)
p.add_argument("--start_seed", type=int, default=1)
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.enable_cameras = a.headless = True
app = AppLauncher(a).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper  # noqa: E402

from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import spot_vslam.tasks  # noqa: E402,F401
from spot_vslam.tasks.navigation.mdp import warehouse  # noqa: E402
from spot_vslam.tasks.navigation.mdp.pathfield import PathField  # noqa: E402

CKPT = {
    "A42": "policies/nav_lstm_ep7400/model.pth",
    "B42": "policies/nav_lstm_cuvslam_ep7500/model.pth",
    "A43": "policies/nav_lstm_gt_s43_ep7500/model.pth",
    "B43": "policies/nav_lstm_cuvslam_s43_ep7500/model.pth",
} | dict(s.split("=", 1) for s in a.policy)
TASK = "Spot-Nav-WarehouseMaze-Depth-v0"
SEEDS = list(range(11, 31))
SIZE = (20.0, 24.0)

order = iter(SEEDS)


def next_world(difficulty, cfg):
    cfg.seed = next(order)
    return warehouse.warehouse_terrain(difficulty, cfg)


def balanced_task(self, row, col, jitter_xy=0.5, jitter_yaw=0.5):
    """The evaluation task with the goal aisle left (even envs) or right (odd envs) of the start aisle."""
    n = len(row)
    cnt = self.aisle_n[row, col]
    left = torch.arange(n, device=self.dev) % 2 == 0
    low = (torch.rand(n, device=self.dev) * (cnt - 1)).long().clamp(max=cnt - 2)  # aisle pair (low, low + 1)
    g, s = torch.where(left, low, low + 1), torch.where(left, low + 1, low)
    ax = self.aisle_x[row, col]
    gx, sx = ax.gather(1, g[:, None]).squeeze(1), ax.gather(1, s[:, None]).squeeze(1)
    jit = (torch.rand(n, 2, device=self.dev) * 2 - 1) * jitter_xy
    start = self.corner[row, col] + torch.stack([sx, self.y_start[row, col]], dim=-1) + jit
    goal = self.corner[row, col] + torch.stack([gx, self.y_goal[row, col]], dim=-1)
    yaw = torch.atan2(goal[:, 1] - start[:, 1], goal[:, 0] - start[:, 0])
    return start, goal, yaw + (torch.rand(n, device=self.dev) * 2 - 1) * jitter_yaw


PathField.aisle_task = balanced_task

cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs)
cfg.episode_length_s = (a.max_steps + 1) * 0.08
cfg.observations.policy.enable_corruption = False
gen = cfg.scene.terrain.terrain_generator
gen.sub_terrains = {"warehouse": gen.sub_terrains["warehouse"]}
gen.sub_terrains["warehouse"].proportion = 1.0
gen.sub_terrains["warehouse"].function = next_world
gen.size, gen.num_rows, gen.num_cols = SIZE, 4, len(SEEDS) // 4
par = cfg.events.reset_base.params
par["aisle_prob"], par["wall_start_prob"], par["velocity_range"] = 1.0, 0.0, {}
agent_cfg = load_cfg_from_registry(TASK, "rl_games_cfg_entry_point")
order = iter(SEEDS)
env = RlGamesVecEnvWrapper(gym.make(TASK, cfg=cfg), "cuda:0", float("inf"), 1.0)
vecenv.register("IsaacRlgWrapper", lambda name, num_actors, **kw: RlGamesGpuEnv(name, num_actors, **kw))
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: env})
agent_cfg["params"]["config"]["num_actors"] = a.num_envs
runner = Runner()
runner.load(agent_cfg)
u = env.unwrapped
n = a.num_envs
FLIP = torch.tensor([1, -1, -1, 1, -1, -1, 1, -1, -1.0], device="cuda:0")  # pose, goal, heading, velocity, yaw rate


def mirror(obs):
    return torch.cat([obs[:, :9] * FLIP, obs[:, 9:14].flip(1)], dim=1)


class Policy:
    def __init__(self, spec, obs):
        name, _, mode = spec.partition("|")
        self.mirror, self.sampled = mode == "mirror", name.endswith("~")
        self.gain = 3.0 if mode == "turn3" else 1.0
        self.agent = runner.create_player()
        self.agent.restore(CKPT[name.rstrip("~")])
        self.agent.reset()
        _ = self.agent.get_batch_size(obs, 1)
        self.agent.init_rnn()

    def __call__(self, obs):
        obs = mirror(obs) if self.mirror else obs
        act = self.agent.get_action(self.agent.obs_to_torch(obs), is_deterministic=not self.sampled).clone()
        if self.mirror:
            act[:, 1] *= -1
        act[:, 1] = (act[:, 1] * self.gain).clamp(-1.0, 1.0)
        return act


os.makedirs(a.out, exist_ok=True)
y_back = SIZE[1] - warehouse.FRONT_AISLE  # north end of the racks, tile corner frame
for cond in a.conditions:
    torch.manual_seed(a.start_seed)
    with torch.inference_mode():
        obs = env.reset()
    obs = obs["obs"] if isinstance(obs, dict) else obs
    policies = [Policy(s, obs) for s in cond.split(">")]
    pf, cmd = u.path_field, u.command_manager.get_term("goal")
    tile = pf.env_tile.clone()
    corner = pf.env_corner.clone()
    goal = cmd.final_goal_w - corner
    done = torch.zeros(n, dtype=torch.bool, device=u.device)
    success, taken = done.clone(), done.clone()
    log = {k: [] for k in ("xyyaw", "obs", "act", "live")}
    for t in range(a.max_steps):
        xy, yaw = cmd.gt_pose_w()
        xy = xy - corner
        taken |= xy[:, 1] > y_back
        with torch.inference_mode():
            acts = [pol(obs) for pol in policies]
            act = torch.where(taken[:, None], acts[-1], acts[0])
            for k, v in zip(log, (torch.cat([xy, yaw[:, None]], 1), obs, act, ~done)):
                log[k].append(v.cpu().numpy())
            obs, _, dones, _ = env.step(act)
        obs = obs["obs"] if isinstance(obs, dict) else obs
        success |= u.termination_manager.get_term("goal_reached").bool() & ~done
        done |= dones.bool()
        if done.all():
            break
    start_x = log["xyyaw"][0][:, 0]
    g = goal.cpu().numpy()
    left = g[:, 0] < start_x
    ok = success.cpu().numpy()
    world = np.array(SEEDS)[(tile[:, 0] * gen.num_cols + tile[:, 1]).cpu().numpy()]
    np.savez_compressed(
        f"{a.out}/{cond.replace('|', '_').replace('>', '_to_').replace('~', '_sampled')}.npz",
        goal=g, left=left, success=ok, world=world, reached_back=taken.cpu().numpy(),
        **{k: np.stack(v) for k, v in log.items()},
    )  # fmt: skip
    print(
        f"PROBE {cond}: left {ok[left].sum()}/{left.sum()} right {ok[~left].sum()}/{(~left).sum()}"
        f" eval worlds {ok[world <= 20].sum()}/{(world <= 20).sum()} back aisle {int(taken.sum())}/{n}",
        flush=True,
    )
env.close()
app.close()
