"""Figures 1-3 of the paper (system, worlds, foot contacts), as PDF and EPS in paper/figures/. No simulation.

    uv run --no-sync python scripts/analysis/paper_figures.py

Figures 4 and 6 come from ``checkpoint_summary.py``, figure 5 from ``slam_error_analysis.py``. Needs
docs/img/gallery/worlds/ (figure 2) and docs/data/gait/*.npz (figure 3), written by, for each policy in ``GAIT``:

    python scripts/tools/gait_check.py --task Spot-Paper-WallsSoft-v0 --checkpoint policies/<policy>/model.pth \\
        --save docs/data/gait/<policy>.npz
"""

import matplotlib.pyplot as plt
import numpy as np
from checkpoint_summary import walls
from slam_error_analysis import PAPER_STYLE, ROOT, save_paper

GAIT = {
    "walls_soft": "Without mirror loss",
    "walls_soft_mirror": "With mirror loss",
    "walls_soft_mirror_turn": "With mirror loss and turn-in-place commands (used)",
}
GAIT_ENV = 2  # gait_check.py: command 0.5 m/s straight ahead
WORLD = 12
GOAL = {"maze": (10.5, 10.5), "warehouse": (6.03, 19.0)}  # world 12, from output/checkpoints_ab/*.npz
START = {"maze": (1.61, 1.01), "warehouse": (9.81, 1.01)}  # start 1
SIZE = {"maze": (12, 12), "warehouse": (20, 24)}


def system():
    fig = plt.figure(figsize=(7.0, 3.1))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 7.0), ylim=(0, 3.1))
    ax.axis("off")

    def box(x0, y0, x1, y1, title, text, color="white"):
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc=color, ec="k", lw=0.8))
        n = text.count("\n") + 1
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(x, y + 0.065 * n, title, ha="center", va="center", fontweight="bold")
        ax.text(x, y - 0.075, text, ha="center", va="center", fontsize=7, linespacing=1.25)

    def arrow(*points, label=None, at=None, ha="center"):
        for a, b in zip(points[:-2], points[1:-1]):
            ax.plot(*zip(a, b), color="k", lw=0.8, solid_capstyle="projecting")
        ax.annotate(
            "",
            points[-1],
            points[-2],
            arrowprops={"arrowstyle": "-|>", "color": "k", "lw": 0.8, "shrinkA": 0, "shrinkB": 0},
        )
        if label:
            ax.text(*at, label, ha=ha, va="bottom", fontsize=7)

    box(0.05, 0.5, 1.2, 3.0, "Simulator", "Isaac Lab, Spot,\nmazes and\nwarehouses", "0.92")
    box(2.2, 2.45, 3.3, 3.0, "cuVSLAM", "one stereo tracker\nper environment")
    box(
        4.05,
        2.0,
        5.5,
        3.0,
        "Pose source",
        "A, training: true pose\nB, training: SLAM pose\nA and B, test: SLAM pose",
        "0.92",
    )
    box(4.05, 1.0, 5.5, 1.6, "High-level policy", "LSTM, 12.5 Hz\n(trained as A or B)")
    box(5.95, 1.0, 6.95, 1.6, "Low-level policy", "MLP, 25 Hz\n(frozen)")
    arrow((1.2, 2.72), (2.2, 2.72), label="stereo images", at=(1.7, 2.75))
    arrow((3.3, 2.72), (4.05, 2.72), label="SLAM pose", at=(3.67, 2.75))
    arrow((1.2, 2.2), (4.05, 2.2), label="true pose", at=(1.7, 2.23))
    arrow((4.77, 2.0), (4.77, 1.6), label="position, heading", at=(4.85, 1.74), ha="left")
    arrow((1.2, 1.42), (4.05, 1.42), label="goal, base velocity", at=(2.62, 1.45))
    arrow((1.2, 1.12), (4.05, 1.12), label="depth image (5 sectors)", at=(2.62, 1.15))
    arrow((5.5, 1.3), (5.95, 1.3), label="$v_x$, $\\omega_z$", at=(5.71, 1.34))
    arrow(
        (1.2, 0.72), (6.25, 0.72), (6.25, 1.0), at=(3.4, 0.75),
        label="depth image (15 x 20), base velocity, gravity direction, joint states, last action",
    )  # fmt: skip
    arrow((6.7, 1.0), (6.7, 0.2), (0.62, 0.2), (0.62, 0.5), label="12 joint position targets", at=(3.4, 0.23))
    save_paper(fig, "system")


def worlds():
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1), width_ratios=(1.139, 1, 1.139, 20 / 24))
    for k, kind in enumerate(("maze", "warehouse")):
        img = plt.imread(ROOT / f"docs/img/gallery/worlds/{kind}{WORLD}.jpg")[34:]  # without the name on top
        ax, plan = axes[2 * k], axes[2 * k + 1]
        ax.imshow(img)
        ax.set(xticks=[], yticks=[])
        for x0, y0, x1, y1 in walls(kind, WORLD):
            plan.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc="0.55", lw=0))
        plan.add_patch(plt.Circle(GOAL[kind], 1.0, fc="#f0e442", ec="k", lw=0.6))
        plan.plot(*START[kind], "k^", ms=5)
        w, h = SIZE[kind]
        plan.set(xlim=(0, w), ylim=(0, h), aspect="equal", xticks=(0, w / 2, w), yticks=(0, h / 2, h))
        plan.tick_params(labelsize=7, length=2)
        plan.set_xlabel("x (m)", fontsize=7, labelpad=1)
        plan.set_ylabel("y (m)", fontsize=7, labelpad=1)
        for a, letter, text in ((ax, "ac"[k], kind.capitalize()), (plan, "bd"[k], "Plan")):
            a.set_title(f"({letter}) {text}", fontsize=8, loc="left")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save_paper(fig, "worlds", dpi=400)


def gait(seconds=4.0):
    fig, axes = plt.subplots(len(GAIT), 1, figsize=(7.0, 3.6), sharex=True)
    for n, (ax, (policy, name)) in enumerate(zip(axes, GAIT.items())):
        z = np.load(ROOT / f"docs/data/gait/{policy}.npz")
        dt, contact = float(z["dt"]), z["contact"][:, GAIT_ENV]
        assert z["resets"][GAIT_ENV] == 0 and z["vx_cmd"][GAIT_ENV] == 0.5
        steps = round(seconds / dt)
        for foot in range(4):
            c = np.concatenate(([0], contact[:steps, foot].astype(int), [0]))
            on, off = np.flatnonzero(np.diff(c) == 1), np.flatnonzero(np.diff(c) == -1)
            color = "0.15" if foot in (0, 3) else "#0072b2"  # the two diagonal pairs
            ax.broken_barh([(a * dt, (b - a) * dt) for a, b in zip(on, off)], (3 - foot - 0.36, 0.72), fc=color, lw=0)
            ax.text(seconds * 1.012, 3 - foot, f"{100 * contact[:, foot].mean():.0f} %", va="center")
        ax.set(xlim=(0, seconds), ylim=(-0.55, 3.55))
        ax.set_yticks(range(4), ["HR", "HL", "FR", "FL"])
        ax.set_title(f"({'abc'[n]}) {name}", fontsize=8, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        print(policy, "contact share", contact.mean(0).round(2), "vx", z["vx"][:, GAIT_ENV].mean().round(2))
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout(rect=(0, 0, 0.97, 1))
    save_paper(fig, "foot_contacts")


if __name__ == "__main__":
    with plt.rc_context(PAPER_STYLE):
        system()
        worlds()
        gait()
