"""Table and figure of the controlled warehouse runs of ``probe_a43_turn.py`` (docs/SLAM_ERROR_ANALYSIS.md section 3).

    uv run --no-sync python scripts/analysis/a43_turn_summary.py

Reads output/a43_probe/**/*.npz (local), writes docs/data/slam_error/a43_turn_probe.csv and
docs/img/slam_error/warehouse_success_by_checkpoint.png.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
from slam_error_analysis import IMG, ROOT, write_csv

OUT = ROOT / "output/a43_probe"
REPORTED = {"A42": 7400, "B42": 7500, "A43": 7500, "B43": 7500}
rows = []
for f in sorted(OUT.rglob("*.npz")):
    d = np.load(f)
    left, ok = d["left"], d["success"]
    turn = []  # turn command (1 = full, + = into the goal aisle) in the last 1.5 m before the goal aisle, left goals
    for i in np.where(left)[0]:
        k = d["live"][:, i].sum()
        x, y = d["xyyaw"][:k, i, 0] - d["goal"][i, 0], d["xyyaw"][:k, i, 1]
        t = np.where((y > 21) & (x > 0) & (x < 1.5))[0]
        if len(t):
            turn.append(np.median(np.clip(d["act"][t[0] : t[0] + 13, i, 1], -1, 1)))
    rows.append({
        "condition": f.stem, "starts": 2 if f.parent.name == "start2" else 1,
        "left_successes": int(ok[left].sum()), "left_runs": int(left.sum()),
        "right_successes": int(ok[~left].sum()), "right_runs": int((~left).sum()),
        "left_median_turn_command_at_goal_aisle": float(np.median(turn)) if turn else np.nan,
    })  # fmt: skip
write_csv("a43_turn_probe.csv", rows)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, p in zip(axes, ("A42", "A43", "B43")):
    points = []
    for r in rows:
        m = re.fullmatch(rf"{p}(?:e(\d+))?", r["condition"])
        if m and r["starts"] == 1:
            points.append((int(m[1] or REPORTED[p]), r["left_successes"], r["right_successes"]))
    e, le, ri = np.array(sorted(points)).T
    ax.plot(e, le, "o-", label="goal aisle on the left")
    ax.plot(e, ri, "s--", label="goal aisle on the right")
    ax.axvline(REPORTED[p], color="grey", lw=1, ls=":")
    ax.set(title=f"{p} (dotted line: reported checkpoint)", xlabel="training epoch", xlim=(2900, 7650), ylim=(-1, 33))
    ax.title.set_fontsize(10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("successes of 32")
axes[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(IMG / "warehouse_success_by_checkpoint.png", dpi=130)
