"""Tables, test and figures of ``eval_checkpoints.py`` (docs/CHECKPOINT_COMPARISON.md), no simulation.

    uv run --no-sync python scripts/analysis/checkpoint_summary.py              # from output/checkpoints_ab/*.npz
    uv run --no-sync python scripts/analysis/checkpoint_summary.py --from_csv   # from the CSV, without the track figure

Writes docs/data/checkpoints/per_run.csv, by_checkpoint.csv and docs/img/checkpoints/*.png, prints the tables.
The paper versions (PDF, EPS) of two figures go to paper/figures/.
"""

import argparse
import csv
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from slam_error_analysis import COLORS, PAPER_STYLE, POLICIES, ROOT, save_paper

RUNS = ROOT / "output/checkpoints_ab"
DATA = ROOT / "docs/data/checkpoints"
IMG = ROOT / "docs/img/checkpoints"
EPOCHS = (6500, 6700, 6900, 7100, 7300, 7500)
STARTS = (1, 2)
KINDS = ("maze", "warehouse")


def load():
    rows = []
    for f in sorted(RUNS.glob("*.npz")):
        m = re.fullmatch(r"([AB]4[23])e(\d+)_s(\d+)_start(\d)", f.stem)
        z = np.load(f)
        for i, (kind, seed) in enumerate(zip(z["kind"], z["seed"])):
            live = z["live"][:, i]
            rows.append({
                "policy": m[1], "epoch": int(m[2]), "cam_noise": int(m[3]), "start": int(m[4]),
                "world": "warehouse" if kind == "wh" else "maze", "world_seed": int(seed),
                "success": int(z["success"][i]), "steps": int(live.sum()),
                "err_mean": round(float(z["err"][live, i].mean()), 4),
                "dist_min": round(float(z["dist"][live, i].min()), 3),
            })  # fmt: skip
    return rows


def write(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def sign_flip(d):
    """Exact two-sided sign-flip test of sum(d)."""
    c = Counter({0: 1})
    for x in d:
        n = Counter()
        for s, k in c.items():
            n[s + abs(x)] += k
            n[s - abs(x)] += k
        c = n
    return sum(k for s, k in c.items() if abs(s) >= abs(sum(d))) / sum(c.values())


def by_checkpoint(rows):
    out = []
    for p in POLICIES:
        for noise in (0, 5):
            for e in EPOCHS:
                r = [x for x in rows if (x["policy"], x["cam_noise"], x["epoch"]) == (p, noise, e)]
                n = {k: [x["success"] for x in r if x["world"] == k] for k in KINDS}
                out.append({
                    "policy": p, "cam_noise": noise, "epoch": e, "maze_successes": sum(n["maze"]),
                    "warehouse_successes": sum(n["warehouse"]), "successes": sum(sum(v) for v in n.values()),
                    "runs": len(r), "median_err_mean": round(float(np.median([x["err_mean"] for x in r])), 3),
                })  # fmt: skip
    return out


def tables(rows, table):
    for noise in (0, 5):
        print(f"\nnoise {noise}: successes of 40 (maze + warehouse) per epoch {EPOCHS}")
        for p in POLICIES:
            t = [x for x in table if x["policy"] == p and x["cam_noise"] == noise]
            s = np.array([x["successes"] for x in t])
            cells = " ".join(f"{x['successes']:3d} ({x['maze_successes']}+{x['warehouse_successes']})" for x in t)
            kinds = " ".join(f"{k} {sum(x[f'{k}_successes'] for x in t)}" for k in KINDS)
            print(f"  {p} {cells} | mean {s.mean():.1f} min {s.min()} max {s.max()} total {s.sum()} ({kinds}) of {240}")
        for seed in ("42", "43"):
            for kinds in (KINDS, KINDS[:1], KINDS[1:]):
                d = Counter()
                for x in rows:
                    if x["cam_noise"] == noise and x["policy"][1:] == seed and x["world"] in kinds:
                        d[x["world"], x["world_seed"]] += x["success"] * (1 if x["policy"][0] == "B" else -1)
                n = {(x["policy"], x["epoch"]): x["successes"] for x in table if x["cam_noise"] == noise}
                lead = [n["B" + seed, e] - n["A" + seed, e] for e in EPOCHS]
                extra = f", B - A per epoch {lead}" if kinds == KINDS else ""
                print(
                    f"  seed {seed} {'+'.join(kinds)}: B - A {sum(d.values()):+d}, p {sign_flip(d.values()):.3f}{extra}"
                )


def figure(table):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey="row")
    for col, (noise, seed) in enumerate([(0, 42), (0, 43), (5, 42), (5, 43)]):
        for row, k in enumerate(KINDS):
            ax = axes[row, col]
            for g, marker in (("A", "o-"), ("B", "s--")):
                t = [x for x in table if x["policy"] == f"{g}{seed}" and x["cam_noise"] == noise]
                y = [x[f"{k}_successes"] for x in t]
                ax.plot(EPOCHS, y, marker, color=COLORS[g], label=f"{g}{seed} (mean {np.mean(y):.1f})")
            ax.set(ylim=(-0.7, 20.7), xticks=EPOCHS, title=f"{k}, camera noise {noise}, seed {seed}")
            ax.title.set_fontsize(10)
            ax.tick_params(axis="x", labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8, loc="best")
    for ax in axes[1]:
        ax.set_xlabel("training epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("successes of 20")
    fig.tight_layout()
    fig.savefig(IMG / "success_by_checkpoint.png", dpi=130)
    plt.close(fig)


def tracks(kind):
    """Robot tracks of the scored runs without camera noise, start 1: one row per checkpoint, one column per world."""
    for p in POLICIES:
        fig, axes = plt.subplots(len(EPOCHS), 10, figsize=(15, 11.5 if kind == "warehouse" else 9.6))
        for r, e in enumerate(EPOCHS):
            z = np.load(RUNS / f"{p}e{e}_s0_start1.npz")
            for c in range(10):
                i = c + (10 if kind == "warehouse" else 0)
                ax, k = axes[r, c], z["live"][:, i].sum()
                for x0, y0, x1, y1 in walls(kind, int(z["seed"][i])):
                    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="0.75", lw=0))
                ok = z["success"][i]
                ax.plot(*z["xyyaw"][:k, i, :2].T, color="#2a7f3f" if ok else "#c0392b", lw=1.2)
                ax.plot(*z["xyyaw"][0, i, :2], "k.", ms=5)
                ax.add_patch(plt.Circle(z["goal"][i], 1.0, color="#f1c40f", alpha=0.7, lw=0))
                size = (20, 24) if kind == "warehouse" else (12, 12)
                ax.set(xlim=(0, size[0]), ylim=(0, size[1]), aspect="equal", xticks=[], yticks=[])
                if r == 0:
                    ax.set_title(f"{kind} {z['seed'][i]}", fontsize=9)
                if c == 0:
                    ax.set_ylabel(f"epoch {e}", fontsize=9)
        fig.suptitle(f"{p}, no camera noise, start 1: green = goal reached, red = failed, yellow = goal", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(IMG / f"tracks_{kind}_{p}.png", dpi=90)
        plt.close(fig)


def paper_figure(table):
    """``figure`` for the paper: full text width, readable in black and white."""
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.7), sharex=True, sharey=True)
        for col, (noise, seed) in enumerate([(0, 42), (0, 43), (5, 42), (5, 43)]):
            for row, k in enumerate(KINDS):
                ax = axes[row, col]
                for g, style, c in (("A", "o-", "black"), ("B", "s--", "#009e73")):
                    t = [x for x in table if x["policy"] == f"{g}{seed}" and x["cam_noise"] == noise]
                    y = [x[f"{k}_successes"] for x in t]
                    fill = c if g == "A" else "white"
                    ax.plot(EPOCHS, y, style, color=c, mfc=fill, ms=4, lw=1.1, label=g, clip_on=False, zorder=3)
                ax.set(ylim=(0, 20), yticks=range(0, 21, 5))
                ax.set_xticks(EPOCHS, [f"{e / 1000:.1f}" for e in EPOCHS])
                name = f"({'abcdefgh'[4 * row + col]}) {k.capitalize()}"
                ax.set_title(f"{name}, noise {noise},\nseed {seed}", fontsize=8, loc="left")
                ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[1]:
            ax.set_xlabel("Training epoch (x1000)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Successes (of 20)")
        names = ["A (true pose)", "B (SLAM pose)"]
        fig.legend(axes[0, 0].get_lines(), names, loc="upper center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save_paper(fig, "success_by_checkpoint")


def paper_tracks(p="A43"):
    """Warehouse part of ``tracks`` for one policy, for the paper: solid = goal reached, dashed = failed."""
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(len(EPOCHS), 10, figsize=(7.0, 5.4))
        for r, e in enumerate(EPOCHS):
            z = np.load(RUNS / f"{p}e{e}_s0_start1.npz")
            for c in range(10):
                i = c + 10
                ax, k = axes[r, c], z["live"][:, i].sum()
                for x0, y0, x1, y1 in walls("warehouse", int(z["seed"][i])):
                    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="0.75", lw=0))
                ax.add_patch(plt.Circle(z["goal"][i], 1.0, fc="#f0e442", ec="k", lw=0.4))
                style, color = ("-", "#0072b2") if z["success"][i] else ((0, (3, 1)), "#d55e00")
                ax.plot(*z["xyyaw"][:k, i, :2].T, ls=style, color=color, lw=0.9)
                ax.plot(*z["xyyaw"][0, i, :2], "k.", ms=3)
                ax.set(xlim=(0, 20), ylim=(0, 24), aspect="equal", xticks=[], yticks=[])
                if r == 0:
                    ax.set_title(f"World {z['seed'][i]}", fontsize=7, pad=3)
                if c == 0:
                    ax.set_ylabel(f"Epoch {e}", fontsize=7)
        fig.subplots_adjust(left=0.03, right=0.995, bottom=0.01, top=0.965, wspace=0.08, hspace=0.06)
        save_paper(fig, f"tracks_warehouse_{p}")


def walls(kind, seed):
    """Obstacle rectangles in the tile corner frame. The maze and warehouse modules need Isaac Lab to import, so their
    plain numpy functions are taken from the source."""
    if not hasattr(walls, "ns"):
        import ast

        walls.ns = {"np": np}
        mdp = ROOT / "source/spot_vslam/spot_vslam/tasks/navigation/mdp"
        for name, wanted in (("maze.py", {"maze_walls"}), ("warehouse.py", {"warehouse_layout"})):
            tree = ast.parse((mdp / name).read_text())
            keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
            keep = [n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)] + keep
            future = ast.parse("from __future__ import annotations").body
            exec(compile(ast.Module(future + keep, []), name, "exec"), walls.ns)
    if kind == "warehouse":
        return [(x0 + 10, y0 + 12, x1 + 10, y1 + 12) for x0, y0, x1, y1 in walls.ns["warehouse_layout"](seed)["racks"]]
    east, north = walls.ns["maze_walls"](4, seed, 0.3)
    out = []
    for i in range(4):
        for j in range(4):
            if i < 3 and east[i, j]:
                out.append((3 * i + 2.85, 3 * j - 0.15, 3 * i + 3.15, 3 * j + 3.15))
            if j < 3 and north[i, j]:
                out.append((3 * i - 0.15, 3 * j + 2.85, 3 * i + 3.15, 3 * j + 3.15))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from_csv", action="store_true")
    a = ap.parse_args()
    if a.from_csv:
        with open(DATA / "per_run.csv") as f:
            rows = [{k: v if k in ("policy", "world") else float(v) if "." in v else int(v) for k, v in r.items()}
                    for r in csv.DictReader(f)]  # fmt: skip
    else:
        rows = load()
        write("per_run.csv", rows)
    expected = len(POLICIES) * len(EPOCHS) * 2 * len(STARTS) * 20
    print(f"{len(rows)} runs" + ("" if len(rows) == expected else f", INCOMPLETE: expected {expected}"))
    IMG.mkdir(parents=True, exist_ok=True)
    table = by_checkpoint(rows)
    write("by_checkpoint.csv", table)
    tables(rows, table)
    figure(table)
    paper_figure(table)
    if not a.from_csv:
        for kind in KINDS:
            tracks(kind)
        paper_tracks()
