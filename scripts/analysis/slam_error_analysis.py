"""SLAM position error vs navigation success, from the 480 existing A / B evaluation runs (no simulation).

    uv run --no-sync python scripts/analysis/slam_error_analysis.py              # from output/ (npz + results.log)
    uv run --no-sync python scripts/analysis/slam_error_analysis.py --from_csv   # from docs/data/slam_error/per_run.csv

480 runs = 4 policies (A42, B42, A43, B43) x camera noise 0 / 5 x 20 worlds x 3 starts. A = trained with the
ground-truth pose, B = trained with the cuVSLAM pose; the number is the training seed. The npz files
(``eval_nav_protocol.py --trace_npz``) hold one value per high-level step (0.08 s): ``err`` = distance between the
cuVSLAM and the ground-truth position in the start frame (m), ``dist`` = ground-truth distance to the goal (m),
``live`` = 0 on the step the run ended.

Writes docs/data/slam_error/: per_run.csv, success_vs_failed.csv, success_by_error_range.csv, and the figures to
docs/img/slam_error/; the paper version (PDF, EPS) of one figure goes to paper/figures/.
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/data/slam_error"
IMG = ROOT / "docs/img/slam_error"
PAPER = ROOT / "paper/figures"
PAPER_STYLE = {  # figures of the paper: sans serif 8 pt at the printed size, fonts embedded; no transparency (EPS)
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "mathtext.fontset": "custom",
    "mathtext.it": "sans:italic",
    "mathtext.cal": "sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
}
POLICIES = ("A42", "B42", "A43", "B43")
GROUPS = {"A": ("A42", "A43"), "B": ("B42", "B43")}
COLORS = {"A": "#c44e52", "B": "#4c72b0"}
FIRST = 100
COMMON = 190  # the shortest run has 194 steps, so this is about the longest window that every run has
BINS = {  # error ranges in m, fixed for all policies
    "err_mean": (0, 0.25, 0.5, 1, 2, 3, np.inf),
    "err_mean_first100": (0, 0.05, 0.1, 0.2, 0.4, np.inf),
    "err_mean_first190": (0, 0.05, 0.1, 0.2, 0.4, np.inf),
}
NAMES = {
    "err_mean": "entire episode",
    "err_mean_first100": f"first {FIRST} steps",
    "err_mean_first190": f"first {COMMON} steps",
}


def sources():
    """(results.log, {label in the log: policy}, start) of the 480 runs."""
    out = ROOT / "output"
    yield out / "new_worlds/results.log", {"A": "A42", "B": "B42"}, 1
    yield out / "new_worlds_s43/results.log", {"A43": "A43", "B43": "B43"}, 1
    for start in (2, 3):
        yield out / f"new_worlds_start{start}/results.log", {p: p for p in POLICIES}, start


def load_runs():
    pattern = re.compile(
        r"(\w+) s(\d+) (maze|wh)(\d+): PROTO RESULT.*?success \[(\d)\] steps \[(\d+)\] coll \[(\d+)\]"
        r".*?mean error \[([\d.]+)\] max error \[([\d.]+)\]"
    )
    rows = []
    for log, labels, start in sources():
        for m in map(pattern.match, log.read_text().splitlines()):
            if m is None or m[1] not in labels:
                continue
            z = np.load(log.parent / f"{m[1]}_s{m[2]}_{m[3]}{m[4]}.npz")
            live = z["live"][:, 0] > 0
            err, dist = z["err"][live, 0], z["dist"][live, 0]
            assert np.isfinite(err).all() and len(err) >= COMMON, (log, m[0])
            # the trace must be the run of the log line
            assert abs(err.mean() - float(m[8])) < 0.006 and abs(err.max() - float(m[9])) < 0.006, (log, m[0])
            near = np.flatnonzero(dist < 4.0)
            i = int(dist.argmin())
            rows.append({
                "policy": labels[m[1]],
                "trained_with": labels[m[1]][0],
                "train_seed": int(labels[m[1]][1:]),
                "cam_noise": int(m[2]),
                "world": "warehouse" if m[3] == "wh" else "maze",
                "world_seed": int(m[4]),
                "start": start,
                "success": int(m[5]),
                "steps": int(m[6]),
                "collisions": int(m[7]),
                "err_mean": err.mean(),
                "err_max": err.max(),
                "err_mean_first100": err[:FIRST].mean(),
                "err_max_first100": err[:FIRST].max(),
                "err_mean_first190": err[:COMMON].mean(),
                "err_max_first190": err[:COMMON].max(),
                "err_first_within_4m": err[near[0]] if len(near) else np.nan,  # same place for every policy
                "dist_min": dist[i],
                "dist_min_step": i + 1,
                "err_at_dist_min": err[i],
                "dist_end": dist[-1],
            })  # fmt: skip
    return rows


def write_csv(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, (float, np.floating)) else v for k, v in r.items()})


def read_runs():
    text = ("policy", "trained_with", "world")
    whole = ("train_seed", "cam_noise", "world_seed", "start", "success", "steps", "collisions", "dist_min_step")
    with open(DATA / "per_run.csv") as f:
        return [
            {k: v if k in text else int(v) if k in whole else float(v) for k, v in r.items()} for r in csv.DictReader(f)
        ]


def auc(ok, bad):
    """P(a random failed run has a larger error than a random successful one); 0.5 = no difference."""
    d = np.asarray(bad)[:, None] - np.asarray(ok)[None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean()


def auc_ci(rows, key, rng, n=2000):
    """95 % bootstrap interval; whole worlds are drawn, because the runs in one world are not independent."""
    worlds = {}
    for r in rows:
        worlds.setdefault((r["world"], r["world_seed"]), []).append(r)
    worlds, out = list(worlds.values()), []
    for _ in range(n):
        pick = [r for i in rng.integers(len(worlds), size=len(worlds)) for r in worlds[i]]
        ok, bad = ([r[key] for r in pick if r["success"] == s] for s in (1, 0))
        if ok and bad:
            out.append(auc(ok, bad))
    return np.percentile(out, [2.5, 97.5])


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return mid - half, mid + half


def subsets(runs):
    """(policy group, noise, world, rows), pooled and split."""
    for name, members in {**GROUPS, **{p: (p,) for p in POLICIES}}.items():
        for noise in ("all", 0, 5):
            for world in ("all", "maze", "warehouse"):
                rows = [
                    r
                    for r in runs
                    if r["policy"] in members and noise in ("all", r["cam_noise"]) and world in ("all", r["world"])
                ]
                yield {"policy": name, "cam_noise": noise, "world": world}, rows


def success_vs_failed(runs):
    rng, table = np.random.default_rng(0), []
    for head, rows in subsets(runs):
        for key, window in NAMES.items():
            ok, bad = (np.array([r[key] for r in rows if r["success"] == s]) for s in (1, 0))
            peak = key.replace("mean", "max")
            ok_max, bad_max = (np.array([r[peak] for r in rows if r["success"] == s]) for s in (1, 0))
            both = len(ok) >= 5 and len(bad) >= 5
            lo, hi = auc_ci(rows, key, rng) if both else (np.nan, np.nan)
            q = lambda v, p: np.percentile(v, p) if len(v) else np.nan  # noqa: E731
            table.append({
                **head, "window": window, "n_success": len(ok), "n_failed": len(bad),
                "success_median_m": q(ok, 50), "success_q25_m": q(ok, 25), "success_q75_m": q(ok, 75),
                "failed_median_m": q(bad, 50), "failed_q25_m": q(bad, 25), "failed_q75_m": q(bad, 75),
                "success_median_of_max_m": q(ok_max, 50), "failed_median_of_max_m": q(bad_max, 50),
                "auc_failed_larger": auc(ok, bad) if both else np.nan, "auc_ci95_low": lo, "auc_ci95_high": hi,
            })  # fmt: skip
    return table


def success_by_range(runs):
    table = []
    for head, rows in subsets(runs):
        for key, edges in BINS.items():
            for lo, hi in zip(edges[:-1], edges[1:]):
                got = [r["success"] for r in rows if lo <= r[key] < hi]
                n, k = len(got), sum(got)
                a, b = wilson(k, n) if n else (np.nan, np.nan)
                table.append({
                    **head, "window": NAMES[key], "error_from_m": lo, "error_to_m": hi, "runs": n, "successes": k,
                    "success_rate": k / n if n else np.nan, "ci95_low": a, "ci95_high": b,
                })  # fmt: skip
    return table


def label(lo, hi):
    return f"> {lo:g}" if np.isinf(hi) else f"{lo:g}-{hi:g}"


def plot_ranges(table):
    """Rows: all runs, noise 0, noise 5. Columns: entire episode, first 100 and first 190 steps."""
    fig, axes = plt.subplots(3, 3, figsize=(16, 10), sharey=True)
    for i, noise in enumerate(("all", 0, 5)):
        for j, (key, edges) in enumerate(BINS.items()):
            ax = axes[i, j]
            for side, p in ((-0.2, "A"), (0.2, "B")):
                rows = [
                    t
                    for t in table
                    if (t["policy"], t["cam_noise"], t["world"], t["window"]) == (p, noise, "all", NAMES[key])
                ]
                for x, t in enumerate(rows):
                    if t["runs"] == 0:
                        continue
                    y = t["success_rate"]
                    ax.bar(x + side, y, 0.38, color=COLORS[p], alpha=0.35 if t["runs"] < 10 else 0.9)
                    ax.errorbar(
                        x + side, y, [[max(y - t["ci95_low"], 0)], [max(t["ci95_high"] - y, 0)]], color="k", lw=1
                    )
                    ax.text(x + side, -0.02, f"n={t['runs']}", ha="center", va="top", fontsize=7)
            ax.set_xticks(range(len(edges) - 1), [label(*e) for e in zip(edges[:-1], edges[1:])])
            ax.tick_params(axis="x", pad=11)
            ax.set_ylim(0, 1)
            what = "all 480 runs" if noise == "all" else f"camera noise {noise}"
            ax.set_title(f"{what}, {NAMES[key]}", fontsize=10)
            ax.set_xlabel("mean SLAM position error (m)")
            ax.spines[["top", "right"]].set_visible(False)
        axes[i, 0].set_ylabel("success rate")
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, color=COLORS[p]) for p in "AB"],
        ["A: trained with ground-truth pose (seeds 42 + 43)", "B: trained with SLAM pose (seeds 42 + 43)"],
        loc="upper center", ncol=2, frameon=False,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.text(0.5, 0.005, "lines: 95 % Wilson interval; pale: fewer than 10 runs", ha="center", fontsize=8)
    fig.savefig(IMG / "success_by_error_range.png", dpi=130)


def plot_success_failed(runs):
    """Both training seeds together, one y axis for all panels, the median written above each group."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharey=True)
    rng = np.random.default_rng(0)
    ticks = (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
    for i, noise in enumerate((0, 5)):
        for j, key in enumerate(("err_mean", "err_mean_first100")):
            ax = axes[i, j]
            names = []
            for x, (group, side, s, c) in enumerate(
                (g, side, s, c) for g in GROUPS for side, s, c in (("success", 1, "#55a868"), ("failed", 0, "#c44e52"))
            ):
                v = [
                    r[key]
                    for r in runs
                    if r["policy"] in GROUPS[group] and (r["cam_noise"], r["success"]) == (noise, s)
                ]
                x += 0.4 * (group == "B")
                ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=14, color=c, alpha=0.45, lw=0)
                m = np.median(v)
                ax.plot([x - 0.27, x + 0.27], [m, m], color="k", lw=2.5)
                ax.text(x, 38, f"{m:.2f} m", ha="center", va="center", fontsize=12, fontweight="bold")
                names.append((x, f"{group}\n{side}\n({len(v)} runs)"))
            ax.set_yscale("log")
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.grid(axis="y", color="0.9")
            ax.set_axisbelow(True)
            ax.set_xticks(*zip(*names))
            ax.set_xlim(-0.5, 3.9)
            ax.set_ylim(0.007, 60)
            ax.set_title(f"camera noise {noise}, {NAMES[key]}", fontsize=12)
            ax.spines[["top", "right"]].set_visible(False)
        axes[i, 0].set_ylabel("mean position error per run (m, log scale)", fontsize=11)
    fig.suptitle(
        "A = trained with the true pose, B = trained with the SLAM pose. Dot = one run, line and number = median",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(IMG / "error_success_vs_failed.png", dpi=130)


def save_paper(fig, name, **kwargs):
    PAPER.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "eps"):
        fig.savefig(PAPER / f"{name}.{ext}", **kwargs)
    plt.close(fig)


def plot_paper(runs):
    """The same data for the paper: full text width, vector files, readable in black and white."""
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharey=True)
        rng = np.random.default_rng(0)
        ticks = (0.01, 0.03, 0.1, 0.3, 1, 3, 10)
        for n, (ax, (noise, key)) in enumerate(
            zip(axes.flat, [(k, w) for k in (0, 5) for w in ("err_mean", "err_mean_first100")])
        ):
            names = []
            for g, group in enumerate(GROUPS):
                for side, ok, marker, c in (("success", 1, "o", "#0072b2"), ("failed", 0, "^", "#d55e00")):
                    v = [
                        r[key]
                        for r in runs
                        if r["policy"] in GROUPS[group] and (r["cam_noise"], r["success"]) == (noise, ok)
                    ]
                    x = 2.4 * g + (1 - ok)
                    jitter = rng.uniform(-0.2, 0.2, len(v))
                    ax.scatter(x + jitter, v, s=8, marker=marker, facecolors="none", edgecolors=c, linewidths=0.5)
                    m = np.median(v)
                    ax.plot([x - 0.3, x + 0.3], [m, m], color="k", lw=1.5)
                    ax.text(x, 38, f"{m:.2f}", ha="center", va="center", fontweight="bold")
                    names.append((x, f"{group}, {side}\n(n = {len(v)})"))
            ax.set_yscale("log")
            ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
            ax.minorticks_off()
            ax.set_xticks(*zip(*names), fontsize=7)
            ax.set_xlim(-0.5, 3.9)
            ax.set_ylim(0.007, 60)
            ax.set_title(f"({'abcd'[n]}) Camera noise {noise}, {NAMES[key]}", fontsize=8, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Mean position error (m)")
        fig.tight_layout()
        save_paper(fig, "error_success_vs_failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--from_csv", action="store_true", help="use per_run.csv instead of the raw files in output/")
    a = p.parse_args()
    if not a.from_csv:
        found = load_runs()
        write_csv("per_run.csv", found)
    runs = read_runs()  # always from the csv, so both ways give the same tables
    keys = {(r["policy"], r["cam_noise"], r["world"], r["world_seed"], r["start"]) for r in runs}
    assert len(runs) == len(keys) == 480, (len(runs), len(keys))
    IMG.mkdir(parents=True, exist_ok=True)
    ranges, compare = success_by_range(runs), success_vs_failed(runs)
    write_csv("success_by_error_range.csv", ranges)
    write_csv("success_vs_failed.csv", compare)
    plot_ranges(ranges)
    plot_success_failed(runs)
    plot_paper(runs)
    for t in compare:
        if t["world"] == "all":
            print(
                f"{t['policy']:4}noise {t['cam_noise']!s:4}{t['window']:16} ok {t['n_success']:3} "
                f"{t['success_median_m']:.3f} m  failed {t['n_failed']:3} {t['failed_median_m']:.3f} m"
                f"  AUC {t['auc_failed_larger']:.2f}"
                f" [{t['auc_ci95_low']:.2f}, {t['auc_ci95_high']:.2f}]"
            )
    for t in ranges:
        if t["world"] == "all" and t["policy"] in "AB":
            print(
                t["policy"],
                t["cam_noise"],
                t["window"],
                label(t["error_from_m"], t["error_to_m"]),
                t["successes"],
                "/",
                t["runs"],
            )
