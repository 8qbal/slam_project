"""Why A43 (trained with the ground-truth pose, seed 43) fails the warehouses. Existing data only, no simulation.

    uv run --no-sync --with imageio-ffmpeg python scripts/analysis/a43_warehouse_analysis.py

Run ``slam_error_analysis.py`` first. Four steps; the last three are skipped when their local raw files are missing:

1. docs/data/slam_error/warehouse_failures.csv: how the failed warehouse runs end, from per_run.csv.
2. docs/data/slam_error/training_aisle_rate.csv + figure: success on the aisle task during training (TensorBoard logs).
3. docs/img/slam_error/a43_b43_warehouse_tracks.png: robot tracks taken from the top-view videos of start 1, no noise.
   The videos are repeats of the evaluation runs (recording changes a run), so they show the behaviour, not the score.
4. docs/data/slam_error/a43_epoch7000_warehouse.csv: the same warehouse runs (no noise) with A43 at epoch 7000. A
   diagnosis only: the fixed checkpoint, epoch 7500, stays the reported one.
"""

import glob
import re
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from slam_error_analysis import IMG, POLICIES, ROOT, read_runs, write_csv

# m from the goal at the end of a failed run: it left the goal area again (the aisle next to it is 3-4 m away)
FAR = 9.0
RIGHT = (11, 14, 20)  # warehouse seeds with the goal aisle right of the start, in the other seven it is on the left
LOGS = {
    "A42": ["2026-11-17_10-46-39", "2026-11-17_17-48-14"],
    "B42": ["2026-11-22_13-04-59"],
    "A43": ["nav_lstm_gt_s43_1"],
    "B43": [f"nav_lstm_cuvslam_s43_{i}" for i in range(1, 10)],
}
USED = {"A42": 7400, "B42": 7500, "A43": 7500, "B43": 7500}


def failures():
    table = []
    for p in POLICIES:
        for noise in (0, 5):
            rows = [r for r in read_runs() if (r["policy"], r["cam_noise"], r["world"]) == (p, noise, "warehouse")]
            ok, bad = ([r for r in rows if r["success"] == s] for s in (1, 0))
            med = lambda v, k: np.nanmedian([r[k] for r in v]) if v else np.nan  # noqa: E731
            table.append({
                "policy": p, "cam_noise": noise, "runs": len(rows), "successes": len(ok),
                "goal_left_successes": sum(r["world_seed"] not in RIGHT for r in ok),
                "goal_left_runs": sum(r["world_seed"] not in RIGHT for r in rows),
                "goal_right_successes": sum(r["world_seed"] in RIGHT for r in ok),
                "goal_right_runs": sum(r["world_seed"] in RIGHT for r in rows),
                "failed": len(bad), "failed_ending_over_9m_from_goal": sum(r["dist_end"] > FAR for r in bad),
                "failed_median_closest_m": med(bad, "dist_min"), "failed_median_end_m": med(bad, "dist_end"),
                "success_median_slam_err_first_within_4m": med(ok, "err_first_within_4m"),
                "failed_median_slam_err_first_within_4m": med(bad, "err_first_within_4m"),
                "failed_median_slam_err_at_closest": med(bad, "err_at_dist_min"),
                "collisions": sum(r["collisions"] for r in rows),
            })  # fmt: skip
            print(table[-1])
    write_csv("warehouse_failures.csv", table)


def training(width=100):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    table = []
    fig, ax = plt.subplots(figsize=(8, 4))
    for p, runs in LOGS.items():
        rate = {}
        for run in runs:  # a resumed run repeats some epochs: the later run wins
            for f in sorted(glob.glob(f"{ROOT}/logs/rl_games/spot_navigation_ppo/{run}/**/events*", recursive=True)):
                e = EventAccumulator(f, size_guidance={"scalars": 0})
                e.Reload()
                if "Episode/Curriculum/aisle_rate" in e.Tags()["scalars"]:
                    rate |= {x.step: x.value for x in e.Scalars("Episode/Curriculum/aisle_rate")}
        if not rate:
            print("no training log for", p)
            return
        xy = []
        for end in range(width, 7501, width):
            v = [rate[k] for k in range(end - width + 1, end + 1) if k in rate]
            if len(v) > width / 2:
                xy.append((end, np.mean(v)))
                table.append(
                    {"policy": p, "epoch_from": end - width + 1, "epoch_to": end, "aisle_success_rate": xy[-1][1]}
                )
        line = ax.plot(*zip(*xy), label=p, lw=2.5 if p == "A43" else 1.2)[0]
        ax.plot(USED[p], dict(xy)[USED[p]], "o", color=line.get_color())
    ax.set(xlabel="training epoch", ylabel="success rate, aisle task", ylim=(0, 1))
    ax.set_title(
        "Training: success on the warehouse aisle task (mean of 100 epochs)\ndot = evaluated checkpoint", fontsize=10
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(IMG / "training_aisle_rate.png", dpi=130)
    write_csv("training_aisle_rate.csv", table)


def tracks():
    video = ROOT / "output/new_worlds_s43_video"
    if not video.exists():
        print("no videos in", video)
        return
    import imageio_ffmpeg

    with open(video / "results.log") as f:
        won = {line.split(": ")[0]: "per-run success [1]" in line for line in f if "PROTO RESULT" in line}
    fig, axes = plt.subplots(4, 5, figsize=(15, 12.5))
    for row, p in ((0, "A43"), (2, "B43")):
        for k, w in enumerate(range(11, 21)):
            mp4 = next((video / f"{p}_s0_wh{w}").rglob("*.mp4"))
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(mp4), "-vf", "fps=2,scale=640:360"]
            raw = subprocess.run(
                [*cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True
            ).stdout
            a = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)[1:].astype(int)
            still = np.median(a, axis=0)
            img = still.copy()
            for i, frame in enumerate(a):
                t = i / (len(a) - 1)
                img[np.abs(frame - still).sum(axis=2) > 60] = (255 * t, 0, 255 * (1 - t))
            ax = axes[row + k // 5, k % 5]
            ax.imshow(img[:, 130:510].astype(np.uint8))
            ok = won[f"{p} s0 wh{w}"]
            ax.set_title(
                f"{p}, warehouse {w}: {'goal reached' if ok else 'failed'}", fontsize=10, color="g" if ok else "r"
            )
            ax.axis("off")
    fig.suptitle(
        "Robot tracks without camera noise: blue = start of the run, red = end, green circle = goal", fontsize=12
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(IMG / "a43_b43_warehouse_tracks.png", dpi=90)


def epoch7000():
    out = ROOT / "output/a43_ep7000"
    if not out.exists():
        print("no runs in", out)
        return
    old = {(r["world_seed"], r["start"]): r for r in read_runs()
           if (r["policy"], r["cam_noise"], r["world"]) == ("A43", 0, "warehouse")}  # fmt: skip
    table = []
    for start, folder in ((1, "start_42"), (2, "start_2"), (3, "start_3")):
        for line in (out / folder / "results.log").read_text().splitlines():
            m = re.match(r"A43e7000 s0 wh(\d+): .*per-run success \[(\d)\] steps \[(\d+)\] coll \[(\d+)\]", line)
            if not m:
                continue
            w, ok, steps, coll = map(int, m.groups())
            z = np.load(out / folder / f"A43e7000_s0_wh{w}.npz")
            live = z["live"][:, 0] > 0
            err, dist = z["err"][live, 0], z["dist"][live, 0]
            table.append({
                "world_seed": w, "start": start, "goal_side": "right" if w in RIGHT else "left",
                "success_epoch7000": ok, "success_epoch7500": old[w, start]["success"], "steps": steps,
                "collisions": coll, "err_mean": err.mean(), "dist_min": dist.min(), "dist_end": dist[-1],
            })  # fmt: skip
    assert len(table) == 30
    bad = [r for r in table if not r["success_epoch7000"]]
    for side in ("left", "right"):
        rows = [r for r in table if r["goal_side"] == side]
        print("epoch 7000, goal", side, sum(r["success_epoch7000"] for r in rows), "of", len(rows))
    print("failed", len(bad), "ending far", sum(r["dist_end"] > FAR for r in bad), "median closest, end",
          *(np.median([r[k] for r in bad]) for k in ("dist_min", "dist_end")))  # fmt: skip
    write_csv("a43_epoch7000_warehouse.csv", table)


if __name__ == "__main__":
    failures()
    training()
    tracks()
    epoch7000()
