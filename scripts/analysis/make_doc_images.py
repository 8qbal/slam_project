"""Pictures and page docs/GALLERY.md from the existing videos and evaluation traces (no simulation).

    uv run --no-sync --with imageio-ffmpeg python scripts/analysis/make_doc_images.py

Writes to docs/img/gallery/:

- worlds/       the 20 test worlds from above, without the robot
- tracks/       one picture per recorded run: the robot drawn at every half second (blue = start, red = end)
- sequences/    one strip per recorded run: six moments from start to end
- error_curves/ SLAM error and distance to the goal over time, per world and noise level, all policies and starts
- stills/       single frames from the older videos in output/videos

Recording changes a run, so tracks and sequences show repeats of the evaluation runs, not the scored runs.
"""

import re
import subprocess

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from slam_error_analysis import POLICIES, ROOT, sources

OUT = ROOT / "docs/img/gallery"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RECORDED = (  # (folder with results.log, label in the log -> name in the picture)
    (ROOT / "output/new_worlds_s43_video", {"A43": "A43", "B43": "B43"}),
    (ROOT / "output/a43_ep7000/video", {"A43e7000": "A43-epoch7000"}),
)
WORLD = {"maze": "maze", "wh": "warehouse"}
STILLS = {  # older video: name of the picture
    "low_level_walls_soft_mirror_turn": "low_level_walk",
    "slides/lowlevel_wallssoft_train": "low_level_training",
    "slides/slide19_maze_train": "high_level_training_mazes",
    "A2_GTtrained_mapA": "oct_A_mapA",
    "A2_GTtrained_mapB": "oct_A_mapB",
    "B2_cuVSLAM_mapA": "oct_B_mapA",
    "B2_cuVSLAM_mapB": "oct_B_mapB",
    "lstm_A_gt_maze1": "lstm_A_maze1",
    "lstm_A_gt_warehouse1": "lstm_A_warehouse1",
    "lstm_B_cuvslam_maze1": "lstm_B_maze1",
    "lstm_B_cuvslam_warehouse1": "lstm_B_warehouse1",
}


def frames(mp4, fps=2.0):
    cmd = [FFMPEG, "-loglevel", "error", "-i", str(mp4), "-vf", f"fps={fps},scale=1280:720"]
    raw = subprocess.run([*cmd, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 720, 1280, 3)


def save(img, path, title=None):
    img = Image.fromarray(img)
    if title:
        band = Image.new("RGB", (img.width, img.height + 34), "white")
        band.paste(img, (0, 34))
        ImageDraw.Draw(band).text((8, 6), title, fill="black", font=ImageFont.load_default(18))
        img = band
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=82, optimize=True)


def recorded_runs():
    for folder, names in RECORDED:
        if not (folder / "results.log").exists():
            print("skipped, not here:", folder)
            continue
        for line in (folder / "results.log").read_text().splitlines():
            m = re.match(r"(\w+) s(\d+) (maze|wh)(\d+): PROTO RESULT.*?success \[(\d)\] steps \[(\d+)\]", line)
            if not m or m[1] not in names:
                continue
            a = frames(next((folder / f"{m[1]}_s{m[2]}_{m[3]}{m[4]}").rglob("*.mp4")))[
                1:
            ]  # the first frame can be blank
            still = np.median(a[:: max(1, len(a) // 40)], axis=0)
            crop = slice(230, 1050)  # the world fills the middle of the picture
            world = f"{WORLD[m[3]]}{m[4]}"
            if names[m[1]] == "A43" and m[2] == "0":
                save(still[:, crop].astype(np.uint8), OUT / f"worlds/{world}.jpg", f"{WORLD[m[3]]} {m[4]}")
            img = still.copy()
            for i, frame in enumerate(a):
                t = i / (len(a) - 1)
                img[np.abs(frame - still).sum(axis=2) > 60] = (255 * t, 0, 255 * (1 - t))
            end = f"goal reached after {m[6]} steps" if m[5] == "1" else "failed (900 steps)"
            title = f"{names[m[1]]}, {WORLD[m[3]]} {m[4]}, camera noise {m[2]}: {end}"
            name = f"{world}_noise{m[2]}_{names[m[1]]}.jpg"
            save(img[:, crop].astype(np.uint8), OUT / "tracks" / name, title)
            six = [a[i][:, crop][::2, ::2] for i in np.linspace(0, len(a) - 1, 6).astype(int)]
            save(np.vstack([np.hstack(six[:3]), np.hstack(six[3:])]), OUT / "sequences" / name, title)


def error_curves():
    (OUT / "error_curves").mkdir(parents=True, exist_ok=True)
    for world, long in WORLD.items():
        for seed in range(11, 21):
            for noise in (0, 5):
                fig, axes = plt.subplots(2, 4, figsize=(15, 5.5), sharex=True, sharey="row")
                for log, labels, start in sources():
                    for label, p in labels.items():
                        z = np.load(log.parent / f"{label}_s{noise}_{world}{seed}.npz")
                        live = z["live"][:, 0] > 0
                        ok = not live[-1]  # the run ended before 900 steps
                        for ax, key in zip(axes[:, POLICIES.index(p)], ("err", "dist")):
                            v = z[key][live, 0]
                            ax.plot(v, color=f"C{start - 1}", lw=1.3, label=f"start {start}")
                            ax.plot(len(v) - 1, v[-1], "o" if ok else "x", color=f"C{start - 1}")
                for ax, p in zip(axes[0], POLICIES):
                    ax.set_title(p, fontsize=11)
                for ax in axes[1]:
                    ax.set_xlabel("step")
                axes[0, 0].set_ylabel("SLAM position error (m)")
                axes[1, 0].set_ylabel("distance to goal (m)")
                axes[0, 0].legend(frameon=False, fontsize=8)
                for ax in axes.flat:
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.set_ylim(bottom=0)
                fig.suptitle(f"{long} {seed}, camera noise {noise}   (o = goal reached, x = failed)", fontsize=12)
                fig.tight_layout()
                fig.savefig(OUT / f"error_curves/{long}{seed}_noise{noise}.png", dpi=75)
                plt.close(fig)


def stills():
    for video, name in STILLS.items():
        mp4 = ROOT / f"output/videos/{video}.mp4"
        if not mp4.exists():
            print("skipped, not here:", mp4)
            continue
        a = frames(mp4)
        for k, i in enumerate(np.linspace(1, len(a) - 1, 4).astype(int), 1):
            save(a[i], OUT / f"stills/{name}_{k}.jpg")


def gallery():
    """docs/GALLERY.md: every picture, as thumbnails that link to the full size."""

    def table(files, columns):
        cells = [f'<a href="img/gallery/{f}"><img src="img/gallery/{f}" width="{960 // columns}"></a>' for f in files]
        rows = [cells[i : i + columns] for i in range(0, len(cells), columns)]
        return ["<table>", *("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows), "</table>", ""]

    def find(pattern):
        return sorted(str(f.relative_to(OUT)) for f in OUT.glob(pattern))

    text = [
        "# Picture gallery",
        "",
        "Made by `scripts/analysis/make_doc_images.py`; do not edit by hand. Click a picture for the full size.",
        "",
        "- Tracks and sequences come from recorded runs (start 1). Recording changes a run, so they show the",
        "  behaviour, not the score. The scores are in [`EVAL_RESULTS.md`](EVAL_RESULTS.md).",
        "- Tracks: blue = start of the run, red = end, green circle = goal.",
        "- A = trained with the ground-truth pose, B = trained with the SLAM pose, 43 = training seed.",
        "",
        "Other figures: [`SLAM_ERROR_ANALYSIS.md`](SLAM_ERROR_ANALYSIS.md).",
        "",
        "## The 20 test worlds",
        "",
        *table(find("worlds/*.jpg"), 5),
    ]
    for world in WORLD.values():
        for noise in (0, 5):
            text += [f"## Tracks: {world}, camera noise {noise}", ""]
            text += table(find(f"tracks/{world}*_noise{noise}_*3.jpg"), 4)
    if extra := find("tracks/*_A43-epoch7000.jpg"):
        text += ["## Tracks: A43 at epoch 7000, warehouse, camera noise 0", "", *table(extra, 4)]
    text += [
        "## SLAM error and distance to the goal over time",
        "",
        "Evaluation runs (not recorded), three starts.",
        "",
    ]
    text += table(find("error_curves/*.png"), 2)
    text += ["## Sequences: six moments of each recorded run", ""]
    for world in WORLD.values():
        text += [
            f"<details><summary>{world}</summary>",
            "",
            *table(find(f"sequences/{world}*.jpg"), 3),
            "</details>",
            "",
        ]
    text += [
        "## Stills from older videos",
        "",
        "Low level, training worlds, and the October and November policies.",
        "",
    ]
    text += table(find("stills/*.jpg"), 4)
    (ROOT / "docs/GALLERY.md").write_text("\n".join(text).rstrip() + "\n")


if __name__ == "__main__":
    error_curves()
    stills()
    recorded_runs()
    gallery()
