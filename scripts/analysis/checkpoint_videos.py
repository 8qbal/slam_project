"""Collect the recordings behind docs/CHECKPOINT_COMPARISON.md in videos/ (git-ignored), draw their tracks for the docs.

    uv run --no-sync --with imageio-ffmpeg python scripts/analysis/checkpoint_videos.py

Reads output/checkpoint_videos (epoch 6700, and A42 / B42 at 7500) and output/new_worlds_s43_video (A43 / B43 at 7500),
all start 1 without camera noise. Writes per world videos/checkpoints/compare_<world>.mp4 (four policies x two epochs,
double speed), the single clips, and docs/img/checkpoints/video_tracks_<world>.jpg (blue = start, red = end).
Recording changes a run, so these show behaviour, not the score.
"""

import re
import shutil
import subprocess

import numpy as np
from make_doc_images import FFMPEG, WORLD, frames
from PIL import Image, ImageDraw, ImageFont
from slam_error_analysis import ROOT

NEW, OLD = ROOT / "output/checkpoint_videos", ROOT / "output/new_worlds_s43_video"
VIDEOS, IMG = ROOT / "videos/checkpoints", ROOT / "docs/img/checkpoints"
POLICIES, EPOCHS, WORLDS = ("A42", "B42", "A43", "B43"), (6700, 7500), ("maze12", "maze16", "wh12", "wh16")
FPS, HEAD = 5, 30  # source frames per second used, height of the title band


def clip(policy, epoch, world):
    """Frames (cropped to the world), success and steps of one recorded run."""
    folder, label = (OLD, policy) if policy[1:] == "43" and epoch == 7500 else (NEW, f"{policy}e{epoch}")
    log = (folder / "results.log").read_text()
    m = re.search(rf"^{label} s0 {world}: PROTO RESULT.*?success \[(\d)\] steps \[(\d+)\]", log, re.M)
    mp4 = next((folder / f"{label}_s0_{world}").rglob("*.mp4"))
    return mp4, frames(mp4, FPS)[1:, ::2, 230:1050:2], m[1] == "1", int(m[2])


def titled(img, text, ok):
    out = Image.new("RGB", (img.shape[1], img.shape[0] + HEAD), "white")
    out.paste(Image.fromarray(img), (0, HEAD))
    ImageDraw.Draw(out).text((6, 6), text, fill=(20, 110, 50) if ok else (180, 40, 30), font=ImageFont.load_default(15))
    return np.asarray(out)


def tracks(a):
    still = np.median(a[:: max(1, len(a) // 40)], axis=0)
    img = still.copy()
    for i, frame in enumerate(a[::3]):
        t = 3 * i / len(a)
        img[np.abs(frame - still).sum(axis=2) > 60] = (255 * t, 0, 255 * (1 - t))
    return img.astype(np.uint8)


VIDEOS.mkdir(parents=True, exist_ok=True)
for world in WORLDS:
    name = re.sub(r"[a-z]+", lambda m: WORLD[m[0]], world)
    runs = {}
    for epoch in EPOCHS:
        for policy in POLICIES:
            mp4, a, ok, steps = clip(policy, epoch, world)
            shutil.copy(mp4, VIDEOS / f"{name}_{policy}_epoch{epoch}_{'success' if ok else 'failed'}.mp4")
            runs[policy, epoch] = a, f"{policy}, epoch {epoch}: {f'goal, {steps} steps' if ok else 'failed'}", ok
            print(name, runs[policy, epoch][1], len(a), "frames")

    def grid(pick):
        return np.vstack([np.hstack([titled(pick(runs[p, e][0]), *runs[p, e][1:]) for p in POLICIES]) for e in EPOCHS])

    Image.fromarray(grid(tracks)).save(IMG / f"video_tracks_{name}.jpg", quality=85, optimize=True)
    n = max(len(a) for a, _, _ in runs.values())
    h, w = grid(lambda a: a[0]).shape[:2]
    cmd = [
        FFMPEG,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(2 * FPS),
    ]
    cmd += ["-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(VIDEOS / f"compare_{name}.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for i in range(n):  # a finished run keeps its last frame
            ff.stdin.write(grid(lambda a, i=i: a[min(i, len(a) - 1)]).tobytes())
        ff.stdin.close()
    assert ff.returncode == 0, f"ffmpeg failed for {name}"
