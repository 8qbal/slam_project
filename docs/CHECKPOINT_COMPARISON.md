# A vs B at several checkpoints (2026-12-25)

**A** = trained with the ground-truth pose, **B** = trained with the cuVSLAM pose, the number is the training seed. All are tested
with the cuVSLAM pose.

## Conclusion

1. **There is no general winner.** Averaged over six checkpoints, B is clearly ahead only with seed 43 without camera noise. With seed 42
   A and B are about even.
2. **The checkpoint matters as much as the training pose.** The same training run goes from almost no warehouse success to 13-16 of 20
   between two checkpoints, or the other way.
3. **B is ahead in the mazes** in all four comparisons (two seeds, two noise levels). In the warehouses the sign changes. This split was
   not planned as a test, so it is an observation to check, not a proven result.
4. The earlier sentence "without noise B is ahead with both seeds" holds for the reported checkpoints, not for the average over
   checkpoints.

Two training seeds per condition are too few for a general rule.

## Results

Successes of 240 runs (6 checkpoints x 20 worlds x 2 starts), and the range over checkpoints (of 40):

| Camera noise | Seed | A | B | A: lowest-highest | B: lowest-highest | B - A | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 42 | 137 (57 %) | 124 (52 %) | 20-28 | 12-30 | -13 | 0.51 |
| 0 | 43 | 88 (37 %) | **137 (57 %)** | 9-23 | 15-29 | **+49** | **0.002** |
| 5 | 42 | 112 (47 %) | 102 (42 %) | 15-25 | 12-28 | -10 | 0.72 |
| 5 | 43 | 75 (31 %) | 93 (39 %) | 6-20 | 9-19 | +18 | 0.29 |

p = the planned sign-flip test over the 20 worlds, not corrected for the four comparisons (0.002 also passes a Bonferroni correction). It
covers other worlds, not other training seeds.

![Success by checkpoint](img/checkpoints/success_by_checkpoint.png)

### By checkpoint

Successes of 40 (maze of 20 + warehouse of 20):

| Noise | Policy | 6500 | 6700 | 6900 | 7100 | 7300 | 7500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | A42 | 23 (9+14) | 28 (14+14) | 21 (9+12) | 20 (6+14) | 25 (11+14) | 20 (11+9) |
| 0 | B42 | 12 (9+3) | 13 (12+1) | 12 (11+1) | 28 (15+13) | 30 (14+16) | 29 (13+16) |
| 0 | A43 | 16 (2+14) | 23 (9+14) | 16 (3+13) | 10 (9+1) | 9 (8+1) | 14 (13+1) |
| 0 | B43 | 18 (13+5) | 15 (13+2) | 25 (11+14) | 22 (9+13) | 28 (14+14) | 29 (14+15) |
| 5 | A42 | 23 (11+12) | 25 (12+13) | 17 (10+7) | 16 (2+14) | 16 (2+14) | 15 (7+8) |
| 5 | B42 | 14 (13+1) | 13 (12+1) | 12 (10+2) | 14 (11+3) | 21 (14+7) | 28 (14+14) |
| 5 | A43 | 13 (1+12) | 20 (6+14) | 17 (2+15) | 6 (4+2) | 9 (7+2) | 10 (10+0) |
| 5 | B43 | 18 (14+4) | 9 (8+1) | 19 (11+8) | 14 (7+7) | 14 (12+2) | 19 (11+8) |

- **Which policy wins depends on the epoch.** At epoch 6700 A is ahead in all four comparisons (8 to 15 of 40). At epochs 7300 and 7500 B is
  ahead in all four (5 to 19 of 40). The reported evaluation used epochs 7400 and 7500, in the part of training where B is ahead.
- B is not simply "slower to learn": A43 loses its warehouse success after epoch 6900, while B42 and B43 gain it. Whether B stays
  ahead after epoch 7500 was not tested.

### Mazes and warehouses (not planned as a test)

| B - A, of 120 | Noise 0, seed 42 | Noise 0, seed 43 | Noise 5, seed 42 | Noise 5, seed 43 |
| --- | --- | --- | --- | --- |
| Mazes: A vs B | 60 vs 74 (p 0.30) | 44 vs 74 (p 0.02) | 44 vs 74 (p 0.04) | 30 vs 63 (p 0.004) |
| Warehouses: A vs B | 77 vs 50 (p 0.06) | 44 vs 63 (p 0.06) | 68 vs 28 (p 0.04) | 45 vs 30 (p 0.15) |

Eight extra tests on ten worlds each, not corrected.

## What the robot does

Tracks of the scored runs (no noise, start 1). Rows are checkpoints, columns are worlds.

**A43 loses the turn into the goal aisle after epoch 6900.** Until then it turns in; later it walks past the aisle.

![A43 in the warehouses](img/checkpoints/tracks_warehouse_A43.png)

**B42 does the reverse:** it walks past until epoch 6900 and turns in from epoch 7100.

![B42 in the warehouses](img/checkpoints/tracks_warehouse_B42.png)

In the mazes A43 often stops just before the goal (epochs 6500-6900), and B43 walks in.

![A43 in the mazes](img/checkpoints/tracks_maze_A43.png)
![B43 in the mazes](img/checkpoints/tracks_maze_B43.png)

Other policies: [A42 warehouse](img/checkpoints/tracks_warehouse_A42.png), [B43 warehouse](img/checkpoints/tracks_warehouse_B43.png),
[A42 maze](img/checkpoints/tracks_maze_A42.png), [B42 maze](img/checkpoints/tracks_maze_B42.png).

## Recorded runs

Epoch 6700 (top row) and 7500 (bottom row), no noise, start 1; blue = start of the run, red = end, green circle = goal. In
warehouse 12, A43 reaches the goal early and misses it late; B42 and B43 do the reverse.

![Recorded runs in warehouse 12](img/checkpoints/video_tracks_warehouse12.jpg)
![Recorded runs in warehouse 16](img/checkpoints/video_tracks_warehouse16.jpg)
![Recorded runs in maze 12](img/checkpoints/video_tracks_maze12.jpg)
![Recorded runs in maze 16](img/checkpoints/video_tracks_maze16.jpg)

Recording changes a run: 5 of these 32 runs end differently from the scored ones, so they show the behaviour, not the score. The videos
are only on the local machine, in `videos/checkpoints/` (git-ignored): `compare_<world>.mp4` shows the eight runs side by side.

## Limits

- Two training seeds per condition. Checkpoints of one run are not independent samples, so six checkpoints do not replace more seeds.
- 20 worlds of two layout types. Maze 15 is almost never solved (1 of 96 runs), warehouses 14 and 20 rarely.
- 20 worlds run in one simulation here, one at a time in the reported evaluation. Checked on start 1 without noise (maze / warehouse of 10,
  here vs reported): A42 6/7 vs 6/7, B42 7/8 vs 7/7, A43 7/1 vs 6/0, B43 8/8 vs 8/8. Small differences, the same picture.
- Why the checkpoints swing is not proven (`SLAM_ERROR_ANALYSIS.md` section 3 has a likely reason).

## For the paper

- Report the mean and the range over checkpoints next to the fixed checkpoint, not one checkpoint alone.
- Safe sentence: "Averaged over six checkpoints, neither training pose was consistently better: with one training seed the policies were
  about even, with the other the policy trained with the SLAM pose reached the goal more often without camera noise."
- A general claim needs more training seeds.

## Files

| File | Content |
| --- | --- |
| [`data/checkpoints/per_run.csv`](data/checkpoints/per_run.csv) | One row per run (1920) |
| [`data/checkpoints/by_checkpoint.csv`](data/checkpoints/by_checkpoint.csv) | Successes per policy, checkpoint and noise level |

Scripts: `scripts/analysis/eval_checkpoints.py` (runs, needs Isaac Sim) and `scripts/analysis/checkpoint_summary.py` (tables and
figures; `--from_csv` works without the raw files). Videos: `scripts/analysis/checkpoint_videos.py`. Raw data (git-ignored): `output/checkpoints_ab/`.

## Plan (2026-12-24, written before the runs)

Warehouse success changes a lot between checkpoints of one training run (`SLAM_ERROR_ANALYSIS.md` section 3), so one checkpoint
per policy is not enough to compare A and B.

- **Policies:** A and B, training seeds 42 and 43, each at epochs 6500, 6700, 6900, 7100, 7300 and 7500 (the last 1000 epochs, equal
  steps). All count, none is picked. Warehouse results with the true pose were already known for some of these epochs.
- **Test:** the 20 evaluation worlds (mazes and warehouses 11-20), cuVSLAM pose, 900 steps, starts 1 and 2 of the reported
  evaluation, camera noise 0 and 5: 1920 runs. Script: `scripts/analysis/eval_checkpoints.py` (20 worlds in one simulation).
- **Report:** per training seed and noise level the mean success over the six checkpoints, and the lowest and highest checkpoint.
  A vs B: exact sign-flip test over the 20 worlds on the difference summed over checkpoints and starts. Four tests, not corrected.
- The 480 runs with the checkpoints fixed in advance (`EVAL_RESULTS.md` section 1) stay the main result.
