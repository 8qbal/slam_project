# SLAM error and navigation success (2026-12-24)

Analysis of the 480 existing evaluation runs of `EVAL_RESULTS.md` section 1. No new training and no new simulation runs.

480 runs = 4 policies x camera noise 0 / 5 x 20 worlds x 3 starts. **A** = trained with the ground-truth pose, **B** =
trained with the SLAM pose, the number is the training seed (42 or 43). All were tested with the cuVSLAM pose.

## Short answers

1. **Successful vs failed runs:** over the entire episode, failed runs have a larger SLAM error. Over the first 100 steps
   there is no clear difference at the same camera noise.
2. **Success vs error range:** success falls as the error over the entire episode grows, for both policies. No such trend
   is visible in the first 100 steps at the same camera noise.
3. **A43 in the warehouse:** SLAM error does not explain it. The policy walks past the entrance of the goal aisle and leaves
   the goal area again. Its success on this task also dropped during the last 400 training epochs.

These are observations from two training seeds per condition, not a general rule.

## How the error is measured

- Position error = distance between the cuVSLAM position and the true position, in the start frame, at every high-level
  step (0.08 s). Per run: the mean over a window. Heading error was not recorded.
- Windows: the **entire episode**, the **first 100 steps**, and as an extra the **first 190 steps** (the shortest run has
  194 steps, so this is about the longest window that every run has).
- **AUC** = chance that a random failed run has a larger error than a random successful run. 0.5 = no difference, 1 =
  always larger. The 95 % interval resamples whole worlds, because runs in the same world are not independent.

## 1. Error of successful and failed runs

Median of the mean position error per run (m), seeds 42 and 43 together:

| Policy, noise | Window | Successful | Failed | AUC (95 % interval) |
| --- | --- | --- | --- | --- |
| A, noise 0 (57 / 63 runs) | entire episode | 0.13 | 0.35 | 0.87 (0.72-0.97) |
| | first 100 steps | 0.060 | 0.061 | 0.46 (0.33-0.59) |
| A, noise 5 (46 / 74) | entire episode | 0.60 | 1.15 | 0.80 (0.69-0.88) |
| | first 100 steps | 0.19 | 0.16 | 0.42 (0.29-0.55) |
| B, noise 0 (89 / 31) | entire episode | 0.16 | 0.32 | 0.69 (0.44-1.00) |
| | first 100 steps | 0.058 | 0.072 | 0.59 (0.41-0.77) |
| B, noise 5 (55 / 65) | entire episode | 0.67 | 2.17 | 0.86 (0.72-0.96) |
| | first 100 steps | 0.19 | 0.20 | 0.49 (0.35-0.64) |

![Error of successful and failed runs](img/slam_error/error_success_vs_failed.png)

- The first 190 steps give the same picture as the first 100 (AUC 0.37-0.59).
- With both noise levels pooled, B has an AUC of 0.65 in the first 100 steps. That comes from mixing the noise levels: noise 5
  raises the error and lowers the success. Within one noise level it is gone.
- The entire-episode difference has two possible causes that this data cannot separate: a larger error makes the robot
  fail, or a failed run collects more error because it lasts the full 900 steps and keeps walking.

## 2. Success rate per error range

Successful runs / runs, both noise levels and both seeds:

| Mean error, entire episode (m) | A | B |
| --- | --- | --- |
| 0-0.25 | 53 / 68 (78 %) | 83 / 97 (86 %) |
| 0.25-0.5 | 23 / 57 (40 %) | 18 / 24 (75 %) |
| 0.5-1 | 15 / 53 (28 %) | 30 / 45 (67 %) |
| 1-2 | 10 / 44 (23 %) | 7 / 33 (21 %) |
| 2-3 | 1 / 9 (11 %) | 6 / 21 (29 %) |
| > 3 | 1 / 9 (11 %) | 0 / 20 (0 %) |

| Mean error, first 100 steps (m) | A | B |
| --- | --- | --- |
| 0-0.05 | 20 / 47 (43 %) | 31 / 38 (82 %) |
| 0.05-0.1 | 37 / 79 (47 %) | 47 / 70 (67 %) |
| 0.1-0.2 | 24 / 69 (35 %) | 41 / 75 (55 %) |
| 0.2-0.4 | 18 / 31 (58 %) | 21 / 44 (48 %) |
| > 0.4 | 4 / 14 (29 %) | 4 / 13 (31 %) |

![Success rate per error range](img/slam_error/success_by_error_range.png)

- Between 0.25 and 1 m, B succeeds more often than A. Part of this is A43 in the warehouse, which fails for another reason
  (section 3). Without those 60 runs A has 21 / 37 (57 %) at 0.25-0.5 m, 15 / 39 (38 %) at 0.5-1 m and 10 / 25 (40 %) at 1-2 m.
- So B is ahead below 1 m and not at 1-2 m. This does not show that B tolerates a large SLAM error better.
- The fall of B over the first-100-steps ranges again comes from mixing the noise levels: it is not there within noise 0 or
  within noise 5 (rows 2 and 3 of the figure).

## 3. Why A43 fails in the warehouse

A43 reaches the goal in 2 of 60 warehouse runs, but in 33 of 60 maze runs (A42: 31).

| Warehouse, 30 runs each | A42 | B42 | A43 | B43 |
| --- | --- | --- | --- | --- |
| Success, noise 0 | 19 | 23 | **2** | 24 |
| Success, noise 5 | 18 | 9 | **0** | 12 |
| Failed runs that end more than 9 m from the goal, noise 0 | 7 of 11 | 4 of 7 | **27 of 28** | 3 of 6 |
| Same, noise 5 | 4 of 12 | 8 of 21 | **28 of 30** | 6 of 18 |
| SLAM error when first within 4 m of the goal, noise 0: successful / failed (median, m) | 0.17 / 0.29 | 0.27 / 0.47 | 0.40 / 0.27 | 0.24 / 0.42 |

**It walks past the goal aisle.** The robot goes up the aisle next to the goal aisle, reaches the back cross aisle, passes the
entrance of the goal aisle about 3 m from the goal, and returns to the front through another aisle. B43 often takes the same way
but usually turns in; in some videos (for example warehouses 14 and 20) it also walks past.

![Tracks of A43 and B43 in the ten warehouses](img/slam_error/a43_b43_warehouse_tracks.png)

The tracks come from the videos of start 1 without noise. Recording changes a run, so they show the behaviour, not the
score (A43 reached the goal in warehouse 11 there, but not in the evaluation). The evaluation traces agree with them: the median closest distance is
3.0 m, and the runs end 17 m away (median).

**SLAM is not the cause.**

- Without noise, failed A43 runs have an error of 0.27 m when they first come within 4 m of the goal, about the same as
  successful B43 runs (0.24 m).
- A43 also failed 3 of 3 warehouse runs with the true pose (`EVAL_RESULTS.md` section 3).
- It is not collisions either: 2 in 60 runs.

**The side matters.** With the goal aisle left of the start (7 of the 10 warehouses), A43 succeeds in 0 of 42 runs. Its two successes have the
goal on the right (warehouses 14 and 20).

**Training was unstable.** The success rate on the warehouse aisle task during training was 0.64 at epochs 6901-7000 and fell to
0.30-0.38 from epoch 7201 to 7500. The checkpoint was fixed in advance at epoch 7500, so it was taken in this dip. A43 had a similar dip near epoch 5400
and recovered.

![Success on the aisle task during training](img/slam_error/training_aisle_rate.png)

Likely explanation, not proven: A43 did not learn, or lost late in training, the turn into the goal aisle. The training
rate is measured on other worlds, with random actions and also with easier starts, so it is not the same as the test score.
A test of an earlier A43 checkpoint (for example epoch 7000) in the same warehouses would check this without training. It would be a
diagnosis only: the result with the fixed epoch 7500 stays the reported one.

## Files

| File | Content |
| --- | --- |
| [`data/slam_error/per_run.csv`](data/slam_error/per_run.csv) | One row per run (480): success, steps, errors per window, distance to the goal |
| [`data/slam_error/success_vs_failed.csv`](data/slam_error/success_vs_failed.csv) | Section 1, also per seed, noise level and world type |
| [`data/slam_error/success_by_error_range.csv`](data/slam_error/success_by_error_range.csv) | Section 2, same splits, with 95 % Wilson intervals |
| [`data/slam_error/warehouse_failures.csv`](data/slam_error/warehouse_failures.csv) | Section 3, how the warehouse runs end |
| [`data/slam_error/training_aisle_rate.csv`](data/slam_error/training_aisle_rate.csv) | Section 3, aisle success during training, per 100 epochs |

Scripts: `scripts/analysis/slam_error_analysis.py` (sections 1-2; `--from_csv` repeats them from `per_run.csv` without the raw
files) and `scripts/analysis/a43_warehouse_analysis.py` (section 3; needs the local logs and videos for the last two
figures). The raw `.npz` files are in `output/` (git-ignored).

One outlier: A43, maze 20, start 1, noise 0 lost tracking early (mean error 19.7 m) and failed. It is included.
