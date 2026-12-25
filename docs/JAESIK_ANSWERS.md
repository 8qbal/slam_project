# Answers to Jaesik's questions (2026-12-25)

Asked on 2026-12-24: one more analysis of the existing 480 evaluation runs, without new training. Position errors over the entire
episode and over the first 100 steps.

**A** = high level trained with the ground-truth (GT) pose, **B** = trained with the SLAM pose; the number is the training seed (42 or 43).
480 runs = 4 policies x camera noise 0 / 5 x 20 worlds x 3 starts, all tested with the cuVSLAM pose. Full analysis:
[`SLAM_ERROR_ANALYSIS.md`](SLAM_ERROR_ANALYSIS.md).

| Question | Short answer |
| --- | --- |
| 1. SLAM error of successful vs failed runs | Failed runs have a larger error over the entire episode. In the first 100 steps there is no clear difference |
| 2. Success rate per SLAM error range | Success falls as the entire-episode error grows, for both policies. No such trend in the first 100 steps at the same camera noise |
| 3. Why A43 fails in the warehouse | Not explained by SLAM error. It lost the last left turn into the goal aisle late in training |

## 1. Do failed runs have a larger SLAM position error?

**Over the entire episode yes, over the first 100 steps no.** Median over runs of the mean position error (m), both seeds together:

| Policy, camera noise | Entire episode: success / failed | First 100 steps: success / failed |
| --- | --- | --- |
| A, noise 0 | 0.13 / 0.35 | 0.060 / 0.061 |
| A, noise 5 | 0.60 / 1.15 | 0.18 / 0.16 |
| B, noise 0 | 0.16 / 0.32 | 0.058 / 0.072 |
| B, noise 5 | 0.67 / 2.17 | 0.19 / 0.20 |

![Error of successful and failed runs](img/slam_error/error_success_vs_failed.png)

So the early error does not predict the result. The entire-episode difference does not prove that SLAM error causes the failures:
a failed run lasts the full 900 steps, so it also has more time to collect error. This data cannot separate the two.

## 2. How does the success rate change with the SLAM error?

**It falls as the entire-episode error grows, for both policies.** Successful runs / runs, both seeds and noise levels:

| Mean error, entire episode (m) | A | B |
| --- | --- | --- |
| 0-0.25 | 53 / 68 (78 %) | 83 / 97 (86 %) |
| 0.25-0.5 | 23 / 57 (40 %) | 18 / 24 (75 %) |
| 0.5-1 | 15 / 53 (28 %) | 30 / 45 (67 %) |
| 1-2 | 10 / 44 (23 %) | 7 / 33 (21 %) |
| 2-3 | 1 / 9 (11 %) | 6 / 21 (29 %) |
| > 3 | 1 / 9 (11 %) | 0 / 20 (0 %) |

![Success rate per error range](img/slam_error/success_by_error_range.png)

- B is ahead below 1 m, but not at 1-2 m, and above 2 m there are few A runs. This does not show that B tolerates a large error better.
- Part of the gap between 0.25 and 1 m is A43 in the warehouse, which fails for another reason (question 3).
- First 100 steps: at the same camera noise there is no clear trend. With both noise levels pooled, B seems to fall, but only because noise 5
  raises the error and lowers the success at the same time.

## 3. Why does A43 perform so poorly in the warehouse?

**SLAM error does not explain it. A43 lost the last left turn into the goal aisle late in training.** It reaches the goal in 2 of 60
warehouse runs (33 of 60 in the mazes).

- **Not SLAM:** without noise, failed A43 runs have an error of 0.27 m when they first come within 4 m of the goal, about the same as
  successful B43 runs (0.24 m). A43 also fails with the GT pose.
- **What happens:** it walks up the aisle next to the goal aisle, passes the entrance of the goal aisle about 3 m from the goal, and
  goes back through another aisle.
- **The last turn is what fails** (extra simulation test with the GT pose, goal on the left): A43 alone reaches 0 of 32. If B43 takes over at the
  back cross aisle, 30 of 32.
- **It could do it before:** same test, A43 reaches 31 of 32 at epoch 6900 and 0 of 32 at epoch 7500, the reported checkpoint. With the SLAM
  pose it shows the same drop: 13-14 of 20 warehouse runs up to epoch 6900, 1 of 20 from epoch 7100.
- **Why training lost it is not proven.** Likely: the reward hardly drops when the last turn is missed, because most of it is paid for getting
  closer to the goal.

![Tracks of A43 at six checkpoints](img/checkpoints/tracks_warehouse_A43.png)

### What this means for A vs B

The other policies also change a lot between checkpoints, so the large A43-B43 warehouse gap should not be read as an effect of the training
pose alone. We therefore tested six checkpoints per policy (1920 extra runs, no new training). Successes of 240, A vs B:

| | Seed 42 | Seed 43 |
| --- | --- | --- |
| No camera noise | 137 vs 124 (p 0.51) | 88 vs 137 (p 0.002) |
| Camera noise 5 | 112 vs 102 (p 0.72) | 75 vs 93 (p 0.29) |

Neither training pose is consistently better. Details: [`CHECKPOINT_COMPARISON.md`](CHECKPOINT_COMPARISON.md).

## Limits

Two training seeds per condition, so these are observations, not a general rule. The error is position only; heading error was not
recorded.

## Requested files

| Request | Where |
| --- | --- |
| Analysis scripts | [`slam_error_analysis.py`](../scripts/analysis/slam_error_analysis.py) (questions 1-2), [`a43_warehouse_analysis.py`](../scripts/analysis/a43_warehouse_analysis.py), [`probe_a43_turn.py`](../scripts/analysis/probe_a43_turn.py) and [`a43_turn_summary.py`](../scripts/analysis/a43_turn_summary.py) (question 3) |
| One row per run (480) | [`per_run.csv`](data/slam_error/per_run.csv) |
| Question 1 | [`success_vs_failed.csv`](data/slam_error/success_vs_failed.csv) (also per seed, noise and world type) |
| Question 2 | [`success_by_error_range.csv`](data/slam_error/success_by_error_range.csv) |
| Question 3 | [`warehouse_failures.csv`](data/slam_error/warehouse_failures.csv), [`a43_turn_probe.csv`](data/slam_error/a43_turn_probe.csv) |
| Six checkpoints | [`per_run.csv`](data/checkpoints/per_run.csv), [`by_checkpoint.csv`](data/checkpoints/by_checkpoint.csv) |

The raw `.npz` files are not on GitHub; `slam_error_analysis.py --from_csv` repeats questions 1-2 from the CSV.

His earlier request, a second training seed with the checkpoint fixed in advance, is answered in
[`EVAL_RESULTS.md`](EVAL_RESULTS.md) sections 1 and 3.
