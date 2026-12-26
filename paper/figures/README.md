# Figures of the paper

PDF for LaTeX, EPS for submission. All are 178 mm wide: use `figure*` with `\includegraphics[width=\textwidth]` (the text is 174 mm wide), sans serif 7-8 pt, vector; the two pictures in
`worlds` are 400 dpi. Line style, marker or label carries the meaning too, so they also work in black and white. Check the rules of the
chosen journal before submission.

| Figure | File | Script (`scripts/analysis/`) |
| --- | --- | --- |
| 1 | `system` | `paper_figures.py` |
| 2 | `worlds` | `paper_figures.py` |
| 3 | `foot_contacts` | `paper_figures.py`, data `docs/data/gait/` from `scripts/tools/gait_check.py --save` |
| 4 | `success_by_checkpoint` | `checkpoint_summary.py` |
| 5 | `error_success_vs_failed` | `slam_error_analysis.py` |
| 6 | `tracks_warehouse_A43` | `checkpoint_summary.py` |

## Captions

1. **System.** The high-level policy sends a forward speed and a turn rate to a frozen low-level policy. A and B differ only in the
   pose used in training; both are tested with the SLAM pose.
2. **Test worlds.** Examples of a maze (a, b) and a warehouse (c, d). (a) and (c) show the simulation, with the goal in green; (b) and
   (d) show the plan. Triangle: start; yellow circle: goal; gray: inner walls or racks.
3. **Foot contacts of the low-level policy** at a commanded speed of 0.5 m/s, one robot per policy. Bars: foot on the ground (FL front
   left, FR front right, HL hind left, HR hind right); the two colors are the two diagonal pairs. Numbers: share of a 10 s window on
   the ground. The policies in (b) and (c) were trained further from the one in (a).
4. **Success at six training checkpoints** of policies A and B, tested with the SLAM pose. Each point is 20 runs (10 worlds, 2 starts).
   Noise: standard deviation of the camera noise on the SLAM images (0-255 scale).
5. **Mean SLAM position error per run** for successful and failed runs. A was trained with the true pose and B with the SLAM pose; both
   were tested with the SLAM pose. Each marker is one run; black lines and numbers show the median (m). Two training seeds are combined.
   The vertical axis is logarithmic.
6. **Paths of policy A (seed 43)** in the ten test warehouses at six checkpoints, without camera noise, first start. Solid blue: goal
   reached; dashed orange: failed; yellow circle: goal; black dot: start; gray: racks. After epoch 6900 the policy mostly walks past the
   goal aisle.
