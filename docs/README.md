# Documentation

Start with `EVAL_RESULTS.md` for the results and `SYSTEM.md` for how it works.

| File | What it answers |
| --- | --- |
| [`EVAL_RESULTS.md`](EVAL_RESULTS.md) | What did we measure? A vs B first, older tests below |
| [`JAESIK_ANSWERS.md`](JAESIK_ANSWERS.md) | Short answers to Jaesik's three questions about the 480 runs |
| [`SLAM_ERROR_ANALYSIS.md`](SLAM_ERROR_ANALYSIS.md) | Does SLAM error explain the failures? And why A43 fails in the warehouse |
| [`CHECKPOINT_COMPARISON.md`](CHECKPOINT_COMPARISON.md) | Does A vs B depend on the checkpoint? Six checkpoints per policy, 1920 runs |
| [`GALLERY.md`](GALLERY.md) | What does it look like? Pictures of the worlds, robot tracks and runs |
| [`PAPER_OUTLINE.md`](PAPER_OUTLINE.md) | What will the paper say? Claims, sections, configuration, limits |
| [`SYSTEM.md`](SYSTEM.md) | How do the parts connect? Diagram, inputs and outputs of each policy |
| [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md) | Why is it built this way? And which choices are only a guess |
| [`ROADMAP.md`](ROADMAP.md) | What is still open? |
| [`HISTORY.md`](HISTORY.md) | What was done, and when? |
| [`low_level_reward.md`](low_level_reward.md) | Low level: reward, terrain, limp, turning |
| [`cuvslam.md`](cuvslam.md) | cuVSLAM: setup, frames, accuracy, test log |
| [`EVAL_2026-10-26.md`](EVAL_2026-10-26.md) | One night of tests: low-level terrains, noise, system load, ORB-SLAM3 |

How to run things: [`../scripts/README.md`](../scripts/README.md). Trained policies: [`../policies/README.md`](../policies/README.md).

## Words used everywhere

| Word | Meaning |
| --- | --- |
| Low level | The policy that walks (25 Hz). Frozen while the high level trains |
| High level | The policy that navigates to the goal (12.5 Hz); it sends speed commands to the low level |
| GT pose | Ground truth: the robot's true position from the simulator |
| **A** / **B** | High level trained with the GT pose / with the cuVSLAM pose |
| A42, B43, ... | The same with the training seed (42 or 43) |
| Camera noise 5 | Gaussian noise (0-255 scale) on the images cuVSLAM gets, to make it drift |
| Map A / Map B | The two warehouse maps of the reference draft; used in the Oct 2026 study |
| Reference, "paper Table n" | The draft by Li & Jeong (`references/main.pdf`, not yet published) |
