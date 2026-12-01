# Which property of the labels predicts policy success? (exploratory, 2026-12-01)

Post-hoc analysis of existing runs; no new training. Script: `scripts/paper_figs/error_metrics.py`; numbers:
[`error_metrics.json`](error_metrics.json); figure: `paper/figures/fig_error_metrics.pdf`.

**Data.** PickCube, N = 100 labelled demos. 33 label sets on the 900 action-free demos, each the exact file a policy
was trained on (Kaggle output in `runs/kaggle_*/labels/`, local), or for two controlled-noise sets a CPU rebuild
from the logged arguments that matches the Kaggle metrics exactly (`xyz_cnnlevel`, `xyz_shrink_ar045`). True labels
are included as the error-free point. Success = CPU success at end on the usual 100 test scenes, averaged over the
training seeds that used that same file (1–3). Metrics on x, y, z (mean over the three), against the true actions:
per-step R² and RMSE, slope of label on true action, lag-1 error autocorrelation, gripper accuracy, and the error of
the displacement summed over h = 1, 2, 5, 10, 20, 30 steps (R² and RMSE). Spearman rank correlation with success;
95% interval from 2,000 bootstrap resamples of the label sets.

| Measure | ρ, all 33 sets | ρ, 14 sets with true gripper |
|---|---|---|
| Per-step R² | +0.56 [+0.18, +0.84] | +0.27 [−0.40, +0.80] |
| Per-step RMSE | −0.47 [−0.78, −0.04] | −0.22 [−0.77, +0.46] |
| Gripper accuracy | +0.45 [+0.09, +0.74] | (constant) |
| Error autocorrelation | −0.77 [−0.93, −0.49] | −0.69 [−0.98, −0.22] |
| Slope (shrinkage) | +0.84 [+0.62, +0.98] | +0.62 [+0.02, +0.97] |
| 5-step error (RMSE) | −0.81 [−0.93, −0.60] | −0.54 [−0.89, +0.09] |
| **10-step error (RMSE)** | **−0.86 [−0.95, −0.68]** | **−0.68 [−0.92, −0.15]** |
| 30-step error (RMSE) | −0.83 [−0.93, −0.63] | −0.62 [−0.89, +0.04] |

**Reading.** Per-step accuracy, the measure IDM studies report, is the weakest predictor of success; the error of
the motion accumulated over about 10 steps is the strongest, with shrinkage (slope) and error persistence close
behind. The correlation rises from 1 to 10 steps and then levels off (`fig_error_metrics` (c)). Examples: random
noise on x and y (per-step R² 0.25 there, 0.50 averaged over x, y, z) gives 94% success; shrinkage ×0.7 on x and y
(0.94 averaged) gives 25%.

**What it does not show.**
- No single measure explains every case: shrinkage ×0.7 has the same 10-step error as random noise at the CNN level
  (0.155 vs 0.156) but 25 vs 92% success. Errors that consistently point against the motion (shrinkage) hurt more
  than errors of the same size in random directions; slope and accumulated error both carry part of this.
- Exploratory and post hoc: the label sets were not designed for this test, they are not independent (same demos,
  related recipes, several seeds of one labeller), and their success values come from 1–3 training seeds. The
  intervals are wide, especially for the 14 true-gripper sets.
