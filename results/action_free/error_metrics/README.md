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

## Does it carry over to PullCube? (exploratory, 2026-12-05)

Post-hoc, no new training. Script: `scripts/paper_figs/pullcube_error_metrics.py`; numbers:
[`pullcube_error_metrics.json`](pullcube_error_metrics.json). The same measures for the six PullCube label sets that
policies were trained on (raw 60k-IDM labels and anchored labels, seeds 0–2; sessions 37–41). The Kaggle kernels did
not keep their converted demos, so the true actions come from a CPU replay of the same 1,000 RL demos on the Mac
(797 kept, Kaggle 796; actions clipped to [−1, 1] as on Kaggle). Label episodes are matched to replayed ones by an
order-preserving alignment: 671–686 of 696 per file; the rest are left out. On the matched episodes the raw-IDM
per-step R² (seed 0: x 0.948, y 0.948, z 0.978) is within about 0.01 of what the Kaggle kernel reported
(0.936, 0.945, 0.974).

| Labels (PullCube) | Success | Per-step RMSE | Slope | Error autocorr. | 10-step drift | Drift growth (10-step / 1-step) |
|---|---|---|---|---|---|---|
| Raw IDM, seeds 0 / 1 / 2 | 79 / 82 / 80 | 0.109 / 0.119 / 0.112 | 0.95–0.96 | 0.29–0.34 | 0.703 / 0.827 / 0.710 | 6.4–6.9 |
| Anchored, seeds 0 / 1 / 2 | 82 / 84 / 84 | 0.110 / 0.115 / 0.110 | 0.92–0.93 | −0.02 to −0.01 | 0.378 / 0.380 / 0.366 | 3.3–3.4 |
| *PickCube raw IDM (60k), seeds 0 / 1 / 2* | *17 / 24 / 31* | *0.026 / 0.028 / 0.025* | *0.86–0.88* | *0.81–0.84* | *0.218 / 0.229 / 0.200* | *8.1–8.4* |
| *PickCube anchored, seeds 0 / 1 / 2* | *64 / 86 / 78* | *0.016* | *0.95–0.97* | *0.74–0.77* | *0.099 / 0.096 / 0.111* | *6.1–6.8* |

PickCube rows from `error_metrics.json`. Random errors would give a growth of √10 ≈ 3.2.

**Reading.**
- **The drift level does not carry over between tasks.** PullCube's raw IDM labels drift about three times as much
  over 10 steps as PickCube's (0.70–0.83 vs 0.20–0.23 action units), yet their policies reach true-label success
  (80.3 vs 78.3, three-seed means). Anchoring halves PullCube's drift (to 0.37–0.38) and success barely moves (83.3).
  A drift level that breaks one task need not break another, so the 10-step drift ranks label sets *within* a task;
  it is not a threshold that holds across tasks.
- PullCube's per-step errors are about four times larger in absolute terms than PickCube's (its RL actions are
  larger: 40% of action values were clipped on Kaggle), which accounts for much of the larger drift. Relative to the
  per-step error, raw IDM errors on PullCube grow less over 10 steps (6.4–6.9×) than on PickCube (8.1–8.4×), they
  shrink the motion less (slope 0.95 vs 0.87) and persist less (0.3 vs 0.8); anchored errors grow about as random
  ones would (3.3×).
- Why PullCube tolerates this much drift is not tested. Candidates: short episodes (median 12 steps, so a 10-step
  window spans most of an episode), commands that saturate at the ±1 limit (so summed commands overstate the motion
  actually executed), and a target radius (10 cm) that is generous for the motion involved.

**What it does not show.** One training seed per label file; true actions from a Mac replay rather than the Kaggle
conversion (about 2–4% of episodes unmatched per file); six label sets from two labellers, too few for a correlation
within PullCube.
