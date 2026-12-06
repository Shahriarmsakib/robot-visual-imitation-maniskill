# Paper material

Figures are made by `scripts/paper_figs/` (shared look in `style.py`), from committed result files only; run each
script from that folder with the repo's Python. Output: `paper/figures/*.pdf` (vector, for the paper) and `*.png`
(preview).

| Figure | Script | Data |
|---|---|---|
| `fig_success` | `fig_success.py` | CPU success at end, N = 100, seeds 0–2 (`results/action_free/noise_sweep/paired_tests.json`) |
| `fig_stages` | `fig_stages.py` | same file, stage counts (grasped → success), mean and seed range |
| `fig_trajectories` | `fig_trajectories.py` (run from the repo root; needs local labels) | labels of session 25 (`runs/kaggle_s25/labels/`), rollout time series (`results/action_free/*/failure_analysis/metrics/timeseries_*.npz`) |
| `fig_error_metrics` | `error_metrics.py` (needs local labels), then `fig_error_metrics.py` | `results/action_free/error_metrics/error_metrics.json` |
| `fig_label_budget` | `fig_label_budget.py` | CPU success at end at N = 25, 50, 100, seeds 0–2, with labelled demos alone as reference (`results/action_free/noise_sweep/paired_tests.json`) |
| `fig_method` | `fig_method.py` (run from the repo root; needs the local h5 and the Mac labeller files) | page-1 overview: real frames, the seed-0 labeller's IDM / position CNN / fused labels on demo traj_478, mean success from `paired_tests.json` |
| `tables/predictions.tex` | `scripts/paper_tables/predictions.py` (data in the script, from `experiments/phase3_*.md`) | Table I: the 23 predictions written before their runs, grouped into 13 rows with outcomes; also writes `tables/predictions_full.md`, the full per-prediction list with thresholds and plan files. |

Colours are fixed per condition across all figures: true labels near-black, anchored labels (ours) blue, raw IDM
labels orange, random noise teal, structured errors (shrinkage, persistent noise) amber, reference conditions grey.
Checked for colour-vision deficiency (see `style.py`).

## What exists for the analysis figures (inventory, 2026-12-01)

- **Policy outcomes**: per-episode stage results for every evaluated condition, all committed
  (`results/action_free/*/failure_analysis/metrics/episodes_*.csv`; 66 conditions listed in `scripts/paired_tests.py`).
  Per-episode time series (gripper–cube distance etc.) for 70 of them (`timeseries_*.npz`).
- **Labels on the 900 action-free demos** (local only, `data/action_free/pseudo_labels/`, not committed): controlled
  noise (random, persistent, shrink ×0.7, ×0.4, random at R² 0.5, z + gripper noise), raw IDM labels (3k IDM at
  N = 5–100, 60k IDM, Morin et al. recipe), and every labeller output at N = 100 seed 0 (IDM, position CNN, fusion,
  fusion with error shuffling, true gripper variants) for both the 3k and 60k IDM. Session 31 (N = 25) labels in the
  Kaggle download.
- **Missing but reproducible on the CPU** from documented parameters (`scripts/make_noisy_labels.py`):
  `xyz_cnnlevel` and `xyz_shrink_ar045`.
- **Error-structure metrics** (step R², slope, lag-1 error autocorrelation, 30-step chunk R², per-episode offset)
  already computed by `scripts/label_error_structure.py`; multi-step drift is a small addition.
- Labels are one draw per condition; policy seeds differ only in training. Label analysis therefore uses one label
  set per condition, and success is the three-seed mean where three seeds exist.

## Draft captions

- `fig_success`: Task success on 100 test scenes (CPU simulation), N = 100 labelled demos plus 900 action-free demos
  labelled as shown; bars are the mean of three training seeds, dots the individual seeds. (a) True actions with a
  known error added: random per-step noise (step R² 0.25 on x, y), the same noise persisting over time (AR(1),
  ρ = 0.9), or actions shrunk towards zero. (b) Labels learned from the labelled demos; dashed line: true labels.
- `fig_stages`: Share of the 100 test episodes that reach each stage, mean of three training seeds; shaded band:
  range over the seeds (min–max). IDM labels grasp and lift almost as often as true labels but rarely bring the
  cube to the goal, the same pattern as actions shrunk ×0.7.
- `fig_error_metrics`: Which label-error measure predicts success (exploratory; 33 label sets on the 900 action-free
  demos, PickCube only, N = 100; success of the policy trained on each set, mean over 1–3 training seeds). (a) Every
  measure ranked by |Spearman ρ| with success, with 95% bootstrap intervals (sign folded so that higher means a better
  predictor); per-step R² 0.56, 10-step error 0.86, with slope (0.84) and error persistence (0.77) close behind.
  (b) Success against the RMSE of the displacement summed over 10 steps; highlighted: random and persistent noise,
  which have the same per-step R² (0.50) but 94 vs 49 success. The caption must say the measure ranks label sets within
  this task (PullCube tolerates more drift; Section VIII). Layout chosen 2026-12-05 (replaces the three-panel version).
- `fig_trajectories`: (a) Gripper displacement commanded by the labels of one action-free demo (cumulative sum of
  the x, y, z actions; 1 action unit = 10 cm), true vs raw IDM vs anchored labels (seed 0, the files the policies
  were trained on). Demo chosen by rule: median raw-IDM end-point error over the 900 demos (demo 478: IDM 9.7 cm,
  anchored 5.2 cm; medians over all demos 9.7 and 2.3 cm). The IDM labels lag in the final carrying move and command
  about half the true x displacement. (b) Cube-to-goal distance during the test episodes, median and interquartile
  range over 300 episodes (three training seeds × 100 scenes; log scale). Median final distance: true labels 1.0 cm,
  anchored 1.5 cm, shrunk ×0.7 4.3 cm, IDM 4.7 cm: policies trained on IDM labels carry the cube most of the way and
  stop short of the 2.5 cm goal tolerance, as with shrunk true actions.
- `fig_label_budget`: Task success (100 test scenes, CPU simulation) against the number of labelled demos N (drawn from
  demos 0–99), plus the same 900 action-free demos labelled by each method. Line: mean of three training seeds; open dots: seeds;
  numbers: mean advantage of anchored over raw IDM labels (paired exact tests, p ≤ 0.001 at each of the nine
  N-seed pairs). Grey: the N labelled demos alone, without the action-free demos (mean of three seeds: 0.3, 0.0, 6.3).
  Dashed: true labels on all 1000 demos. Below N = 100 the IDMs use LeakyReLU instead of ReLU, because
  the ReLU IDM failed to train on 25 demos.

- `fig_method`: Overview. (a) 100 labelled demos (frames and actions) and 900 action-free demos (frames only).
  (b) Raw labels come from an inverse dynamics model (IDM) that predicts each action from three consecutive frames;
  anchored labels fuse the IDM's motion with the gripper position a CNN reads from each frame (Kalman / RTS smoother).
  (c) The gripper path implied by each label set on one action-free demo, seen from above: small per-step IDM errors
  add up to a 9 cm miss at the end (x-y), while the anchored path ends 4 cm from the true one (Kaggle seed-0 label files, as in fig_trajectories) (demo chosen by its
  median raw-IDM end-point error). (d) Success of the ACT policy trained on each label set, 100 test scenes, mean of
  three seeds.

## Palette

Indigo #3b4ba8 (anchored, ours), copper #b5683e (raw IDM), teal #3d9c8c (random noise), ochre #d1b259 (structured
errors), ink #262626 (true labels), grey #c9c8c1 (references); set once in `scripts/paper_figs/style.py`. Chosen
2026-12-02 to replace a generic chart palette; colour-blind check (OKLab, Machado 2009) worst pair 10.1, distinct in
grey print.

## Optional later

- Predictions as a dot chart (one row per numerical prediction: tick at the bar, dot at the observed value, seed
  range as a bracket). Only the numerical predictions fit on one axis; the table stays the main version.
