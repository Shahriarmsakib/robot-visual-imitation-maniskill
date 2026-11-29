# Estimating the IDM's shrinkage from data available in practice (labels only, no policy)

Question: the 60k-step IDM shrinks x (slope of prediction on truth ≈ 0.75). Can that slope be estimated from the
labelled demos alone, so the labels can be divided by it?

Method (`scripts/idm_sweep.py --calibrate-holdout 20`): N = 100 labelled demos, seed 1, our small IDM, 3 frames,
60k steps, warm-up and linear decay (`idm60k_wl`). A second IDM with the same settings is trained on 80 of the 100
labelled demos; its per-axis slope on the 20 held out is the scale estimate. The main IDM's labels for the 900
action-free demos are divided by it. One seed, Mac, no policy trained.

## Result (`calibration_N100_seed1.json`, `label_error_structure.json`)

| Labels (900 action-free demos) | Step R² x / y / z | Slope x / y / z | Error lag-1 autocorr x / y / z | 30-step displacement R² x / y / z |
|---|---|---|---|---|
| Main IDM, raw | 0.74 / 0.94 / 0.95 | 0.75 / 0.94 / 0.96 | 0.81 / 0.74 / 0.78 | 0.86 / 0.97 / 0.98 |
| Divided by the held-out slope | 0.20 / 0.92 / 0.94 | **1.38** / 1.06 / 1.04 | 0.80 / 0.73 / 0.78 | 0.52 / 0.96 / 0.98 |

Held-out estimate: slope x 0.55, y 0.89, z 0.92 (20 demos, 1,511 transitions); the 80-demo IDM's x R² on them was 0.45.

**The calibration fails on x.** The 80-demo IDM shrinks x much more (0.55) than the 100-demo IDM does on the
action-free demos (0.75), so dividing by 0.55 overshoots (slope 1.38) and x gets worse (R² 0.74 → 0.20). y and z
are slightly overcorrected (1.04–1.06). We cannot tell from one seed whether the gap comes from training on 20 fewer
demos or from the small held-out set. As in the earlier 3k-step test (`../labeller_smoke/README.md`), a hold-out
scale estimate is biased towards too much shrinkage, because the held-out IDM is weaker than the one it calibrates.

Shape of the shrinkage (main IDM, x, ten bins of the true action): predicted / true is 0.76 in the lowest and
highest bins and 0.58–0.96 in between, so a single scale fits the large actions reasonably well.

Not run: no policy was trained on these labels.

## Second method: variance matching (`varmatch_check.json`)

An IDM trained with squared error predicts the conditional mean of the action, so its errors are uncorrelated with
its predictions and var(labels) = slope × var(true). Per axis, the slope is estimated as var(labels on the 900
action-free demos) / var(true actions of the 100 labelled demos 0–99), and the labels are divided by it. No true action
of an action-free demo is used, and no second IDM. Checked on every valid label set we have
(`scripts/varmatch_check.py`; the Kaggle labels are compared with the Mac copy of the true actions):

| Label set | Estimated slope x / y / z | True slope x / y / z | After rescaling x / y / z | x step R² raw → rescaled |
|---|---|---|---|---|
| Mac seed 1 `idm60k_wl` | 0.80 / 1.02 / 0.89 | 0.75 / 0.94 / 0.96 | 0.95 / 0.92 / 1.07 | 0.74 → 0.69 |
| Kaggle seed 0 `idm60k` | 0.82 / 0.95 / 0.93 | 0.73 / 0.90 / 0.97 | 0.90 / 0.95 / 1.05 | 0.68 → 0.62 |
| Kaggle seed 0 `idm_morin` | 0.77 / 0.97 / 0.86 | 0.73 / 0.92 / 0.94 | 0.96 / 0.95 / 1.09 | 0.73 → 0.66 |
| Kaggle seed 1 `idm_morin` | 0.76 / 0.98 / 0.86 | 0.74 / 0.93 / 0.94 | 0.98 / 0.95 / 1.09 | 0.76 → 0.69 |
| Kaggle seed 2 `idm60k_wl` | 0.75 / 0.98 / 0.88 | 0.75 / 0.92 / 0.95 | 1.00 / 0.94 / 1.09 | 0.79 → 0.73 |
| Kaggle seed 2 `idm_morin` | 0.80 / 0.98 / 0.86 | 0.76 / 0.93 / 0.94 | 0.95 / 0.94 / 1.09 | 0.75 → 0.70 |

(The collapsed seed-1 `idm60k` labels are constant and skipped.) Variance matching removes most of the x shrinkage
in all six sets (x slope 0.90–1.00), leaves y almost unchanged and overcorrects z (1.05–1.09); z is underestimated,
probably because z actions spread a little differently in the labelled and action-free demos. x step R² drops by
0.05–0.07, as expected when scaling up labels that carry errors; dividing the Mac labels by their true slope gives
0.66, so this loss comes with any correct rescale. Simple temporal smoothing (5-step mean, Mac labels) raised x R² to
0.80 but left the slope at 0.74, so it does not address shrinkage.

Policy test (session 22, seed 1, plan and prediction in
[`experiments/phase3_idm_rescale.md`](../../../experiments/phase3_idm_rescale.md)): labels rescaled this way gave
**10/100**, against 24 for the same IDM's raw labels (p = 0.007). Better slopes did not give a better policy;
see [`../idm_budget/README.md`](../idm_budget/README.md).
