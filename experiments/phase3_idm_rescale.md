# Phase 3: does removing the IDM's shrinkage recover the policy? (plan and prediction, written before the policy runs)

## Why

Policies trained on 60k-step IDM labels succeed in 27–39 / 100 episodes against 95–97 with true labels (sessions
19–21, [`results/action_free/idm_budget/README.md`](../results/action_free/idm_budget/README.md)). The labels look
accurate per step (R² 0.68–0.79 on x, 0.92–0.95 on y and z) but shrink x: the slope of labels on true actions is
0.73–0.76 on x, 0.90–0.97 on y and z. Success is level with the synthetic ×0.7 x/y shrinkage condition (23–26).
If shrinkage is what limits the policy, undoing it should recover most of the gap.

## How the scale is estimated (only data available in practice)

1. Hold-out calibration (tried first, Mac, seed 1, labels only): a second IDM trained on 80 of the 100 labelled demos
   measures the slope on the 20 held out. It shrinks x more than the main IDM (0.55 vs 0.75), so dividing by it
   overshoots (x slope 1.38, R² 0.74 → 0.20). Rejected. Details:
   [`results/action_free/idm_calibration_mac/README.md`](../results/action_free/idm_calibration_mac/README.md).
2. **Variance matching (used here).** An IDM trained with squared error predicts the conditional mean of the action;
   its errors are then uncorrelated with its predictions, so var(labels) = slope × var(true). Per axis, the slope is
   estimated as var(labels on the 900 action-free demos) / var(true actions of the 100 labelled demos), assuming both
   come from the same expert, and the labels are divided by it. No true action of an action-free demo is used. All
   three axes are rescaled by the same rule (decided before any policy run; not chosen per axis).

Label check on the six valid label sets we have (Mac seed 1 and Kaggle seeds 0–2, `scripts/varmatch_check.py`,
[`varmatch_check.json`](../results/action_free/idm_calibration_mac/varmatch_check.json)): the x slope goes from
0.73–0.76 to 0.90–1.00; y from 0.90–0.94 to 0.92–0.95; z is overcorrected from 0.94–0.97 to 1.05–1.09. Step R² on x
drops by 0.05–0.07 (larger labels carry larger errors), as it does when dividing by the true slope.

## Design: session 22

Seed 1, main account, runner `scripts/run_phase3_noise.sh`:

- GPU 0, `idm60k_wl`: our small IDM, 3 frames, 60k steps, learning rate with warm-up and linear decay (as seed 2,
  session 21). Replaces the seed-1 `idm60k` run whose IDM collapsed.
  `ARGS1="idm:--offsets 0 1 2 --steps 60000 --schedule warmup_linear --log-every 5000 --rescale-varmatch"`
- GPU 1, `idm60k_wl_vm`: the same IDM's labels rescaled by variance matching. `ARGS2="idmvm:idm60k_wl"`
- Policy: ACT RGB, 12k steps, same settings as every other run. Read on the CPU failure analysis (100 episodes, scene
  seed 10000), paired exact McNemar tests against `idm60k_wl` of the same session, the seed-1 upper bound (97),
  `xy_shrink07` (23) and `xy025_ar09` (48).

Estimated time on a T4: IDM ~22 min, two policies in parallel ~3.5 h, setup ~20 min: about 4.5 GPU-hours.

## Prediction (written 2026-11-28, before any policy was trained on rescaled labels)

Raw `idm60k_wl` at seed 1: about 30 (the other seeds gave 27–39).
For `idm60k_wl_vm`:

1. If shrinkage is the main cause: success ≥ ~80, well above the raw labels of the same session.
2. If shrinkage and error persistence both matter (lag-1 error autocorrelation ≈ 0.8, as in `xy025_ar09`, 48–52
   at seeds 0–1 and 47 at seed 2): about 45–55.
3. If it stays near the raw labels (~30), shrinkage as we measure it does not explain the gap.

Risk: z is overcorrected (slope ≈ 1.05–1.09). If the outcome is 2 or 3, an x-only rescale would separate the
overshoot from persistence; that would be a follow-up, not a change to this design. One seed: a difference of up to
~22 episodes between seeds has been seen with mildly noisy labels, so only a large gain is read as a result.

## Outcome

Not run yet.
