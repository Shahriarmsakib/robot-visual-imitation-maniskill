# Phase 3: how the labels' value depends on the number of labelled demos (plan and prediction, written before the runs)

## Why

Every PickCube result in the core table uses N = 100 labelled demos. The paper is about label efficiency, so the main
comparison (raw IDM labels vs position-anchored labels, `fusion_i60`) is repeated with fewer labelled demos:
N = 25 and 50, three seeds each. The action-free pool stays the same 900 demos (100–999); the true-label upper bound
(96 on average) does not depend on N.

Earlier single-seed data point at N = 25 with the undertrained 3k IDM: 0 / 100 with or without pseudo-labels
([`results/action_free/policy_N25/README.md`](../results/action_free/policy_N25/README.md)).

## Design

Runner `scripts/run_phase3_noise.sh` with `N=25` or `N=50`, same ACT settings (12k steps), same evaluation (CPU
failure analysis, 100 scenes, scene seed 10000, paired exact McNemar tests).

- Labelled demos: the seed's fixed random draw of N ids from 0–99 (`labelled_split`, as for the N = 25 runs).
- `idm60k_wl`: raw labels from the 60k-step IDM trained on those N demos.
- `fusion_i60`: the fusion labeller with the 60k IDM. Its IDM and CNNs train on the first 80% of the N labelled ids
  and calibrate on the rest (20 / 5 at N = 25, 40 / 10 at N = 50; at N = 100 unchanged: 0–79 / 80–99). Gripper
  from that IDM. No true action of an action-free demo is used.

| Session | Account | N | Seed | GPU 0 | GPU 1 | Note |
|---|---|---|---|---|---|---|
| 29 | second | 25 | 0 | `idm60k_wl` | `fusion_i60` | (IDM diverged, see outcome) |
| 30 | second | 25 | 0 | `idm60k_wl` | `fusion_i60` | IDM gradient norm clipped to 1.0 |
| 31 | second | 25 | 0 | `idm60k_wl` | `fusion_i60` | IDM with LeakyReLU, no clipping (both conditions) |
| 32 | main | 50 | 0 | `idm60k_wl` | `fusion_i60` | LeakyReLU |
| 33 | second | 25 | 1 | `idm60k_wl` | `fusion_i60` | LeakyReLU |
| 34 | main | 25 | 2 | `idm60k_wl` | `fusion_i60` | LeakyReLU; launched with 3.5 GPU-hours of weekly quota left (~4.7 h needed) |
| 35 | third | 50 | 1 | `idm60k_wl` | `fusion_i60` | LeakyReLU |
| 36 | third | 50 | 2 | `idm60k_wl` | `fusion_i60` | LeakyReLU |

About 5 GPU-hours per session, six sessions. A policy trained on the N labelled demos alone (no action-free data)
is a possible later reference if compute allows.

## Prediction (written 2026-11-30, before any policy at N = 25 or 50 with these labellers)

1. `fusion_i60` is above raw IDM labels at every N and seed (N = 100: 64 / 86 / 78 vs 17 / 24 / 31).
2. Both fall as N falls, raw IDM labels faster: at N = 25 raw IDM labels average below 15.
3. The advantage of `fusion_i60` over raw labels (three-seed mean) is at least 15 episodes at N = 25 and at N = 50.

If `fusion_i60` collapses at N = 25 as well (mean below 15), anchoring needs more than 20 labelled demos to train
its position CNN, and the method's range is stated as N ≥ 50.

## Outcome (session 29, N = 25, seed 0, 2026-11-30)

Ran as designed (second account, `knusaibahafiz/phase3-n25-s29`, code 8ebdfaf). Results:
[`results/action_free/label_budget/README.md`](../results/action_free/label_budget/README.md).

CPU success at end: raw IDM labels **0 / 100**, `fusion_i60` **0 / 100**. Reached the cube: 0 vs 73 (p = 2e-22).

The 60k-step IDM failed to train at N = 25: its loss stayed at about 0.69 (a constant output; gripper at the majority
rate, motion R² ≈ 0), and the labeller's copy fitted its 20 demos by step 5k and then diverged. Fusion still built
good motion labels (R² 0.77 / 0.93 / 0.83) and its policy reached the cube in 73 episodes, but its gripper labels,
taken from that IDM, never close, so it never grasped.

1. Not tested at N = 25: both are 0, and the reason is the IDM's training failure, not the label structure.
2. Held formally (raw IDM labels 0), for the same reason.
3. Not tested.

## Fix to the IDM recipe (decided 2026-11-30, after seeing session 29)

The divergence reproduces on the Mac (N = 25, seed 0, 60k steps, labels checked on the first 100 action-free demos):
without clipping the loss falls to 0.0001 by step 9k, then jumps to 0.69 by step 10k and stays there (x, y, z R²
0.00, gripper 55.0% = majority). With the gradient norm clipped to 1.0 (`--grad-clip 1.0`, `LABELLER_IDM_CLIP=1.0`)
training is stable to 60k: x R² 0.31, y 0.79, z 0.85, gripper 85.9%.

From now on every label-budget session (N = 25 and 50) clips the IDM's gradient norm to 1.0, in both conditions.
The N = 100 results were trained without clipping and are not rerun; they did not diverge (loss smoothly to 0.0000),
so this is stated as a difference in recipe between N < 100 and N = 100.

Session 30: rerun of session 29 with clipping (second account), same conditions, labels and evaluation. Predictions
1–3 above apply unchanged.

## Outcome (session 30, N = 25, seed 0, clipped, 2026-11-30)

Ran as designed (second account, `knusaibahafiz/phase3-n25clip-s30`, code d9c15c9). Results:
[`results/action_free/label_budget/README.md`](../results/action_free/label_budget/README.md#session-30-rerun-with-the-idms-gradient-norm-clipped-to-10-seed-0).

- Raw-label IDM (25 demos, clipped): trained (x, y, z R² 0.33 / 0.79 / 0.83, gripper 85.9%). Policy: grasped 38,
  stable lift 30, **success at end 1 / 100**.
- Labeller IDM (20 demos, clipped): **diverged exactly as in session 29** (same logged loss at every step), so
  `fusion_i60` again had constant gripper labels: reached the cube 87, grasped 0, **success 0 / 100**.

Predictions: 2 (raw IDM labels below 15 at N = 25) consistent so far (1 / 100, one seed); 1 and 3 still not tested.

## Diagnosis and second fix (decided 2026-11-30, after session 30)

A step-by-step diagnostic of the labeller's case on the Mac (same 20 demos, same recipe, no clipping; loss, gradient
norm, Adam state and weight norm every 100 steps) shows the collapse is a **dying-ReLU failure**, not a gradient
spike: the loss falls to 0.012 by step 800, then between steps 800 and 900 (learning rate still warming up,
8e-4 → 9e-4) jumps to 0.69, after which the weight norm is frozen (25.78 from step 1,000 to 12,000), Adam's
second-moment estimate decays towards zero and the output is constant. Gradient norms before the collapse were
2–7, so clipping at 1.0 changes the training path but does not remove the failure mode; on Kaggle it happened not to
change the labeller's path at all.

Fix: the small IDM gets an optional LeakyReLU (slope 0.01) in place of ReLU (`--act leaky`, `LABELLER_IDM_ACT=leaky`),
so units cannot switch off for good; no clipping. Every label-budget session (N = 25 and 50) uses it for both the
raw-label IDM and the labeller's IDM; N = 100 results keep ReLU (they did not collapse) and this is stated as a
recipe difference.

Mac check (2026-11-30, seed 0, 60k steps, LeakyReLU, no clipping; labels scored on the first 100 action-free demos):

| IDM | Loss at 1k / 10k / 60k | x R² | y R² | z R² | Gripper (majority 55.0%) |
|---|---|---|---|---|---|
| Labeller's IDM, 20 demos (ReLU: collapsed at step ~850, gripper = majority) | 0.0026 / 0.0001 / 0.0000 | −4.74 | −2.41 | −0.21 | **89.7%** |
| Raw-label IDM, 25 demos | 0.0026 / 0.0001 / 0.0000 | −0.15 | 0.60 | 0.72 | **88.0%** |
| (Raw-label IDM, 25 demos, ReLU + clip 1.0, session 30) | – | 0.31 | 0.79 | 0.85 | 85.9% |

Neither run collapsed. The gripper, which is what the fusion labeller takes from the IDM, is now well above the
majority rate in both. The 20-demo IDM's motion output is worse than predicting zero (negative R²), so at this budget
fusion's motion has to come from its image anchoring (as in sessions 29–30, where fusion's motion R² stayed
0.77–0.95 with a constant IDM). With 25 demos, LeakyReLU gives worse motion labels than the clipped ReLU IDM of
session 30 (x R² −0.15 vs 0.31), with a similar gripper.

## Session 31 (plan written 2026-11-30, before the run)

Same as session 30 except that both IDMs use LeakyReLU and no clipping: GPU 0 raw labels (`n25l_idm60k_wl`,
`--act leaky`), GPU 1 fusion (`n25l_fusion_i60`, `LABELLER_IDM_ACT=leaky`). Both conditions use the same IDM
recipe, so the comparison is paired as designed. Because the leaky raw-label IDM has worse x labels than the
clipped one, fusion is also compared with session 30's clipped raw-label policy (1 / 100) on the same 100 scenes, so
that a fusion advantage cannot come only from a weaker raw-label IDM. Predictions 1–3 apply unchanged.

## Outcome (session 31, N = 25, seed 0, LeakyReLU, 2026-12-01)

Ran as designed (second account, `knusaibahafiz/phase3-n25leaky-s31`, code f813ae9). Results:
[`results/action_free/label_budget/README.md`](../results/action_free/label_budget/README.md#session-31-rerun-with-leakyrelu-in-both-idms-seed-0).

Both IDMs trained (labeller's IDM gripper 83.9%, raw-label IDM 94.0%). CPU success at end: raw IDM labels **1 / 100**,
`fusion_i60` **12 / 100** (paired 11 vs 0, p = 0.001); against session 30's clipped raw-label policy also 12 vs 1
(p = 0.001). Stable lift 26 vs 43, reached target 3 vs 16.

1. **Held at N = 25, seed 0** (12 vs 1).
2. **Consistent** (raw IDM labels 1, below 15; one seed).
3. **Not yet decided** (needs the three-seed mean); the seed-0 advantage is 11, below the 15 predicted.

The fallback clause above also applies on the three-seed mean: fusion at seed 0 is 12, below 15. If seeds 1 and 2
keep the mean below 15, the method's range is stated as N ≥ 50, as written before the runs. One seed so far.

Next (decided 2026-12-01): sessions 32 (N = 50, seed 0, main account) and 33 (N = 25, seed 1, second account) run in
parallel with the session 31 recipe (LeakyReLU in both IDMs, no clipping); no further change to the recipe for the
remaining label-budget sessions.

## Outcome (sessions 32 and 33, 2026-12-01)

Ran as designed (code 7457f4e). Results:
[`results/action_free/label_budget/README.md`](../results/action_free/label_budget/README.md#sessions-32-and-33-n--50-seed-0-and-n--25-seed-1-leakyrelu-in-both-idms).

CPU success at end: **N = 50, seed 0: raw 6, anchored 59** (paired 53 vs 0, p = 2e-16). **N = 25, seed 1: raw 2,
anchored 18** (18 vs 2, p = 4e-4). All four IDMs trained.

1. Held at every run so far (N = 50 seed 0; N = 25 seeds 0, 1).
2. Consistent: raw labels at N = 25 average 1.5 (two seeds), below 15.
3. N = 50: the seed-0 advantage is 53, far above 15 (needs seeds 1 and 2). N = 25: advantages 11 and 16, mean 13.5,
   just below 15 (needs seed 2).

Fallback clause: fusion at N = 25 averages 15 over two seeds (12, 18), at the bar of 15; seed 2 decides. Remaining:
N = 25 seed 2, N = 50 seeds 1 and 2.

## Outcome (sessions 34, 35 and 36, 2026-12-02)

Ran as designed (session 34 code fee1a22, sessions 35 and 36 code 76609b1). Results:
[`results/action_free/label_budget/README.md`](../results/action_free/label_budget/README.md#sessions-34-35-and-36-n--25-seed-2-and-n--50-seeds-1-and-2-leakyrelu-in-both-idms).

CPU success at end, raw / anchored: **N = 25 seed 2: 7 / 28** (22 vs 1, p = 6e-6); **N = 50 seed 1: 13 / 54** (41 vs
0, p = 9e-13); **N = 50 seed 2: 12 / 60** (48 vs 0, p = 7e-15). All six IDMs trained.

Three-seed means, raw / anchored: N = 100: 24.0 / 76.0; N = 50: 10.3 / 57.7; N = 25: 3.3 / 19.3.

1. **Held** in all nine runs (three seeds at each of N = 25, 50, 100).
2. **Held as stated**: both fall as N falls, and raw IDM labels average 3.3 at N = 25, below 15. Raw labels fall
   faster in relative terms (they keep 43% and 14% of their N = 100 success at N = 50 and 25, anchored labels 76% and
   25%), but anchored labels lose more episodes in absolute terms (57 vs 21 from N = 100 to N = 25).
3. **Held**: the mean advantage is 47.3 at N = 50 and 16.0 at N = 25, both at least 15. At N = 25 it is close to the
   bar (per seed 11, 16, 21).

Fallback clause: anchored labels at N = 25 average 19.3 (12, 18, 28), not below 15, so the clause is not triggered and
the method's range is not restricted to N ≥ 50. At N = 25 anchored labels are still low in absolute terms (19 of 100
against 96 for true labels).

The label-budget study is complete as planned. A policy trained on the N labelled demos alone remains an optional
later reference.

