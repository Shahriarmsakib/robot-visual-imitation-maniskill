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
| next | – | 50 | 0 | `idm60k_wl` | `fusion_i60` | clipped |
| then | – | 25, 50 | 1, 2 | same | same | clipped |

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
