# Labelled demos only at N = 25 and 50 (plan and prediction, written before the runs)

## Why

The label-budget study (`experiments/phase3_label_budget.md`) compared raw IDM labels with anchored labels at N = 25
and 50 labelled demos, each time with the 900 action-free demos added. It did not train a policy on the N labelled
demos alone, so it cannot say how much of the anchored policy's success comes from the action-free demos rather than
from the labelled ones. At N = 100 that reference exists (labelled demos alone: 3, 13, 3); at N = 25 and 50 it does
not. This study adds it, so that every N has the same three conditions.

## Design

PickCube-v1, the label-budget recipe: ACT RGB, `pd_ee_delta_pos`, 12k steps, evaluations every 4k, CPU failure
analysis on 100 scenes (scene seed 10000), paired exact McNemar tests. New runner option `ARGS="labelled"`
(`scripts/run_phase3_noise.sh`): the N labelled demos of the split with their true actions, no action-free demos, as
arm A of `scripts/run_phase3_pair.sh`. The split for each N and seed is the one the label-budget runs used (same
`save_split(N, seed)`; checked on the Mac for N = 25, seeds 0 and 1: identical labelled ids), so each run pairs with
the raw-IDM and anchored runs at the same N and seed on the same scenes.

An older N = 25 labelled-only run exists (`results/action_free/policy_N25/`, arm A, seed 0, code 2599a97,
2026-11-08: the same 25 demos and 12k steps, 0/100 on the GPU evaluation). It ran on older code (loader, evaluation
settings), so seed 0 is rerun with the current runner; it shares a kernel with seed 1 and costs no extra time. The old
run is kept as a cross-check.

| Session | Account | N | GPU 0 | GPU 1 |
|---|---|---|---|---|
| 42 | main | 25 | `n25_lab_s0` (seed 0) | `n25_lab_s1` (seed 1) |
| 43 | main | 50 | `n50_lab_s0` (seed 0) | `n50_lab_s1` (seed 1) |
| 44 | second | 25 | `n25_lab_s2` (seed 2) | – |
| 45 | second | 50 | `n50_lab_s2` (seed 2) | – |

Two seeds share a kernel through `SEED2`, as in PullCube session 40. Estimated about 3.7 h per session (no labeller to
train), about 15 GPU-hours in all, after the weekly quota reset on 2026-12-05.

Mac smoke test (2026-12-05, `N=25 SEED=0 SEED2=1`, 100 steps): 25-episode datasets for both seeds, separate splits,
both runs trained and evaluated, exit 0. The runner's resize check now uses at most the set's size (it asked for 50
episodes; a labelled-only set at N = 25 has 25); for every earlier condition the sets have more than 50, so nothing
else changes.

## Reference numbers (CPU success at end, seeds 0 / 1 / 2)

| N | Raw IDM labels | Anchored labels | Labelled demos only |
|---|---|---|---|
| 100 | 17 / 24 / 31 (mean 24.0) | 64 / 86 / 78 (76.0) | 3 / 13 / 3 (6.3) |
| 50 | 6 / 13 / 12 (10.3) | 59 / 54 / 60 (57.7) | this study |
| 25 | 1 / 2 / 7 (3.3) | 12 / 18 / 28 (19.3) | this study |

## Prediction (written 2026-12-05, before any of these runs)

1. **Labelled demos alone stay low**: mean success at end at most 10 at N = 25 and at N = 50 (at N = 100 it is 6.3;
   fewer labelled demos should not do better).
2. **Anchored labels beat labelled demos alone at every N and seed** (6 of 6 per-seed comparisons), by at least 30 on
   the mean at N = 50 and at least 10 at N = 25. Then the anchored policy's success comes from the action-free demos,
   not from the labelled demos alone.
3. **Raw IDM labels against labelled demos alone**: at N = 50, raw IDM labels at least as high on the mean (as at
   N = 100: 24.0 vs 6.3). At N = 25, if both means are below 10 the comparison is read as inconclusive (floor).

If labelled demos alone come within 15 of anchored labels on the mean at N = 50, the action-free demos add little at
that N, and the paper says so.

## Outcome (sessions 42–45, 2026-12-05)

Ran as designed (code 324c167; versions 3, 3, 2, 3 after earlier pushes stayed queued and were cancelled; all 12,000
steps, exit 0). CPU success at end, labelled demos only: N = 25 **0 / 0 / 1** (mean 0.3), N = 50 **0 / 0 / 0** (0.0).
Results: [`results/action_free/labelled_only/README.md`](../results/action_free/labelled_only/README.md).

1. **Held.** Both means are at most 10.
2. **Held.** Anchored labels are ahead at all 6 N and seed pairs (p ≤ 0.0005 each), by 19.0 (N = 25) and 57.7
   (N = 50) on the mean.
3. N = 50: **held** (raw IDM labels 10.3 vs 0.0; p ≤ 0.03 at each seed). N = 25: **inconclusive** (both below 10:
   3.3 vs 0.3), as the rule fixed beforehand says.

The labelled-only policies grasp and lift (56–85 of 100) but rarely reach the target (0–6).
