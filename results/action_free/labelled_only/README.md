# Labelled demos only at N = 25 and 50 (sessions 42–45)

Plan and prediction: [`experiments/phase3_labelled_only.md`](../../../experiments/phase3_labelled_only.md) (written
before the runs).

Setup: PickCube-v1, ACT RGB, `pd_ee_delta_pos`, 12k steps, trained on the N labelled demos of the split alone (true
actions, no action-free demos; runner option `ARGS="labelled"`). Same split per N and seed as the label-budget runs, so
each run pairs with the raw-IDM and anchored runs at that N and seed. Kaggle, code 324c167: sessions 42 (main, N = 25,
seeds 0 and 1) and 43 (main, N = 50, seeds 0 and 1), 44 (second, N = 25, seed 2) and 45 (second, N = 50, seed 2);
3.7–3.9 h each, all 12,000 steps (exit 0); earlier pushes stayed queued and were cancelled (versions 3, 3, 2, 3 ran).
Read on the CPU failure analysis (`physx_cpu`, 100 episodes, scene seed 10000; `failure_analysis/metrics/`). Kernel
logs: `runs/session4{2..5}_kernel_summary.txt`; training-time evaluations: `runs/session4{2..5}_evals.csv`. Paired
tests: `../noise_sweep/paired_tests.json` (keys `N25L`, `N50L`, with `s1`, `s2`).

## Success at end (CPU, out of 100)

| N | Labelled demos only, seeds 0 / 1 / 2 | Mean | Raw IDM labels (mean) | Anchored labels (mean) |
|---|---|---|---|---|
| 100 | 3 / 13 / 3 (arm A, sessions 13, 18) | 6.3 | 24.0 | 76.0 |
| 50 | 0 / 0 / 0 | 0.0 | 10.3 | 57.7 |
| 25 | 0 / 0 / 1 | 0.3 | 3.3 | 19.3 |

Paired (only the first succeeds / only labelled-only succeeds):
- Anchored vs labelled only: N = 25: 12 / 0, 18 / 0, 27 / 0 (p ≤ 0.0005); N = 50: 59 / 0, 54 / 0, 60 / 0
  (p < 1e-15).
- Raw IDM vs labelled only: N = 25: 1 / 0, 2 / 0, 7 / 1 (p = 1, 0.5, 0.07); N = 50: 6 / 0, 13 / 0, 12 / 0
  (p = 0.03, 0.0002, 0.0005).

## Where the labelled-only policies fail (CPU, out of 100)

| N, seed | Approached | Grasped | Lifted | Reached target | Success at end |
|---|---|---|---|---|---|
| 25, 0 | 76 | 74 | 62 | 1 | 0 |
| 25, 1 | 72 | 68 | 56 | 0 | 0 |
| 25, 2 | 83 | 82 | 72 | 4 | 1 |
| 50, 0 | 93 | 93 | 85 | 6 | 0 |
| 50, 1 | 91 | 91 | 81 | 2 | 0 |
| 50, 2 | 86 | 87 | 79 | 3 | 0 |

The policies grasp and lift the cube in most episodes (56–85) but almost never carry it to the target (0–6): the
largest category is "grasped, not delivered" (54–78 episodes). More labelled demos help the first stages (lift 56–72
at N = 25, 79–85 at N = 50) but not delivery.

Cross-check: the older N = 25 labelled-only run (`../policy_N25/`, arm A, seed 0, code 2599a97) gives the same CPU
stage counts as session 42's seed 0 (grasped 74, lifted 62, reached 1, success 0).

GPU at the end of training: 0–2 for all six runs, as low as the CPU analysis.

## Reading

- **Prediction 1 held**: labelled demos alone stay at or below 10 (means 0.3 at N = 25, 0.0 at N = 50).
- **Prediction 2 held**: anchored labels beat labelled demos alone at every N and seed (6 of 6), by 19.0 on the mean
  at N = 25 (bar 10) and 57.7 at N = 50 (bar 30). The anchored policy's success comes from the action-free demos.
- **Prediction 3**: at N = 50, held (raw IDM 10.3 vs 0.0, significant at every seed). At N = 25 both means are below
  10 (3.3 vs 0.3): inconclusive by the rule fixed beforehand.
- The 900 action-free demos help with both labellers; with raw IDM labels the help is small (≤ 13 successes), with
  anchored labels it is most of the policy's success.
