# Phase 3: position-anchored labels with a well-trained IDM (plan and prediction, written before the policy runs)

## Why

Raw IDM labels from a 60k-step IDM give 24–39 / 100 (true labels 95–97). Dividing out their shrinkage made it worse
(10 vs 24, session 22): the IDM's errors persist over time, and scaling the labels up scales those errors up too.
The fusion labeller (`scripts/labeller_smoke.py`) instead anchors the labels to gripper positions that a CNN reads
from each image (Kalman/RTS smoother), so errors cannot add up to drift. It was only run with the 3k-step IDM:
`fusion` 57 and `fusion_gripw` (gripper from the finger opening) 53 at seed 0; `fusion_truegrip` (diagnostic, true
gripper) 60 / 95 / 85 at seeds 0–2.

Mac label check, seed 0 ([`results/action_free/labeller_idm60k/README.md`](../results/action_free/labeller_idm60k/README.md)):
with the 60k IDM the fused labels improve from step R² x 0.90 to 0.94 (y 0.95 → 0.98, z 0.96 → 0.98) and the IDM's
gripper label from 92.8% to 98.0% (finger opening: 95.2%). Shrinkage and 30-step drift are removed with either IDM
(slope 0.92–0.97, displacement R² ≥ 0.99), but the remaining error persists longer (lag-1 autocorrelation
0.57–0.71 → 0.82–0.85).

## Design: sessions 23–25

Runner `scripts/run_phase3_noise.sh`, ACT RGB, 12k steps, same settings and scenes as every other run.

- `fusion_i60` (`labeller:fusion@idm60k`): fusion with the 60k IDM inside the labeller (`idm60k_wl` recipe: warm-up and
  linear decay, frames t, t+1, t+2; trained on labelled demos 0–79 as in the labeller protocol), gripper from that IDM.
  The practical labeller: no true action or position of an action-free demo is read.
- `fusion_gripw` (`labeller:fusion_gripw`, 3k IDM): the practical labeller of session 6, now at seeds 1 and 2.
- `idm60k_wl`: raw IDM labels, so our small IDM uses the same recipe at all three seeds (seed 0 so far used a
  constant rate).

| Session | Account | Seed | GPU 0 | GPU 1 |
|---|---|---|---|---|
| 23 | second | 1 | `fusion_i60` | `fusion_gripw` |
| 24 | main | 2 | `fusion_i60` | `fusion_gripw` |
| 25 | second | 0 | `fusion_i60` | `idm60k_wl` |

Read on the CPU failure analysis (100 episodes, scene seed 10000), paired exact McNemar tests against the same seed's
upper bound, raw IDM labels (`idm60k_wl`), `fusion_gripw` and `fusion_truegrip`. Estimated ~5 GPU-hours per session.

## Prediction (written 2026-11-29, before any policy was trained on these labels)

1. **Anchoring beats raw IDM labels:** `fusion_i60` above `idm60k_wl` of the same seed at every seed, by at least 15
   episodes (raw: 24–31 at seeds 1–2).
2. **The better IDM helps the practical labeller:** `fusion_i60` at least as good as `fusion_gripw` at every seed, and
   higher on average over seeds 0–2 (seed 0 `fusion_gripw`: 53). If the more persistent residual error matters, the
   gain is small or absent.
3. **Still below true labels at most seeds** (under 90), as `fusion_truegrip` was at seeds 0 and 2.

If `fusion_i60` is no better than raw IDM labels, anchoring to image positions does not remove what limits the policy,
and the account in which persistent errors are the main cost is in doubt. Seed spread with mildly noisy labels has been
up to ~22 episodes (e.g. `fusion_truegrip` 60 / 95 / 85), so prediction 2 is read on the three-seed mean and paired
tests, not on single seeds.

## Outcome (2026-11-29)

Sessions 23–25 ran as designed (code a2ee09e; second account s23, s25; main account s24; each about 4.5 h). Results:
[`results/action_free/labeller_idm60k/README.md`](../results/action_free/labeller_idm60k/README.md#policies-sessions-2325).

CPU success at end (100 episodes, scene seed 10000):

| Seed | Upper bound | `fusion_i60` | `fusion_gripw` (3k IDM) | `fusion_truegrip` (diagnostic) | raw `idm60k_wl` |
|---|---|---|---|---|---|
| 0 | 95 | **64** | 53 | 60 | 17 |
| 1 | 97 | **86** | 87 | 95 | 24 |
| 2 | 96 | **78** | 72 | 85 | 31 |
| mean | 96.0 | **76.0** | 70.7 | 80.0 | 24.0 |

1. **Held.** `fusion_i60` is above raw IDM labels at every seed by 47–62 episodes (paired 49/2, 62/0, 51/4;
   p ≤ 2e-11).
2. **Partly held.** Higher on average (76.0 vs 70.7) and higher at seeds 0 and 2 (64 vs 53, 78 vs 72), but not at
   seed 1 (86 vs 87). No single-seed difference at the end is significant (p = 0.052, 1.0, 0.26). Earlier stages
   favour `fusion_i60` more clearly: it reaches the goal more often at seeds 0 and 2 (20/3, p = 0.0005; 12/3,
   p = 0.035).
3. **Held.** Below 90 at all three seeds and below the same seed's upper bound at all three (p ≤ 0.004).

Side results. `fusion_i60` is level with the true-gripper diagnostic at seed 0 (64 vs 60) and below it at seeds 1
and 2 (86 vs 95, p = 0.022; 78 vs 85, p = 0.065), although its gripper labels are 97.6–97.7% correct. The seed-0
`idm60k_wl` (17) is lower than the seed-0 constant-rate `idm60k` (30; paired 4/17, p = 0.007), so raw IDM labels give
17–31 at seeds 0–2 with this recipe. GPU evaluation at training time is lower for every policy (fusion_i60 32 / 47 /
34), as in all earlier sessions; the CPU analysis stays the main measure.

Reading: anchoring the labels to image positions removes most of the gap left by raw IDM labels (24 → 76 on
average, true labels 96). The more accurate IDM adds a modest, not yet significant gain inside the fusion labeller,
in line with the smaller but more persistent residual error measured on the Mac. A gap of about 20 episodes to the
upper bound remains at every seed.
