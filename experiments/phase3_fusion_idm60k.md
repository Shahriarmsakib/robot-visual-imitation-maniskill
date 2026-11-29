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

## Outcome

Not run yet.
