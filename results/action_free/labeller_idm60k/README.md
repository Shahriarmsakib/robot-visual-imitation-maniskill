# Fusion labeller with a 60k-step IDM (Mac, labels only, no policy)

Question: the fusion labeller (Kalman/RTS smoother of image-CNN gripper positions and IDM motion,
`scripts/labeller_smoke.py`) anchors the labels to positions, so IDM errors cannot add up to drift. In sessions 5–6
it used a 3k-step IDM. Does a 60k-step IDM give it better labels?

Setup: seed 0, Mac, same protocol as before (IDM and CNNs trained on labelled demos 0–79, noise levels calibrated on
80–99, the 900 action-free demos' true actions used only for scoring). Only the IDM changes:
- `idm3k`: default settings (3k steps, frames t and t+1, constant rate), as in sessions 5–6.
- `idm60k`: `--idm-steps 60000 --idm-schedule warmup_linear --idm-offsets 0 1 2` (the `idm60k_wl` recipe).
Both CNNs keep 3k steps. Structure: `scripts/label_error_structure.py` (`label_error_structure.json`).

| Labels (900 action-free demos) | Step R² x / y / z | Slope x / y / z | Error lag-1 autocorr x / y / z | 30-step displacement R² x / y / z | Gripper acc |
|---|---|---|---|---|---|
| IDM alone, 3k | 0.17 / 0.23 / 0.73 | 0.35 / 0.32 / 0.70 | 0.88 / 0.90 / 0.84 | 0.30 / 0.29 / 0.82 | 92.8% |
| IDM alone, 60k | 0.73 / 0.93 / 0.95 | 0.66 / 0.89 / 0.95 | 0.92 / 0.85 / 0.88 | 0.81 / 0.96 / 0.97 | 98.0% |
| CNN positions alone (`pos_cnn`) | 0.42 / 0.66 / 0.79 | 0.97 / 0.98 / 0.98 | −0.07 / −0.33 / −0.14 | 0.98 / 0.99 / 0.99 | (IDM's) |
| Fusion, 3k IDM | 0.90 / 0.95 / 0.96 | 0.92 / 0.96 / 0.96 | 0.64 / 0.57 / 0.71 | 0.99 / 0.995 / 0.995 | 92.8% (IDM) / 95.2% (finger opening) |
| Fusion, 60k IDM | **0.94 / 0.98 / 0.98** | 0.92 / 0.96 / 0.97 | 0.85 / 0.82 / 0.85 | 0.99 / 0.995 / 0.996 | **98.0%** (IDM) / 95.2% (finger opening) |

IDM motion error on held-out demos 80–99 (sd per step): 2.6 / 2.3 / 2.7 mm with the 3k IDM, 1.5 / 0.7 / 1.2 mm
with the 60k IDM; CNN position error 6.0 / 3.5 / 5.4 mm in both.

Reading:
- **The 60k IDM improves the fused labels moderately.** x error variance falls from 10% to 6% of the action variance
  (y 5% → 2%, z 4% → 2%). Shrinkage and drift over 30 steps are already removed by the position anchor with either IDM
  (slope 0.92–0.97, displacement R² ≥ 0.99), so they do not change.
- **The remaining errors are smaller but more persistent** (lag-1 autocorrelation 0.57–0.71 → 0.82–0.85): with more
  accurate motion the smoother leans on it more, so the residual error follows the IDM's slowly varying error.
  The noise sweep found persistence harmful at much larger error sizes (R² 0.25); whether it matters at R² 0.94
  is open.
- **The IDM's own gripper channel is now the best practical gripper label** (98.0%, against 95.2% from the finger
  opening CNN and 92.8% from the 3k IDM), so plain `fusion` (IDM gripper) is the practical labeller to test with
  the 60k IDM.
- Side note on the hold-out calibration: here the same IDM measured on held-out demos 80–99 has x slope 0.59 and on
  the 900 action-free demos 0.66, so part of the hold-out bias in `../idm_calibration_mac/` comes from the
  held-out demos themselves, not only from training on fewer demos.

Policy results with the 3k-IDM fusion labels for reference (CPU, success at end): `fusion` 57 (seed 0),
`fusion_gripw` 53 (seed 0), `fusion_truegrip` 60 / 95 / 85 (seeds 0–2; diagnostic). One seed of labels here.
