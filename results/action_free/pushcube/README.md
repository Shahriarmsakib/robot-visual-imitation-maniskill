# Second task, second try: PushCube-v1 (session 27)

Plan and prediction: [`experiments/phase3_pushcube.md`](../../../experiments/phase3_pushcube.md).

Setup: ACT RGB, base camera, `pd_ee_delta_pos`, 12k steps, N = 100 labelled demos + 897 action-free demos (997 of
1,000 official motion-planning demos converted on Kaggle), 100-step episodes, seed 0. Trained on Kaggle (second
account, code d4bd0ef, about 4 h), read on the CPU failure analysis (`physx_cpu`, 100 episodes, scene seed 10000;
`failure_analysis/metrics/`). Kernel log: `runs/session27_kernel_summary.txt`. Paired test:
`../noise_sweep/paired_tests.json` (`PCU_vs_PCI`).

| Labels on the action-free demos | Step R² x / y / z (Kaggle) | Cube moved ≥ 2 cm | Reached target = success at end | GPU at end (best) |
|---|---|---|---|---|
| True actions (upper bound) | 1 | 99 | **24** | 31 (50 at 8k) |
| Raw IDM labels, 60k steps (`idm60k_wl`) | 0.92 / 0.90 / 0.93 | 95 | **49** | 44 (50 at 8k) |

Paired, success at end: only the upper bound succeeds in 11 episodes, only the IDM-label policy in 36 (p = 0.0003).
No episode reaches the target and then loses it.

Failures: both policies push the cube in nearly every episode but stop short. In failed episodes the cube moves a
median 7.3 cm (upper bound) / 6.6 cm (IDM labels) and its closest approach to the target centre is 12.9 / 13.5 cm;
success needs 10 cm, from a start 20 cm away.

IDM labels, Mac check on the 63 action-free demos whose numbering matches the Kaggle conversion (100–162): slope
0.93 / 0.94 / 0.92, step R² 0.92 / 0.89 / 0.93, error lag-1 autocorrelation 0.89–0.90; summed x-y command per
episode 1.15 × the true one (median). The Mac and Kaggle replays dropped different failed demos, so demo numbers
differ from 163 on; this affects only Mac-side label checks, not training. The PickCube conversions match exactly
(0 length differences on 900 episodes).

Reading:
- **The upper bound (24) is far below the bar of 70 set beforehand**, so PushCube is not usable at the PickCube
  training budget either. Its training-time success peaked at 8k steps (GPU 50) and fell by 12k (31).
- **Raw IDM labels beat true labels here** (49 vs 24). They are much more accurate than on PickCube (x R² 0.92 vs
  0.68–0.75) and command slightly more motion per episode than the true actions, while both policies' failures are
  pushes that stop short. One seed; the cause is not tested.
