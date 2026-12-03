# Second task, third try: PullCube-v1 (session 37)

Plan and prediction: [`experiments/phase3_pullcube.md`](../../../experiments/phase3_pullcube.md).

Setup: ACT RGB, base camera, `pd_ee_delta_pos`, 12k steps, N = 100 labelled demos + 696 action-free demos, 50-step
episodes, seed 0. Demos: ManiSkill's RL demos (no motion-planning demos exist for this task), replayed on
`physx_cpu` on Kaggle: 796 of the first 1,000 succeeded (79.6%); actions clipped to [−1, 1] (39.7% of all values,
mostly the gripper). Trained on Kaggle (third account, `snigdhashahriar/phase3-pull-s37`, code 130fa92 (runner
unchanged since a421c44), version 2 after the first push stayed queued and was cancelled; about 4.2 h). Read on the CPU failure analysis (`physx_cpu`,
100 episodes, scene seed 10000; `failure_analysis/metrics/`). Kernel log: `runs/session37_kernel_summary.txt`;
training-time evaluations: `runs/session37_evals.csv`. Paired test: `../noise_sweep/paired_tests.json` (`PLU_vs_PLI`).

Raw 60k-IDM labels on the 696 action-free demos (Kaggle, `labels/noise_pl_idm60k_wl_idm_metrics.csv`): step R² x 0.94,
y 0.94, z 0.97; gripper 97.5% (majority 66.7%). PickCube seed 0 for comparison: 0.75 / 0.93 / 0.96, 98.2%.

| Labels on the action-free demos | Cube moved ≥ 2 cm | Reached target = success once | **Success at end** | GPU at end (4k / 8k / 12k) |
|---|---|---|---|---|
| True actions (upper bound) | 92 | 90 | **83** | 42 / 43 / 33 |
| Raw IDM labels, 60k steps (`idm60k_wl`) | 93 | 89 | **79** | 52 / 36 / 36 |

Paired, success at end: only the upper bound succeeds in 14 episodes, only the IDM-label policy in 10 (p = 0.54).

Failures (CPU): both policies leave the cube untouched in about 10 episodes (10 and 11, "never reached the cube").
The rest of the failures reach the target and then lose it (7 and 10 episodes): the cube enters the target circle
(first success at step 6, median), stays about 6 steps, and the policy keeps pulling it past the target centre (all
17 such episodes); it ends a median 11.0 / 11.7 cm from the centre, just outside the 10 cm radius, and has stopped
moving by the end. The demos end when the cube first enters the target (median 12.5 steps), so the policy has seen
almost nothing of what to do after success.

GPU vs CPU: training-time evaluation on the GPU simulator gives much lower success at end (33 and 36) than the CPU
analysis (83 and 79), with success once at 96 and 93. The CPU analysis stays the measure, as for every task here;
the gap is not investigated further.

Reading:
- **The upper bound (83) passes the bar of 70 set beforehand**: PullCube is the first second task that is usable with
  the PickCube policy recipe.
- **Raw IDM labels come within 10 episodes of it (79 vs 83, p = 0.54)**. By the rule fixed beforehand, this task
  tolerates the IDM's errors, and that is the result. Two differences from PickCube fit the account of the paper
  (an interpretation, not tested here): the IDM labels are more accurate on x (R² 0.94 vs 0.75), and episodes are
  very short (success at step 6), so label errors have few steps to accumulate. One seed.
