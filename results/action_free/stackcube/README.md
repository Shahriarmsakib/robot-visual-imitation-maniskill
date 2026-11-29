# Second task: StackCube-v1 (session 26)

Plan and prediction: [`experiments/phase3_stackcube.md`](../../../experiments/phase3_stackcube.md).

Setup: ACT RGB, base camera only, `pd_ee_delta_pos`, 12k steps, N = 100 labelled demos + 890 action-free demos (990 of
1,000 official demos converted on Kaggle), 150-step episodes, seed 0. Trained on Kaggle (code 62a9600), read on the
CPU failure analysis (`physx_cpu`, 100 episodes, scene seed 10000; `failure_analysis/metrics/`). Kernel log:
`runs/session26_kernel_summary.txt`. Paired test: `../noise_sweep/paired_tests.json` (`SCU_vs_SCI`).

Stages are mapped onto the PickCube ones: object = cube A, goal = 4 cm above cube B, "reached goal" = A on B,
success = A on B, A static and released.

| Labels on the action-free demos | Step R² x / y / z | Gripper acc | Approached | Grasped | Stable lift | A on B | Success once | Success at end | GPU at end |
|---|---|---|---|---|---|---|---|---|---|
| True actions (upper bound) | 1 | 100% | 84 | 89 | 68 | 59 | 43 | **36** | 24 |
| Raw IDM labels, 60k steps (`idm60k_wl`) | 0.49 / 0.90 / 0.81 | 79.6% | 57 | 55 | 45 | 9 | 0 | **0** | 2 |

Upper bound vs raw IDM labels, success at end: 36/0, p = 3e-11.

Upper-bound failures (CPU): 28 lose the cube before reaching B, 23 get A onto B and lose it (20 of them end with A no
longer on B), 11 never approach, 2 grasp but do not deliver.

Reading: at the PickCube training budget the StackCube upper bound reaches only 36/100 (PickCube 95–97), so the task
is not yet usable to test the label findings. Training-time success was still rising at 12k steps (GPU 4, 18, 24).
The IDM is much less accurate here than on PickCube, notably on x and the gripper. One seed.
