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

## Session 28: 30k training steps (seed 0)

Same as session 26 except 30,000 training steps (learning-rate drop at 20k) and evaluation every 5k (main account,
`shahriarmsakib/phase3-stack30k-s28`, code 8ebdfaf, 2026-11-30). Kernel log: `runs/session28_kernel_summary.txt`;
training-time evaluations: `runs/session28_evals.csv`. Raw IDM labels (60k IDM, retrained in this session): step R²
x 0.45, y 0.89, z 0.79, gripper 79.9%.

Final checkpoints, CPU failure analysis, test scenes (scene seed 10000):

| Labels on the action-free demos | Approached | Grasped | Stable lift | A on B | Success once | Success at end | GPU at end |
|---|---|---|---|---|---|---|---|
| True actions (upper bound), 30k | 77 | 79 | 49 | 32 | 17 | **15** | 12 |
| Raw IDM labels, 30k | 49 | 51 | 33 | 12 | 7 | **3** | 0 |
| (session 26) True actions, 12k | 84 | 89 | 68 | 59 | 43 | 36 | 24 |
| (session 26) Raw IDM labels, 12k | 57 | 55 | 45 | 9 | 0 | 0 | 2 |

Paired tests (`../noise_sweep/paired_tests.json`): upper bound 30k vs raw IDM labels 30k, success at end 15/3,
p = 0.008. Upper bound 12k vs 30k: 25/4, p = 1e-4 (training longer made it worse).

Upper-bound learning curve on separate validation scenes (scene seed 20000, CPU; `validation_s28/metrics/`):

| Step | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|
| Success at end | 14 | 25 | **27** | 19 | 17 | 18 |
| A on B | 37 | 48 | 55 | 49 | 50 | 46 |

Training-time GPU success at end: 14, 19, 16, 12, 10, 12 at the same steps.

Reading: with 30k steps the upper bound falls to 15/100 on the test scenes (decision rule: < 50 → limitation), and
no checkpoint on the validation scenes comes close to 50 (best 27 at 15k). The longer budget does not make StackCube
usable with this policy recipe; most episodes still fail between lifting cube A and leaving it on cube B. One seed.
