# Phase 3, second task: StackCube-v1 (plan, written before any StackCube policy run)

## Why

Every Phase 3 result so far is on PickCube-v1. To show that the findings are not specific to one task, the core
conditions are repeated on a second ManiSkill task with the same robot, action space and pipeline.

StackCube-v1 (pick cube A and place it on cube B, then release) was chosen because:
- same Panda arm, `pd_ee_delta_pos` actions and gripper, so the IDM, the CNN position labeller, the fusion smoother
  and the finger-opening gripper carry over unchanged;
- unlike PickCube, the goal (cube B) is visible in the image, and success needs a release, so it is a different
  test of the same question;
- official motion-planning demos (1,000) are available.
Fallback if its upper bound is too low to study: PushCube-v1 (no grasp).

## Data (prepared on the Mac, 2026-11-29)

- Official demos (`haosulab/ManiSkill_Demonstrations`, `StackCube-v1.zip`, 43 MB), converted to RGB + `pd_ee_delta_pos`
  on `physx_cpu`, as for PickCube: **988 of 1,000 converted** (98.8%), renumbered 0–987. Labelled demos stay 0–99;
  the action-free pool is 100–987 (**888 demos**, against 900 for PickCube).
- Demo length 80–534 steps (median 106, 95th percentile 128); PickCube 49–103. Evaluation episodes are **150 steps**
  (covers 98.5% of demos; PickCube uses 100).
- StackCube's default robot (`panda_wristcam`) also has a wrist camera. **The policy is given the base camera only**,
  as for PickCube and as the IDM and labellers see it: the converted file keeps only `base_camera`
  (`scripts/keep_cameras.py`, 3.4 → 0.54 GB) and evaluation passes only that camera
  (`POLICY_CAMERAS` in `src/evaluation/envs.py`). The robot is not swapped for the plain `panda`, because its wrist
  mount is visible in the base camera (801 of 16,384 pixels differ) and the arm then moves slightly differently.
- Policy state: 25 numbers (PickCube: 29, which include the goal position).
- Failure analysis maps StackCube onto the PickCube stages: object = cube A, goal = cube B + 4 cm; "reached target" =
  A on B; success = A on B, A static and released (`src/evaluation/diagnostics.py`).

## Design

Same settings as PickCube: ACT RGB, 12k steps, N = 100 labelled demos, CPU failure analysis on 100 scenes (scene seed
10000), paired exact McNemar tests. Runner: `TASK=StackCube-v1 MAX_STEPS=150 bash scripts/run_phase3_noise.sh`.

1. **Session 26 (seed 0): upper bound (`true`) and raw IDM labels (`idm60k_wl`).** The upper bound decides whether the
   task is usable at this training budget.
2. If the upper bound is usable: at three seeds, upper bound, `idm60k_wl`, `fusion_i60` (fusion with the 60k IDM) and
   `xy_shrink07` (pure shrinkage control), so the PickCube chain (structure of label errors → raw IDM labels → anchored
   labels) can be checked on a second task.

## Prediction (written 2026-11-29, before any StackCube policy was trained)

1. The upper bound is **usable** if CPU success at end is at least 70 / 100. Below that, the training budget or the
   task is the limit and the design is revised before spending more sessions (more steps, or PushCube).
2. As on PickCube, raw 60k-IDM labels fall well below the upper bound (by at least 30 episodes).
3. (For the later sessions) anchored labels (`fusion_i60`) recover part of that gap.

## Outcome (session 26, 2026-11-29)

Ran as designed (main account, `shahriarmsakib/phase3-stack-s26`, code 62a9600, about 4.5 h). On Kaggle 990 of
1,000 demos converted (988 on the Mac). Results:
[`results/action_free/stackcube/README.md`](../results/action_free/stackcube/README.md).

CPU success at end: upper bound **36 / 100**, raw `idm60k_wl` labels **0 / 100** (paired 36/0, p = 3e-11).
GPU (training-time): 24 and 2.

1. **Did not hold.** The upper bound (36) is far below the 70 set as the bar for a usable task. As decided
   beforehand, the design is revised before more StackCube sessions are spent.
2. Held formally (36 below the upper bound), but with the upper bound this low it is not a test of the PickCube
   finding.
3. Not tested.

The upper bound fails at every stage, not only at the release: it approaches the cube in 84 episodes, holds a stable
lift in 68, gets cube A onto cube B in 59 and succeeds in 36; 23 episodes reach A-on-B and lose it, mostly by knocking
A off again (only 3 of them end with A on B). Its training-time success was still rising at the last evaluation
(GPU 4 → 18 → 24 at steps 4k, 8k, 12k), so the 12k-step budget tuned for PickCube looks too short for this task.
The IDM's labels are also much worse than on PickCube (step R² x 0.49, y 0.90, z 0.81, gripper 79.6%; PickCube
seed 0: 0.75 / 0.93 / 0.96, 98.2%).
