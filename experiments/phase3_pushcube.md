# Phase 3, second task: PushCube-v1 (plan, written before any PushCube policy run)

## Why PushCube

StackCube-v1 was the first choice for a second task, but at the PickCube training budget its true-label upper bound
reached only 36 / 100 (session 26, [`phase3_stackcube.md`](phase3_stackcube.md)), below the bar set beforehand, so it
cannot test the label findings. Candidates were checked against the official demo set
(`haosulab/ManiSkill_Demonstrations`, 2026-11-29):

- Same kind of demos as PickCube (1,000 motion-planning demos, all successful): PushCube (median 69 steps, max 81),
  StackCube (106 / 412), PegInsertionSide (142 / 423, wrist camera, precise insertion), PlugCharger (181 / 260),
  StackPyramid (190 / 239), PullCubeTool (247 / 1020).
- RL-policy demos only (PullCube, PokeCube, RollBall, LiftPegUpright): a different kind of expert, so a change in
  results could come from the expert rather than the task. Not used.

PushCube is the only candidate with the same robot (`panda`), the same single base camera, the same action conversion
and episodes no longer than PickCube's, so a session costs about the same. The goal (a red-and-white target on the
table) is visible in the image. Limitation: there is no grasp, so the gripper-label part of the PickCube results does
not carry over; the test is about the x, y, z motion labels.

## Data (prepared on the Mac, 2026-11-29)

- `PushCube-v1.zip` (25 MB), motion-planning demos converted to RGB + `pd_ee_delta_pos` on `physx_cpu` as for
  PickCube: **997 of 1,000 converted**, renumbered 0–996. Labelled demos 0–99; action-free pool 100–996 (897 demos).
- Converted length 61–135 steps (median 69); 994 of 997 fit in **100-step evaluation episodes** (as PickCube).
- Base camera only (128 × 128, the task's default robot has no wrist camera). Gripper action closed (−1) in nearly
  all steps.
- Failure analysis (`src/evaluation/diagnostics.py`): object = the cube, goal = target centre at the cube's resting
  height; success = cube centre within 10 cm of the target centre in xy and still on the table. The approach, grasp
  and lift stages do not apply (the closed fingers push the cube from behind, so the TCP stays more than 3 cm from
  its centre); a new stage "cube moved" (shifted at least 2 cm on the table, fixed before any PushCube result) is
  used instead, with "reached target" and success. PickCube failure analysis unchanged (10 episodes, 0 differences
  in the existing columns).
- Pushing makes labels rebuilt from positions less exact: on the labelled demos, mapping the recorded gripper
  positions back to actions gives step R² 0.94 / 0.86 / 0.83 (x / y / z; PickCube 0.998 / 1.0 / 1.0), because the
  cube resists the commanded motion while in contact. This caps what the position-anchored labeller (`fusion`) can
  reach on PushCube (Mac smoke test; to be confirmed with full training).

## Design

Same settings as PickCube: ACT RGB, 12k steps, N = 100 labelled demos, CPU failure analysis on 100 scenes (scene seed
10000), paired exact McNemar tests. Runner: `TASK=PushCube-v1 MAX_STEPS=100 bash scripts/run_phase3_noise.sh`.

1. **Session 27 (seed 0, second account): upper bound (`pc_upper`) and raw IDM labels (`pc_idm60k_wl`).**
   Estimated ~5 GPU-hours.
2. If the upper bound is usable: at three seeds, upper bound, `idm60k_wl`, `fusion_i60` and `xy_shrink07`, as on
   PickCube.

## Prediction (written 2026-11-29, before any PushCube policy was trained)

1. The upper bound is **usable** if CPU success at end is at least 70 / 100 (same bar as StackCube). We expect it to
   pass (no grasp; 10 cm success radius).
2. Raw 60k-IDM labels fall below the upper bound by at least 20 episodes. Pushing may tolerate imprecise labels more
   than placing at a 2.5 cm goal; if raw IDM labels come within 10 episodes of the upper bound, the label-error effect
   found on PickCube depends on how much precision the task needs, and that is reported as the result.
3. (Later sessions) anchored labels (`fusion_i60`) recover part of any gap.

## Outcome (session 27, 2026-11-30)

Ran as designed (second account, `knusaibahafiz/phase3-push-s27`, code d4bd0ef, about 4 h; 997 of 1,000 demos
converted on Kaggle). Results: [`results/action_free/pushcube/README.md`](../results/action_free/pushcube/README.md).

CPU success at end: upper bound **24 / 100**, raw `idm60k_wl` labels **49 / 100** (paired 11/36, p = 0.0003).
GPU at the end of training: 31 and 44 (both 50 at 8k steps).

1. **Did not hold.** The upper bound (24) is far below 70; we expected it to pass.
2. **Did not hold, in the opposite direction:** raw IDM labels are above the upper bound, not 20 below it. The IDM is
   much more accurate on PushCube (step R² 0.92 / 0.90 / 0.93) than on PickCube.
3. Not tested.

Both policies push the cube in almost every episode but stop short of the 10 cm target radius (closest approach in
failed episodes: median 12.9 and 13.5 cm). With the upper bound this low, the comparison does not test the PickCube
label findings. Like StackCube, PushCube is not usable at the PickCube training recipe; no more PushCube sessions
are spent before the design is revisited.
