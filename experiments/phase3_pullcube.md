# Second task, third try: PullCube-v1 (plan and prediction, written before the runs)

## Why

StackCube-v1 (sessions 26, 28) and PushCube-v1 (session 27) were not usable: their true-label upper bounds (36 and 15;
24) stayed far below the bar of 70 at the PickCube training recipe, so neither tested the label findings. On PushCube
the failed episodes do not run out of time: in the upper-bound policy's 76 failures the cube stops moving at a median
12.9 cm from the target, and it moves more than 1 cm in the last 20 steps in only 1 of them (Mac check on the session 27
time series, 2026-12-02). The policy stops pushing early.

## Candidates checked on the Mac (2026-12-02)

Of the ManiSkill tasks with downloadable demos, only PickCube, StackCube and PushCube have motion-planning demos;
PullCube-v1 and LiftPegUpright-v1 have RL demos only (recorded on the GPU simulator by a PPO policy).

- **LiftPegUpright-v1: not usable with this pipeline.** Its demos exist only with `pd_ee_delta_pose` and
  `pd_joint_delta_pos`, and ManiSkill's replay tool cannot convert either to `pd_ee_delta_pos` (it raises
  `NotImplementedError` / an assertion). Standing the peg up needs wrist rotation, which `pd_ee_delta_pos` cannot
  command, so the task does not fit the 4-D action space every result here uses.
- **PullCube-v1: usable.** Same robot (`panda`), the same single 128 × 128 base camera, demos recorded with
  `pd_ee_delta_pos` itself. Replayed on `physx_cpu`, 24 of the first 30 demos succeed (80%; the others are dropped, as
  for every task). Converted demos are short: 8–50 steps, median 12.5. The cube starts 20 cm from the target and must
  end within 10 cm of it (xy), as on PushCube, but the robot pulls it towards its base instead of pushing it away.

Differences from the other tasks, fixed before any PullCube policy:
- **RL demos, not motion planning.** They are faster and more decisive: in the 24 converted demos the raw x, y, z
  commands go beyond the ±1 limit in 33%, 13% and 28% of steps.
- **Actions clipped to [−1, 1].** RL demos store the policy's raw outputs, which go beyond the normalised range (the
  gripper value is beyond ±1 in 91% of steps and reaches about ±2.6); the controller clips them before execution. `scripts/clip_actions.py` stores the
  clipped values, which are the commands actually executed. This applies to every condition (true labels, the IDM's
  training targets, the labelled demos).
- **50-step evaluation episodes** (the task's default; every demo fits).
- **Fewer action-free demos:** about 80% of 1,024 demos survive replay, so about 720 action-free demos (PickCube 900).

## Mac smoke test (2026-12-02)

`DEMO_COUNT=130`, 100 training steps, both conditions: 103 of 130 demos replayed (79%), 41.3% of all action values
clipped, IDM and both policies trained, evaluation and the failure analysis ran on PullCube (exit 0). No success is
expected at 100 steps (0 / 10).

## Design

Runner `scripts/run_phase3_noise.sh` with `TASK=PullCube-v1 DEMO_TYPE=rl MAX_STEPS=50`, otherwise the PickCube settings:
ACT RGB, 12k steps, N = 100 labelled demos (0–99), CPU failure analysis on 100 scenes (scene seed 10000), paired exact
McNemar tests. Stages as on PushCube: "cube moved" (≥ 2 cm), "reached target", success.

| Session | Account | Seed | GPU 0 | GPU 1 |
|---|---|---|---|---|
| 37 | third | 0 | `pl_upper` (true labels) | `pl_idm60k_wl` (raw 60k-IDM labels, ReLU, as at N = 100 on PickCube) |

If the upper bound passes, sessions 38–40 (after the weekly quota reset on 2026-12-05): `fusion_i60` at seed 0, then
seeds 1 and 2 of the upper bound, raw IDM labels and `fusion_i60`.

## Prediction (written 2026-12-02, before any PullCube policy was trained)

1. The upper bound is **usable** if CPU success at end is at least 70 / 100 (the bar used for StackCube and PushCube).
   We expect it to pass, with less confidence than we had for PushCube: the demos come from a policy that pulls
   decisively, and a policy that stops pulling early, as on PushCube, would fail the 10 cm radius.
2. Raw 60k-IDM labels: if they fall at least 20 episodes below the upper bound, the PickCube label-error effect
   carries over to a second task. If they come within 10 episodes, this task tolerates the IDM's errors (as PushCube
   suggested), and that is reported as the result. Between 10 and 20: inconclusive at one seed.
3. Decision: below 70, no more second-task sessions are spent; the paper reports that three second tasks were tried
   and none reached a usable upper bound with this policy recipe, as a limitation.

Success once is reported alongside success at end.

## Outcome (session 37, 2026-12-03)

Ran as designed (third account, `snigdhashahriar/phase3-pull-s37`, code 130fa92; the first push stayed queued for
hours and was cancelled, version 2 ran in about 4.2 h). 796 of 1,000 demos converted. Results:
[`results/action_free/pullcube/README.md`](../results/action_free/pullcube/README.md).

CPU success at end: upper bound **83 / 100**, raw `idm60k_wl` labels **79 / 100** (paired 14/10, p = 0.54). Raw IDM
labels: step R² x 0.94, y 0.94, z 0.97, gripper 97.5%. GPU at the end of training: 33 and 36 (success once 96, 93).

1. **Held.** The upper bound (83) passes the bar of 70.
2. **Within 10 episodes (4 below, not significant): by the rule fixed beforehand, PullCube tolerates the IDM's
   errors**, and that is reported as the result. The label-error effect found on PickCube does not appear on this
   task at one seed.
3. Not triggered (the upper bound passed).

Failures of both policies: about 10 episodes never move the cube; 7 and 10 pull it into the target and then past
its centre, ending just outside the 10 cm radius (median 11.0 / 11.7 cm). The RL demos stop at first success, at
a median of 12.5 steps.

Next sessions: not decided yet. The planned follow-up (sessions 38–40: `fusion_i60`, then seeds 1 and 2) assumed a gap
for anchoring to recover; with raw IDM labels level with the upper bound there is little to recover, so the design is
revisited with the user before more GPU time is spent.

## Follow-up: seeds 1 and 2, and anchored labels (plan and prediction written 2026-12-03, before these runs)

Decided with the user after session 37: PullCube becomes the paper's second task, reported as a **boundary
condition** (short episodes, accurate IDM labels) rather than as a second test of anchoring. Same settings as
session 37 (`TASK=PullCube-v1 DEMO_TYPE=rl MAX_STEPS=50`, N = 100, 12k steps, CPU failure analysis, 100 scenes, scene
seed 10000). `fusion_i60` = the anchored labeller with the 60k IDM (ReLU, as on PickCube at N = 100).

| Session | Account | GPU 0 | GPU 1 | When |
|---|---|---|---|---|
| 38 | third | `pl_upper`, seed 1 | `pl_idm60k_wl`, seed 1 | now |
| 39 | third | `pl_upper`, seed 2 | `pl_idm60k_wl`, seed 2 | now |
| 40 | third | `pl_fusion_i60_s0` (seed 0) | `pl_fusion_i60_s1` (seed 1) | now (after 38–39 if Kaggle queues it) |
| 41 | main or second | `pl_fusion_i60`, seed 2 | – | after the quota reset on 2026-12-05 (ran on the third account on 2026-12-03, which had 4.5 h left) |

Session 40 runs two seeds of one condition in one kernel (`SEED=0 SEED2=1`: the runner's TAG2 uses `SEED2`). Mac smoke
test (2026-12-03, 60 steps): two labellers (seeds 0 and 1) and two runs, separate splits and outputs, exit 0.
Estimated GPU time: sessions 38 and 39 about 4.2 h each (as session 37), session 40 about 5 h; about 13.5 h of the
third account's remaining ~16 h.

Prediction:
4. **Raw IDM labels stay level with true labels**: on the three-seed mean, raw IDM labels are within 10 episodes of
   the upper bound (session 37: 79 vs 83).
5. **Anchoring is safe where raw labels already work**: on the three-seed mean, `fusion_i60` is no more than 10
   episodes below raw IDM labels. Pushing gave less exact position-rebuilt labels (PushCube R² 0.94 / 0.86 / 0.83,
   because the cube resists the gripper), so a small loss is possible (on PullCube's labelled demos the position-to-action fit is better, R² 0.98 / 0.95 /
   0.97, Mac smoke test 2026-12-03); more than 10 below means anchoring can cost
   success when raw labels are already good, and the paper says so.

Seed spread with mildly noisy labels has been up to ~22 episodes on PickCube, so both are read on the three-seed
means and per-seed paired tests.


## Outcome: seeds 1 and 2 (sessions 38, 39, 2026-12-03)

Ran as designed (code 6663723). CPU success at end, upper bound / raw IDM labels: seed 1 75 / 82 (paired 8 / 15,
p = 0.21), seed 2 77 / 80 (10 / 13, p = 0.68); with seed 0 (83 / 79) the three-seed means are **78.3 / 80.3**.
Results: [`results/action_free/pullcube/README.md`](../results/action_free/pullcube/README.md).

4. **Held.** Raw IDM labels are within 10 of the upper bound on the three-seed mean (2 above).
5. Pending (session 40 running: `fusion_i60` seeds 0 and 1; seed 2 is session 41).

## Outcome: anchored labels, seeds 0 and 1 (session 40, 2026-12-03)

Ran as designed (code 6663723; one kernel, `SEED=0 SEED2=1`). CPU success at end: `fusion_i60` **82** (seed 0) and
**84** (seed 1), against raw IDM labels 79 and 82 (paired 8 / 5, p = 0.58; 10 / 8, p = 0.82) and true labels 83 and 75.
Anchored labels are slightly more accurate than raw IDM labels here (x R² 0.96 / 0.95 vs 0.92 / 0.91).

5. Still pending (read on the three-seed mean; seed 2 is session 41). Two-seed mean 83.0 against 80.5 for raw IDM
   labels at the same seeds: no sign of a loss so far.

## Outcome: anchored labels, seed 2 (session 41, 2026-12-03)

Ran on the third account, not after the reset as planned: the user found 4.5 h left on it. Same settings as session 40,
one run (`SEED=2`), training capped at 3.7 h to fit the quota (not reached: 12,000 steps, exit 0; code 6a34033).
CPU success at end **84** (raw IDM labels 80, paired 10 / 6, p = 0.45; true labels 77).

5. **Held.** Three-seed means: anchored **83.3**, raw IDM labels 80.3, true labels 78.3. Anchored labels are 3.0 above
   raw IDM labels, not below them. No paired difference is significant at any seed.
