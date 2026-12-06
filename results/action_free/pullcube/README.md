# Second task, third try: PullCube-v1 (sessions 37–41)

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
  very short (success at step 6), so label errors have few steps to accumulate. One seed. (Later check,
  2026-12-05: the second reading does not hold. These labels drift more over 10 steps than PickCube's; see the last
  section.)

## Seeds 1 and 2 (sessions 38, 39)

Plan and prediction 4: [`experiments/phase3_pullcube.md`](../../../experiments/phase3_pullcube.md) (follow-up section,
written before these runs). Same settings as session 37, seeds 1 and 2 (third account,
`snigdhashahriar/phase3-pull-seed1-s38` version 4 and `-seed2-s39` version 3, after earlier pushes stayed queued and
were cancelled; code 6663723; about 3.6 h each). 796 of 1,000 demos converted in both, as in session 37. Kernel logs:
`runs/session38_kernel_summary.txt`, `runs/session39_kernel_summary.txt`; training-time evaluations:
`runs/session38_evals.csv`, `runs/session39_evals.csv`.

Raw 60k-IDM labels (`labels/noise_pl_idm60k_wl_seed{1,2}_idm_metrics.csv`): step R² x / y / z 0.91 / 0.91 / 0.97
(seed 1) and 0.92 / 0.94 / 0.97 (seed 2); gripper 97.4% and 97.7%.

CPU failure analysis, success at end (100 scenes, scene seed 10000):

| Labels on the action-free demos | Seed 0 | Seed 1 | Seed 2 | **Mean** |
|---|---|---|---|---|
| True actions (upper bound) | 83 | 75 | 77 | **78.3** |
| Raw IDM labels, 60k steps (`idm60k_wl`) | 79 | 82 | 80 | **80.3** |

Paired (only upper / only IDM succeeds): seed 0 14 / 10 (p = 0.54), seed 1 8 / 15 (p = 0.21), seed 2 10 / 13
(p = 0.68). None significant; the raw IDM labels are ahead at seeds 1 and 2.

Stages per seed (upper / IDM): cube moved ≥ 2 cm 92 / 93, 91 / 96, 95 / 95; reached target 90 / 89, 86 / 92, 91 / 90;
never reached the cube 10 / 11, 14 / 8, 9 / 10; reached the target and lost it 7 / 10, 11 / 10, 14 / 10. The lost
episodes end a median 11.0–11.5 cm (upper) and 11.7–15.6 cm (IDM) from the target centre, past it, as at seed 0.

GPU at the end of training (12k): seed 1 26 (upper) and 44 (IDM), seed 2 32 and 36; success once 92–97. As at seed 0,
much lower than the CPU analysis, which stays the measure.

Reading:
- **Prediction 4 held: on the three-seed mean, raw IDM labels are within 10 of the upper bound (80.3 vs 78.3; 2
  above).** PullCube tolerates the IDM's errors at three seeds, not only at seed 0.
- The seed spread of the upper bound (75–83) is larger than the gap between conditions.
- Anchored labels (`fusion_i60`, prediction 5): see below.

## Anchored labels, seeds 0, 1 and 2 (sessions 40, 41)

Plan and prediction 5: [`experiments/phase3_pullcube.md`](../../../experiments/phase3_pullcube.md). `fusion_i60` (the
anchored labeller with the 60k IDM, ReLU) at seeds 0 and 1 in one kernel (`SEED=0 SEED2=1`; third account,
`snigdhashahriar/phase3-pull-fusion-s40`, code 6663723, about 4.4 h). Kernel log: `runs/session40_kernel_summary.txt`;
evaluations: `runs/session40_evals.csv`; labeller summaries: `labels/noise_pl_fusion_i60_s{0,1}.json`.

Label accuracy on the 696 action-free demos (step R² x / y / z), seed 0 then seed 1:

| Labels | Seed 0 | Seed 1 |
|---|---|---|
| Raw IDM | 0.92 / 0.94 / 0.97 | 0.91 / 0.92 / 0.97 |
| Position CNN (rebuilt from positions alone) | 0.93 / 0.93 / 0.94 | 0.91 / 0.93 / 0.94 |
| Anchored (`fusion`) | 0.96 / 0.94 / 0.97 | 0.95 / 0.94 / 0.97 |

(The IDM inside the labeller is trained separately from the one in sessions 37–38, so its R² differs slightly.)
Position-to-action fit on the labelled demos: 0.98 / 0.95 / 0.97. Gripper 97.8% and 97.7%.

CPU success at end (100 scenes, scene seed 10000):

| Labels | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| True actions (upper bound) | 83 | 75 | 77 |
| Raw IDM labels | 79 | 82 | 80 |
| **Anchored labels** | **82** | **84** | **84** |

Paired (only first / only second succeeds): anchored vs raw IDM, seed 0 8 / 5 (p = 0.58), seed 1 10 / 8 (p = 0.82);
upper vs anchored, seed 0 10 / 9 (p = 1), seed 1 9 / 18 (p = 0.12). None significant.

Stages (seed 0 / seed 1): cube moved 93 / 97, reached target 87 / 92, never reached the cube 13 / 8, reached the target
and lost it 5 / 8 (median 12.4 / 13.1 cm from the centre at the end). GPU at the end of training: 39 and 45 (success
once 96, 94).

Reading: at seeds 0 and 1 anchored labels are level with raw IDM labels (82 vs 79, 84 vs 82) and with true labels.
Anchoring does not cost success on a task where raw labels already work, so far. Prediction 5 is read on the
three-seed mean and waits for seed 2 (session 41).

### Seed 2 (session 41) and the three-seed reading

`fusion_i60` at seed 2, one run (third account, `snigdhashahriar/phase3-pull-fusion-s41`, code 6a34033, about 3.7 h;
training capped at 3.7 h to fit the account's remaining quota, not reached: 12,000 steps, exit 0). Kernel log:
`runs/session41_kernel_summary.txt`; evaluations: `runs/session41_evals.csv`; labeller summary:
`labels/noise_pl_fusion_i60_s2.json`. Label R² x / y / z: raw IDM 0.91 / 0.94 / 0.97, position CNN 0.92 / 0.94 / 0.94,
anchored 0.96 / 0.94 / 0.97; gripper 98.2%.

CPU success at end 84 / 100. Paired: anchored vs raw IDM labels 10 / 6 (p = 0.45); upper vs anchored 6 / 13 (p = 0.17).
Stages: cube moved 95, reached target 88, never reached the cube 12, reached and lost 4 (median 11.6 cm from the
centre at the end). GPU at the end of training 36 (success once 96).

| Labels | Seed 0 | Seed 1 | Seed 2 | **Mean** |
|---|---|---|---|---|
| True actions (upper bound) | 83 | 75 | 77 | **78.3** |
| Raw IDM labels | 79 | 82 | 80 | **80.3** |
| Anchored labels | 82 | 84 | 84 | **83.3** |

- **Prediction 5 held: anchored labels are not more than 10 below raw IDM labels on the three-seed mean; they are
  3.0 above.** Anchoring costs nothing on a task where raw labels already work.
- No paired difference is significant at any seed, for any pair of conditions. The three conditions are level; the
  order of the means (anchored > raw IDM > true labels) is within the seed spread (true labels 75–83) and is not read
  as a ranking.

## Label error over 10 steps (exploratory, 2026-12-05)

The PickCube label-quality measures applied to these six label sets
([`../error_metrics/README.md`](../error_metrics/README.md#does-it-carry-over-to-pullcube-exploratory-2026-12-05)):
raw IDM labels drift 0.70–0.83 action units over 10 steps, about three times PickCube's raw IDM labels (0.20–0.23),
yet match true-label success here; anchored labels halve the drift (0.37–0.38) with no change in success. PullCube
tolerates the IDM's errors, and the accumulated-error measure does not explain why: it ranks label sets within a
task, not across tasks.
