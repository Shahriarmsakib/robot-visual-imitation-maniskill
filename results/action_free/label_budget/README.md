# Label budget: N = 25 labelled demos (session 29, seed 0)

Plan and prediction: [`experiments/phase3_label_budget.md`](../../../experiments/phase3_label_budget.md).

## Run

Second Kaggle account, `knusaibahafiz/phase3-n25-s29`, code `8ebdfaf`, 2026-11-30. PickCube-v1, N = 25 labelled
demos (seed 0's fixed draw from 0–99, the same ids as the earlier N = 25 run), 900 action-free demos (100–999),
ACT RGB 12k steps. GPU 0: raw labels from the 60k-step IDM (`n25_idm60k_wl`); GPU 1: fusion labeller with that IDM
(`n25_fusion_i60`, IDM and CNNs trained on 20 of the 25 labelled demos, calibrated on 5).
Kernel log: [`runs/session29_kernel_summary.txt`](runs/session29_kernel_summary.txt).

## The 60k-step IDM failed to train at N = 25

At N = 25 the IDM's training loss stays at about 0.69 for all 60k steps, which is the loss of a gripper guess at
chance (ln 2 = 0.693) plus near-zero motion: the network outputs a constant. The IDM inside the labeller (20 demos)
first fits its data (loss 0.0001 at step 5k), then jumps to 0.71 by step 10k and never recovers. At N = 100 the
same recipe falls smoothly to 0.0000 (sessions 23–25). No gradient clipping is used in `train_idm`
(`src/action_free/idm.py`), so this looks like a training divergence on a very small data set, not a property of
the labels. The earlier 3k-step IDM on the same 25 demos did train (gripper 88.1%).

Label quality on the 900 action-free demos (against their true actions):

| Labels | x R² | y R² | z R² | Gripper accuracy |
|---|---|---|---|---|
| Raw 60k IDM (`n25_idm60k_wl`) | −0.01 | 0.00 | 0.00 | 54.6% (= always the majority class) |
| Fusion with that IDM (`n25_fusion_i60`) | 0.77 | 0.93 | 0.83 | 54.6% (gripper taken from the IDM) |
| Position CNN alone | −0.51 | 0.54 | 0.50 | – |
| Fusion, finger-opening gripper (not trained as a policy) | 0.77 | 0.93 | 0.83 | 62.5% |

(`labels/`; for comparison at N = 100, seed 0: fusion_i60 gripper 98%, see `../labeller_idm60k/`.)

## Policies (CPU failure analysis, 100 scenes, scene seed 10000)

| Stage | Raw IDM labels | fusion_i60 | Paired test |
|---|---|---|---|
| Reached the cube (within 3 cm) | 0 | **73** | 73 vs 0, p = 2e-22 |
| Grasped | 0 | 0 | |
| Stable lift | 0 | 0 | |
| Success at end | **0** | **0** | |

Median closest gripper-to-cube distance: raw IDM labels 16.7 cm, fusion 1.8 cm. GPU (training-time) success: 0 at
every evaluation for both. With constant labels the raw-IDM policy does not head for the cube; the fusion policy's
position-anchored motion labels take it to the cube in 73 episodes, but its gripper labels never close, so it never
grasps.

## What this does and does not show

- It shows the anchored motion labels survive N = 25 (x, y, z R² 0.77 / 0.93 / 0.83 with 20 training demos, close
  to N = 100) even when the IDM's motion output is useless.
- It does **not** test the prediction (fusion above raw labels in success at N = 25), because the gripper labels of
  both conditions came from an IDM that failed to train. One seed.

## Fix (Mac check, 2026-11-30)

Same IDM (N = 25, seed 0, 60k steps), labels checked on the first 100 action-free demos:

| IDM training | Loss at 9k / 10k / 60k | x R² | y R² | z R² | Gripper |
|---|---|---|---|---|---|
| As in session 29 (no clipping) | 0.0001 / 0.69 / 0.69 | 0.00 | 0.00 | 0.00 | 55.0% (majority) |
| Gradient norm clipped to 1.0 | 0.0001 / 0.0000 / 0.0000 | 0.31 | 0.79 | 0.85 | 85.9% |

Label-budget sessions from session 30 on use the clipped IDM; see the plan.

## Session 30: rerun with the IDM's gradient norm clipped to 1.0 (seed 0)

Second account, `knusaibahafiz/phase3-n25clip-s30`, code `d9c15c9`, 2026-11-30. Same as session 29 except
`--grad-clip 1.0` for the raw-label IDM and `LABELLER_IDM_CLIP=1.0` for the labeller's IDM. Kernel log:
[`runs/session30_kernel_summary.txt`](runs/session30_kernel_summary.txt); labels: `labels/s30/`.

**The clip fixed the raw-label IDM but not the labeller's IDM.** The raw-label IDM (25 demos) trained stably (loss
0.0000 at 60k): x R² 0.33, y 0.79, z 0.83, gripper 85.9% (Mac check: 0.31 / 0.79 / 0.85, 85.9%). The labeller's IDM
(20 demos) diverged exactly as in session 29: its logged loss is identical at every step (0.0001 at 5k, 0.7085 at 10k,
0.7137 at 60k), although its recorded settings show `grad_clip: 1.0`. So the clip never acted on that run (the
gradient norm never exceeded 1.0), and the divergence is not caused by a large gradient. The Mac check's success with
clipping on the 25-demo IDM may therefore come from the clip changing the early training path (it did act during
warm-up there: loss at 1k 0.080 vs 0.0065), not from removing the cause. Fusion labels: x, y, z R² 0.79 / 0.95 / 0.84,
gripper 54.6% (majority, from the failed IDM).

| Stage (CPU, 100 scenes) | Raw IDM labels, clipped | fusion_i60 (labeller IDM diverged) | Paired test |
|---|---|---|---|
| Reached the cube | 37 | **87** | 52 vs 2, p = 2e-13 |
| Grasped | **38** | 0 | 0 vs 38, p = 7e-12 |
| Stable lift | **30** | 0 | 0 vs 30, p = 2e-9 |
| Reached target | 2 | 0 | |
| Success at end | **1** | **0** | |

GPU (training-time) success at end: raw IDM labels 1, 1, 1 at 4k, 8k, 12k; fusion 0. Raw IDM labels, clipped vs
session 29 (diverged): grasped 38 vs 0 (p = 7e-12), success 1 vs 0.

Reading: with a working IDM, raw IDM labels at N = 25 grasp and lift the cube in about a third of the episodes but
almost never deliver it (1 / 100; prediction 2, raw labels below 15 at N = 25, consistent so far, one seed). Fusion
is still untested at N = 25: its motion labels take the policy to the cube in 87 episodes, but its gripper labels
never close.

## Second fix: LeakyReLU in the IDM (Mac check, 2026-11-30)

A diagnostic of the labeller's case (20 demos) found a dying-ReLU collapse at about step 850 (loss 0.012 → 0.69,
weight norm frozen afterwards; gradient norms 2–7 before it), which clipping does not remove. With LeakyReLU (slope
0.01) and no clipping, seed 0, 60k steps, labels scored on the first 100 action-free demos:

| IDM | Loss at 1k / 10k / 60k | x R² | y R² | z R² | Gripper (majority 55.0%) |
|---|---|---|---|---|---|
| Labeller's IDM, 20 demos | 0.0026 / 0.0001 / 0.0000 | −4.74 | −2.41 | −0.21 | 89.7% |
| Raw-label IDM, 25 demos | 0.0026 / 0.0001 / 0.0000 | −0.15 | 0.60 | 0.72 | 88.0% |

Neither collapsed; the gripper is well above the majority rate. Motion from the 20-demo IDM is worse than zero
(fusion's motion comes from its image anchoring). Session 31 reruns N = 25, seed 0 with LeakyReLU in both IDMs; see
the plan.

## Session 31: rerun with LeakyReLU in both IDMs (seed 0)

Second account, `knusaibahafiz/phase3-n25leaky-s31`, code `f813ae9`, 2026-11-30. Same as session 29 except
`--act leaky` for the raw-label IDM and `LABELLER_IDM_ACT=leaky` for the labeller's IDM, no clipping. Kernel log:
[`runs/session31_kernel_summary.txt`](runs/session31_kernel_summary.txt); labels: `labels/s31/`.

**Both IDMs trained.** The raw-label IDM's loss spiked once (0.089 at step 15k) and recovered (0.0000 at 60k); the
labeller's IDM fell smoothly to 0.0000. Label quality on the 900 action-free demos:

| Labels | x R² | y R² | z R² | Gripper (majority 54.6%) |
|---|---|---|---|---|
| Raw LeakyReLU IDM (`n25l_idm60k_wl`) | 0.12 | 0.60 | 0.80 | 94.0% |
| Fusion with the LeakyReLU IDM (`n25l_fusion_i60`) | 0.68 | 0.88 | 0.82 | 83.9% (from its 20-demo IDM) |
| (Labeller's IDM alone, 20 demos) | 0.05 | 0.63 | 0.67 | 83.9% |
| (Fusion in session 30, constant IDM) | 0.79 | 0.95 | 0.84 | 54.6% |

| Stage (CPU, 100 scenes) | Raw IDM labels (leaky) | fusion_i60 (leaky) | Paired test |
|---|---|---|---|
| Reached the cube | 39 | **55** | 23 vs 7, p = 0.005 |
| Grasped | 43 | **52** | 18 vs 9, p = 0.12 |
| Stable lift | 26 | **43** | 24 vs 7, p = 0.003 |
| Reached target | 3 | **16** | 13 vs 0, p = 2e-4 |
| Success at end | **1** | **12** | 11 vs 0, p = 0.001 |

GPU (training-time) success at end at 4k / 8k / 12k: raw 1 / 1 / 2, fusion 1 / 7 / 6.

Against session 30's clipped raw-label policy on the same scenes (the check fixed before the run, since the leaky
raw-label IDM's x labels were weaker on the Mac): fusion 12 vs 1, paired 11 vs 0, p = 0.001. The two raw-label
policies (leaky vs clipped ReLU) do not differ at any stage (success 1 vs 1; grasped 43 vs 38, p = 0.36).

Reading (one seed): with a working IDM, anchored labels beat raw IDM labels at N = 25 (12 vs 1), but both are far
below N = 100 (fusion 64 / 86 / 78, raw 17 / 24 / 31 at seeds 0–2). The fusion policy now grasps and lifts, but
delivers the cube in only 16 episodes. Two things are weaker than at N = 100: fusion's gripper labels (83.9% vs 98%)
and its x labels (R² 0.68; 0.79 in session 30 with a constant IDM, so a poor but non-constant IDM pulls fusion's
motion slightly down at this budget).

## Sessions 32 and 33: N = 50 (seed 0) and N = 25 (seed 1), LeakyReLU in both IDMs

Code `7457f4e`, 2026-12-01, same recipe as session 31. Session 32: main account,
`shahriarmsakib/phase3-n50leaky-s32`, N = 50 seed 0 (labeller: 40 demos train, 10 calibrate). Session 33: second
account, `knusaibahafiz/phase3-n25leaky-seed1-s33`, N = 25 seed 1. Kernel logs: `runs/session32_kernel_summary.txt`,
`runs/session33_kernel_summary.txt`; labels: `labels/s32/`, `labels/s33/`. All four IDMs trained (loss 0.0000 at 60k,
no collapse).

Label quality on the 900 action-free demos:

| Labels | x R² | y R² | z R² | Gripper (majority 54.6%) |
|---|---|---|---|---|
| N = 50, seed 0: raw IDM | 0.41 | 0.80 | 0.89 | 94.1% |
| N = 50, seed 0: anchored (`fusion_i60`) | 0.80 | 0.88 | 0.92 | 92.9% |
| N = 25, seed 1: raw IDM | −0.02 | 0.64 | 0.76 | 91.2% |
| N = 25, seed 1: anchored | 0.61 | 0.90 | 0.90 | 92.1% |

CPU failure analysis (100 test scenes, scene seed 10000), paired exact tests:

| Stage | N = 50 s0 raw | N = 50 s0 anchored | paired | N = 25 s1 raw | N = 25 s1 anchored | paired |
|---|---|---|---|---|---|---|
| Reached the cube | 73 | 92 | 21 vs 2, p = 7e-5 | 48 | 77 | 31 vs 2, p = 1e-7 |
| Grasped | 78 | 92 | 16 vs 2, p = 0.001 | 48 | 76 | 30 vs 2, p = 2e-7 |
| Stable lift | 56 | 88 | 33 vs 1, p = 4e-9 | 35 | 68 | 35 vs 2, p = 1e-8 |
| Reached target | 9 | 69 | 60 vs 0, p = 2e-18 | 6 | 38 | 32 vs 0, p = 5e-10 |
| **Success at end** | **6** | **59** | 53 vs 0, p = 2e-16 | **2** | **18** | 18 vs 2, p = 4e-4 |

GPU (training-time) success at end at 4k / 8k / 12k: N = 50 raw 2 / 2 / 2, anchored 14 / 28 / 26; N = 25 seed 1 raw
1 / 1 / 2, anchored 13 / 16 / 13.

Comparisons across N (seed 0, same test scenes): anchored labels at N = 50 vs N = 100: 59 vs 64 (paired 14 vs 19,
p = 0.49); raw IDM labels at N = 50 vs N = 100: 6 vs 17 (2 vs 13, p = 0.007); anchored N = 50 vs N = 25: 59 vs 12
(48 vs 1, p = 2e-13).

Reading: at N = 50 anchored labels keep almost all of their N = 100 success (seed 0: 59 vs 64), while raw IDM labels
lose most of theirs (6 vs 17). At N = 25 anchored labels beat raw labels at both seeds so far (12 vs 1, 18 vs 2) but
stay low. One seed at N = 50, two at N = 25.

## Sessions 34, 35 and 36: N = 25 (seed 2) and N = 50 (seeds 1 and 2), LeakyReLU in both IDMs

Same recipe as sessions 31–33. Session 34: main account, `shahriarmsakib/phase3-n25leaky-seed2-s34`, code `fee1a22`
(finished in 4.3 h although the account had 3.5 GPU-hours left). Sessions 35 and 36: third account,
`snigdhashahriar/phase3-n50leaky-seed1-s35` and `…-seed2-s36`, code `76609b1`. Kernel logs:
`runs/session34_kernel_summary.txt` to `runs/session36_kernel_summary.txt`; labels: `labels/s34/` to `labels/s36/`.
All six IDMs trained (final loss below 1e-6, no collapse).

Label quality on the 900 action-free demos:

| Labels | x R² | y R² | z R² | Gripper (majority 54.6%) |
|---|---|---|---|---|
| N = 25, seed 2: raw IDM | 0.14 | 0.69 | 0.84 | 92.9% |
| N = 25, seed 2: anchored | 0.56 | 0.78 | 0.86 | 85.3% |
| N = 50, seed 1: raw IDM | 0.53 | 0.85 | 0.90 | 95.8% |
| N = 50, seed 1: anchored | 0.88 | 0.95 | 0.96 | 91.7% |
| N = 50, seed 2: raw IDM | 0.53 | 0.84 | 0.91 | 94.4% |
| N = 50, seed 2: anchored | 0.87 | 0.94 | 0.95 | 94.1% |

CPU failure analysis (100 test scenes, scene seed 10000), raw / anchored and paired exact tests (anchored only vs raw
only):

| Stage | N = 25 s2 | paired | N = 50 s1 | paired | N = 50 s2 | paired |
|---|---|---|---|---|---|---|
| Reached the cube | 90 / 86 | 5 vs 9, p = 0.42 | 84 / 94 | 12 vs 2, p = 0.01 | 81 / 99 | 18 vs 0, p = 8e-6 |
| Grasped | 95 / 84 | 4 vs 15, p = 0.02 | 88 / 91 | 8 vs 5, p = 0.58 | 89 / 100 | 11 vs 0, p = 0.001 |
| Stable lift | 76 / 78 | 14 vs 12, p = 0.85 | 64 / 83 | 24 vs 5, p = 5e-4 | 67 / 89 | 24 vs 2, p = 1e-5 |
| Reached target | 11 / 37 | 29 vs 3, p = 3e-6 | 23 / 70 | 47 vs 0, p = 1e-14 | 22 / 73 | 51 vs 0, p = 9e-16 |
| **Success at end** | **7 / 28** | 22 vs 1, p = 6e-6 | **13 / 54** | 41 vs 0, p = 9e-13 | **12 / 60** | 48 vs 0, p = 7e-15 |

GPU (training-time) success at end at 4k / 8k / 12k: N = 25 seed 2 raw 4 / 2 / 3, anchored 9 / 8 / 11; N = 50 seed 1
raw 6 / 4 / 4, anchored 23 / 28 / 18; N = 50 seed 2 raw 3 / 7 / 8, anchored 18 / 20 / 24.

At N = 25 seed 2 the raw-label policy grasped more often than the anchored one (95 vs 84, p = 0.02). The anchored
gripper labels come from the labeller's own IDM, which trains on 20 demos instead of 25 and reached 85.3% gripper
accuracy here against 92.9% for the raw-label IDM. The anchored policy still finished far more episodes (28 vs 7).

Comparisons across N (same seed, same test scenes), success at end:

| Comparison | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Anchored, N = 100 vs N = 50 | 64 vs 59 (19 vs 14, p = 0.49) | 86 vs 54 (36 vs 4, p = 2e-7) | 78 vs 60 (23 vs 5, p = 9e-4) |
| Raw IDM, N = 100 vs N = 50 | 17 vs 6 (13 vs 2, p = 0.007) | 24 vs 13 (14 vs 3, p = 0.01) | 31 vs 12 (24 vs 5, p = 5e-4) |
| Anchored, N = 50 vs N = 25 | 59 vs 12 (48 vs 1, p = 2e-13) | 54 vs 18 (40 vs 4, p = 2e-8) | 60 vs 28 (33 vs 1, p = 4e-9) |

Reading: with three seeds at each N, anchored labels beat raw IDM labels in all nine paired runs. Seed 0 suggested
that anchored labels keep almost all of their N = 100 success at N = 50; seeds 1 and 2 do not (mean 76 at N = 100,
58 at N = 50). Relative to N = 100, anchored labels keep 76% of their success at N = 50 and 25% at N = 25; raw IDM
labels keep 43% and 14%. The N = 100 IDMs use ReLU and the N = 25 and 50 IDMs LeakyReLU, so the comparison across N
also changes this one detail of the recipe.

## Summary (CPU success at end, three seeds; LeakyReLU IDMs below N = 100)

| N | Raw IDM labels, seeds 0 / 1 / 2 | Mean | Anchored labels, seeds 0 / 1 / 2 | Mean | Mean advantage |
|---|---|---|---|---|---|
| 100 | 17 / 24 / 31 | 24.0 | 64 / 86 / 78 | 76.0 | 52.0 |
| 50 | 6 / 13 / 12 | 10.3 | 59 / 54 / 60 | 57.7 | 47.3 |
| 25 | 1 / 2 / 7 | 3.3 | 12 / 18 / 28 | 19.3 | 16.0 |

True labels (1000 demos, three seeds): 95 / 97 / 96.

Labelled demos alone (no action-free demos) at N = 25 and 50: [`../labelled_only/README.md`](../labelled_only/README.md)
(sessions 42–45; means 0.3 and 0.0).
