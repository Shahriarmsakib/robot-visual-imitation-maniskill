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
