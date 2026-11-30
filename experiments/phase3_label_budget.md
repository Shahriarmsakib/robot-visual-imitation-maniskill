# Phase 3: how the labels' value depends on the number of labelled demos (plan and prediction, written before the runs)

## Why

Every PickCube result in the core table uses N = 100 labelled demos. The paper is about label efficiency, so the main
comparison (raw IDM labels vs position-anchored labels, `fusion_i60`) is repeated with fewer labelled demos:
N = 25 and 50, three seeds each. The action-free pool stays the same 900 demos (100–999); the true-label upper bound
(96 on average) does not depend on N.

Earlier single-seed data point at N = 25 with the undertrained 3k IDM: 0 / 100 with or without pseudo-labels
([`results/action_free/policy_N25/README.md`](../results/action_free/policy_N25/README.md)).

## Design

Runner `scripts/run_phase3_noise.sh` with `N=25` or `N=50`, same ACT settings (12k steps), same evaluation (CPU
failure analysis, 100 scenes, scene seed 10000, paired exact McNemar tests).

- Labelled demos: the seed's fixed random draw of N ids from 0–99 (`labelled_split`, as for the N = 25 runs).
- `idm60k_wl`: raw labels from the 60k-step IDM trained on those N demos.
- `fusion_i60`: the fusion labeller with the 60k IDM. Its IDM and CNNs train on the first 80% of the N labelled ids
  and calibrate on the rest (20 / 5 at N = 25, 40 / 10 at N = 50; at N = 100 unchanged: 0–79 / 80–99). Gripper
  from that IDM. No true action of an action-free demo is used.

| Session | Account | N | Seed | GPU 0 | GPU 1 |
|---|---|---|---|---|---|
| 29 | second | 25 | 0 | `idm60k_wl` | `fusion_i60` |
| next | – | 50 | 0 | `idm60k_wl` | `fusion_i60` |
| then | – | 25, 50 | 1, 2 | same | same |

About 5 GPU-hours per session, six sessions. A policy trained on the N labelled demos alone (no action-free data)
is a possible later reference if compute allows.

## Prediction (written 2026-11-30, before any policy at N = 25 or 50 with these labellers)

1. `fusion_i60` is above raw IDM labels at every N and seed (N = 100: 64 / 86 / 78 vs 17 / 24 / 31).
2. Both fall as N falls, raw IDM labels faster: at N = 25 raw IDM labels average below 15.
3. The advantage of `fusion_i60` over raw labels (three-seed mean) is at least 15 episodes at N = 25 and at N = 50.

If `fusion_i60` collapses at N = 25 as well (mean below 15), anchoring needs more than 20 labelled demos to train
its position CNN, and the method's range is stated as N ≥ 50.

## Outcome

Not run yet.
