# IDM training budget, Morin et al.'s IDM recipe and rescaled labels (sessions 19–22)

Plan and prediction (written before these runs): [`experiments/phase3_idm_budget.md`](../../../experiments/phase3_idm_budget.md).
Data: N = 100 labelled demos (0–99, true actions) + 900 action-free demos labelled by an IDM trained inside the
Kaggle session on the 100 labelled demos with the session's seed. Policy: ACT RGB, 12k steps, same settings as every
other run. Code 861ebbb (sessions 19–20), 97526d9 (session 21) and 88668bd (session 22). Main measure: CPU stage analysis (`scripts/failure_analysis.py`, `physx_cpu`, 100 episodes,
10 envs, scene seed 10000), paired exact McNemar tests (`scripts/paired_tests.py`, `../noise_sweep/paired_tests.json`).

## Conditions

- `idm60k`: our small IDM (arm B's network, 3 frames), trained 60k steps instead of 3k.
- `idm_morin`: Morin et al. (2026)'s Procgen IDM recipe adapted to continuous actions (IMPALA CNN, 64×64 input,
  2 frames, Adam 2e-4 with warm-up and linear decay, batch 128, 60k steps, SmoothL1 for xyz).
- `idm60k_wl` (session 21, seed 2; session 22, seed 1): as `idm60k` but its learning rate warms up and decays
  linearly to 0, because the seed-1 `idm60k` (constant rate) collapsed.
- `idm60k_wl_vm` (session 22, seed 1): the same session's `idm60k_wl` labels divided per axis by a shrinkage estimate
  from variance matching ([plan and prediction](../../../experiments/phase3_idm_rescale.md),
  [label checks](../idm_calibration_mac/README.md)).

## Label quality on the 900 action-free demos (Kaggle, `label_error_structure.json`)

| Run | Step R² x / y / z | Slope x / y / z | Error lag-1 autocorr x / y / z | 30-step displacement R² x / y / z | Gripper acc | IDM time on T4 |
|---|---|---|---|---|---|---|
| seed 0 `idm60k` | 0.68 / 0.92 / 0.94 | 0.73 / 0.90 / 0.97 | 0.80 / 0.73 / 0.79 | 0.81 / 0.96 / 0.97 | 95.9% | 21 min |
| seed 0 `idm_morin` | 0.73 / 0.95 / 0.95 | 0.73 / 0.92 / 0.94 | 0.84 / 0.75 / 0.81 | 0.83 / 0.97 / 0.97 | 99.2% | 2.2 h |
| seed 1 `idm60k` | **0.00 / 0.00 / 0.00** | 0 / 0 / 0 | — | — | 54.6% (= majority) | 21 min |
| seed 1 `idm_morin` | 0.76 / 0.95 / 0.95 | 0.74 / 0.93 / 0.94 | 0.82 / 0.71 / 0.77 | 0.84 / 0.97 / 0.97 | 98.9% | 2.3 h |
| seed 2 `idm60k_wl` | 0.79 / 0.94 / 0.96 | 0.75 / 0.92 / 0.95 | 0.84 / 0.76 / 0.83 | 0.88 / 0.97 / 0.98 | 98.1% | 22 min |
| seed 2 `idm_morin` | 0.75 / 0.94 / 0.95 | 0.76 / 0.93 / 0.94 | 0.76 / 0.64 / 0.73 | 0.85 / 0.97 / 0.97 | 99.2% | 2.3 h |
| seed 1 `idm60k_wl` | 0.71 / 0.92 / 0.95 | 0.72 / 0.91 / 0.95 | 0.85 / 0.78 / 0.81 | 0.83 / 0.96 / 0.98 | 98.1% | 22 min |
| seed 1 `idm60k_wl_vm` (same labels, rescaled; estimate x 0.77, y 0.97, z 0.89) | 0.64 / 0.92 / 0.93 | 0.94 / 0.93 / 1.07 | 0.80 / 0.77 / 0.82 | 0.82 / 0.96 / 0.97 | 98.1% | |
| reference: arm B IDM (3k steps, Kaggle) seed 0 / 1 | x 0.23 / 0.12, y 0.29 / 0.51, z 0.81 / 0.80 | | | | 94.3% / 93.6% | |

**The seed-1 `idm60k` IDM collapsed**: it predicts a constant (final training loss 0.70, R² 0, gripper accuracy equal
to the majority class). Our small IDM at a constant learning rate of 1e-3 is not stable over 60k steps at every
seed. That run is a failed IDM, not a test of well-trained labels; its policy (0/100, never approaches the cube) is
reported but not used for conclusions. With the learning-rate decay of `idm_morin` (`idm60k_wl`, seed 2) the same
small IDM trained normally (final loss 9e-8) and gave the best x labels so far (R² 0.79).

## Policy results (CPU, 100 episodes, scene seed 10000)

| Run | Reached cube | Grasped | Stable lift | Reached goal | Success at end | Main failure |
|---|---|---|---|---|---|---|
| seed 0 `idm60k` | 97 | 97 | 86 | 41 | **30** | grasped, not delivered 37; grasp lost 19 |
| seed 0 `idm_morin` | 96 | 99 | 87 | 29 | **27** | grasped, not delivered 61 |
| seed 1 `idm_morin` | 95 | 96 | 83 | 33 | **29** | grasped, not delivered 53 |
| seed 2 `idm60k_wl` | 99 | 99 | 86 | 43 | **31** | grasped, not delivered 42; grasp lost 14 |
| seed 2 `idm_morin` | 98 | 98 | 87 | 39 | **39** | grasped, not delivered 51 |
| seed 1 `idm60k_wl` | 95 | 94 | 82 | 31 | **24** | grasped, not delivered 50; grasp lost 13 |
| seed 1 `idm60k_wl_vm` (rescaled) | 80 | 85 | 57 | 33 | **10** | grasped, not delivered 26; grasp lost 26; reached goal, then lost 23; never approaches 13 |
| seed 1 `idm60k` (collapsed IDM) | 0 | 0 | 0 | 0 | 0 | never approaches |
| upper bound (true labels) seed 2 | 100 | 100 | 95 | 97 | 96 | |
| `xy025` (random x, y noise of the 3k IDM's size) seed 2 | 100 | 100 | 94 | 93 | 93 | |
| upper bound (true labels) seed 0 / 1 | 100 / 100 | 100 / 100 | 96 / 97 | 97 / 98 | 95 / 97 | |
| `xy_shrink07` (x, y × 0.7) seed 0 / 1 / 2 | 87 / 75 / 79 | 83 / 75 / 77 | 70 / 56 / 58 | 27 / 27 / 29 | 25 / 23 / 26 | |
| arm B (3k IDM) seed 0 / 1 | 9 / 24 | 12 / 27 | 7 / 9 | 0 / 1 | 0 / 0 | never approaches |
| arm A (100 labelled only) seed 0 / 1 | 97 / 98 | 96 / 97 | 90 / 95 | 11 / 16 | 3 / 13 | grasped, not delivered |

GPU (`physx_cuda`) training evaluation, final: seed 0 `idm60k` 3, `idm_morin` 13; seed 1 `idm_morin` 15, `idm60k` 0
seed 2 `idm60k_wl` 17, `idm_morin` 16; seed 1 `idm60k_wl` 10, `idm60k_wl_vm` 1 (upper bound on GPU: seed 0 43, seed 2 49).

Paired tests (success at end unless stated):

- Upper bound vs new labels: 95 vs 30 (65/0, p = 5e-20), 95 vs 27 (69/1, p = 1e-19); seed 1: 97 vs 29 (68/0, p = 7e-21);
  seed 2: 96 vs 31 (66/1, p = 9e-19), 96 vs 39 (57/0, p = 1e-17).
- New labels vs `xy_shrink07` of the same seed: 30 vs 25 (p = 0.44), 27 vs 25 (p = 0.86); seed 1: 29 vs 23 (p = 0.34); seed 2: `idm60k_wl` 31 vs 26 (18/13, p = 0.47), `idm_morin` 39 vs 26 (23/10,
  p = 0.035). Not different, except seed-2 `idm_morin`, which is above at p = 0.035 (one test among many, uncorrected).
- `idm_morin` vs `idm60k` (seed 0): 27 vs 30 (10/13, p = 0.68); seed 2 vs `idm60k_wl`: 39 vs 31 (16/8, p = 0.15). Not
  different at either seed.
- `idm_morin` across seeds: 27, 29, 39. Seed 2 is above seeds 0 and 1 (15/3, p = 0.008; 13/3, p = 0.02). The IDM is
  retrained with each seed, so this is the spread of the whole pipeline, not of the policy alone.
- `idm60k` seed 0 vs `idm60k_wl` seed 2: 30 vs 31 (9/10, p = 1).
- Against `xy025` of seed 2 (93): 31 and 39 (p ≤ 7e-18).
- New labels vs arm B (seeds 0, 1): success 27–30 vs 0 (p ≤ 4e-9); reaching the cube 95–97 vs 9–24 (p ≤ 9e-22).
- New labels vs arm A: same reaching and grasping (p ≥ 0.38), but reaching the goal 29–41 vs 11–16 (p ≤ 0.006).

- Session 22 (seed 1): rescaled vs raw labels of the same IDM, success at end 10 vs 24 (5/19, p = 0.007); reaching
  the cube 80 vs 95 (0/15, p = 6e-5), stable lift 57 vs 82 (2/27, p = 2e-6), reaching the goal 33 vs 31 (p = 0.85).
  Raw `idm60k_wl` vs `xy_shrink07` seed 1: 24 vs 23 (14/13, p = 1); vs `idm_morin` seed 1: 24 vs 29 (8/13, p = 0.38);
  vs `idm60k_wl` seed 2: 24 vs 31 (4/11, p = 0.12). Rescaled vs `xy_shrink07` seed 1: 10 vs 23 (5/18, p = 0.011);
  vs time-correlated noise (`xy025_ar09`) seed 1: 10 vs 48 (4/42, p = 5e-9); vs arm A seed 1: 10 vs 13 (p = 0.68).

## Session 22: rescaling the labels to undo the shrinkage makes the policy worse

Prediction (written before the run): success ≥ ~80 if shrinkage is the main cause, ~45–55 if persistent errors also
matter, ~30 if shrinkage does not explain the gap. **Outcome: 10, below the raw labels of the same IDM (24, p = 0.007),
which none of the three predicted.** One seed.

The rescaling did what it was designed to do on the labels (x slope 0.72 → 0.94), but it also scaled up the label
errors (x step R² 0.71 → 0.64) and overshot z (slope 1.07). The policy then fails earlier and in new ways: it reaches
the cube less often (80 vs 95) and keeps a stable lift far less often (57 vs 82), and of the episodes that reach the
goal, 23 lose it again (7 with raw labels). Reaching the goal at all is unchanged (33 vs 31).

What this means for the shrinkage account: the ×0.7 shrinkage condition shrinks *true* actions and has no other error;
the IDM's labels are shrunk *and* carry errors that persist over time (lag-1 autocorrelation ≈ 0.8). Their shrinkage
is what a squared-error IDM does when it is unsure (it predicts the conditional mean), so dividing it out also enlarges
those persistent errors, and in this run that cost more than the shrinkage itself. So the match between raw IDM
labels and the ×0.7 condition (level in five of six same-seed pairs, including seed 1: 24 vs 23) should not be
read as shrinkage alone causing the gap. Which part of the rescaled labels hurts, the enlarged x errors or the z
overshoot, is not separated by this run.

## Reading

Over the three seeds, the valid runs of our small IDM and the three of Morin et al.'s recipe give 30, 31, 24 (seed 0
constant rate, seeds 2 and 1 with decay) and 27, 29, 39: mean 28.3 and 31.7. The numbered points below were written after sessions 19–20 and still hold at seed 2.

1. **Training the IDM properly removes arm B's collapse.** With 60k-step labels the policy reaches and grasps the cube
   as often as with labelled demos only (95–99 of 100), against 9–27 for arm B, and succeeds in 27–39 episodes against 0.
2. **It stays far below true labels** (27–39 vs 95–97) although the labels look accurate by per-step R²
   (0.68–0.76 on x, 0.92–0.95 on y and z). The policy grasps but mostly fails to bring the cube to the goal.
3. **Success is close to the x/y × 0.7 shrinkage condition** (25, 23, 26): level with it in five of six same-seed
   pairs (p ≥ 0.34; the seed-1 `idm60k_wl` of session 22 included, 24 vs 23, p = 1); only seed-2 `idm_morin` is above
   it (39 vs 26, p = 0.035). (Before session 22 this read "five of six"; it was four of five.) The new labels' remaining
   shrinkage on x (slope ≈ 0.73) is close to that condition's 0.7, while their y slope (0.90–0.93) is milder. This fits
   the noise sweep's finding that shrinkage, not error size, limits the policy, though it is not a direct test of it.
   The direct test (session 22, above) did not support it: undoing the shrinkage lowered success from 24 to 10.
4. **Morin et al.'s recipe is not better for the policy here** (27 vs 30 at seed 0, 39 vs 31 at seed 2, neither
   significant), despite better gripper labels (99% vs 96–98%); both share the x shrinkage (slope 0.73–0.76).
5. **The decaying learning rate fixes the collapse of our small IDM** (seed 2, `idm60k_wl`), and its policy (31) is
   level with the constant-rate seed-0 run (30).

## Against the prediction

| Prediction (written before the runs) | Outcome |
|---|---|
| 1. Success above 25 at every seed, above `xy_shrink07` | Above 25: yes for sessions 19–21 (27, 29, 30, 31, 39; the collapsed seed-1 `idm60k` aside); session 22's seed-1 `idm60k_wl` gave 24. Above `xy_shrink07`: **mostly no**, level with it in four of five pairs (p ≥ 0.34; five of six with session 22's seed 1, 24 vs 23); seed-2 `idm_morin` above (39 vs 26, p = 0.035) |
| 2. Below 90 at most seeds | Yes, at every seed (27–39) |
| 3. `idm_morin` at least as good as `idm60k`, maybe within seed spread | Within spread (27 vs 30, p = 0.68; 39 vs 31, p = 0.15); not significantly better |

The policy did worse than predicted: the remaining shrinkage seems to cost as much as shrinking both x and y by 0.7.
Three seeds for `idm_morin`; two valid seeds for our small IDM (one at a constant rate, one with decay).

## Files

- `runs/seed{0,1}_{idm60k,idm_morin}/`, `runs/seed2_{idm60k_wl,idm_morin}/`, `runs/seed1_{idm60k_wl,idm60k_wl_vm}/`
  (with `runs/session22_kernel_summary.txt`): config, metrics, sessions, training log and the IDM's label metrics from the
  Kaggle output (checkpoints and label files not committed).
- `failure_analysis/metrics/`: per-episode CPU stage analysis and run summaries.
- `label_error_structure.json`: structure of the Kaggle labels (`scripts/label_error_structure.py`).
