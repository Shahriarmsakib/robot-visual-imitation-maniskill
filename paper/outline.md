# Paper outline (RA-L letter, 8 pages; arXiv version first)

Structure chosen 2026-12-02: **diagnose → explain → fix**. Each section states one claim that a single figure or
table lets the reader check. Every number below is copied from the result file named next to it; nothing here is new.
Seeds: three wherever a mean is given, unless stated. Success = CPU success at end on 100 test scenes (scene seed
10000); paired exact McNemar tests (`results/action_free/noise_sweep/paired_tests.json`).

## Working title (pick later)

1. *Accurate Pseudo-Labels Can Still Fail: How Error Accumulation Breaks Imitation from Action-Free Video*
2. *Beyond Per-Step Accuracy: Label Errors That Accumulate Break Visual Imitation, and Anchoring Fixes Them*
3. *Why Inverse-Dynamics Pseudo-Labels Fail Visual Imitation, and How Image Anchoring Recovers It*

## Abstract (draft skeleton, ~150 words)

Problem: learning a visuomotor policy from many action-free demos labelled by an inverse dynamics model (IDM).
Finding: labels with high per-step accuracy (step R² ≈ 0.86–0.89) still give 24 / 100 success against 96 with true
labels. Controlled label errors of matched size show why: random errors are harmless (94), errors that persist or
shrink the motion are not (49, 25). Across 33 label sets on one task, the error accumulated over 10 steps ranks
success (Spearman ρ = −0.86) far better than per-step R² (ρ = +0.56); on a second task, the level of drift a policy
tolerates is much higher. Fix: anchoring the labels to the gripper position read
from each frame (Kalman / RTS fusion) raises success to 76, and keeps an advantage down to 25 labelled demos. Every
prediction was written before its run; failed ones are reported. Simulation only (ManiSkill PickCube, ACT).

## Section plan and page budget

| § | Title (claim) | Pages | Figure / table | Equations |
|---|---|---|---|---|
| I | Introduction | 1.0 | `fig_method` (page 1, full width) | – |
| II | Related work | 0.4 | – | – |
| III | Setup and notation | 0.6 | – | (1)–(3) |
| IV | F1: IDM labels fail despite high per-step accuracy | 0.6 | `fig_success` (b) | – |
| V | F2: Structured errors break the policy, random ones do not | 0.9 | `fig_success` (a), `fig_stages` | (4)–(5) |
| VI | F3: Within a task, accumulated error predicts success, per-step accuracy does not | 0.8 | `fig_error_metrics`, `fig_trajectories` | (6) |
| VII | F4: Anchoring the labels to the images recovers most of the gap | 1.3 | `fig_label_budget` | (7)–(9) |
| VIII | How far the findings hold | 0.6 | `tab:predictions` | – |
| IX | Limitations and conclusion | 0.5 | – | – |
| | References | 1.3 | | |

Total about 8.0 pages. If space is short: move `fig_stages` to the appendix of the arXiv version, shorten VIII.

---

## I. Introduction (1.0 page)

1. Hook: action-free video is plentiful, action labels are not; the standard route trains an IDM on a few labelled
   demos and labels the rest (pseudo-labels). Its labels are usually judged by per-step accuracy.
2. The puzzle (our first observation): on PickCube with ACT, well-trained IDM labels are accurate per step (step R²
   0.86–0.89 on x, y, z combined) yet the policy succeeds in 24 / 100 episodes against 96 with true labels
   (`error_metrics.json`, `paired_tests.json`).
3. What we do: controlled label errors of matched size, an analysis over 33 label sets, a simple fix, and checks of
   how far it holds; all predictions written before the runs.
4. Contributions (numbered, one line each):
   - F1 the gap: accurate-looking IDM labels fail (24 vs 96).
   - F2 the cause: errors that persist over time or shrink the motion break the policy; random errors of the same
     per-step size do not (49, 25 vs 94).
   - F3 the measure: within a task, accumulated (10-step) error ranks label sets by success, ρ = −0.86 vs +0.56 for
     per-step R²; the drift a policy tolerates depends on the task (PullCube, Section VIII).
   - F4 the fix: image-anchored labels, 76 / 100 (three seeds), still ahead at 25 and 50 labelled demos.
   - A pre-registered protocol: 23 predictions with outcomes, failures included (Table I).
5. Pointer to `fig_method`.

## II. Related work (0.4 page; every citation checked before writing)

Three short paragraphs, each ending with how we differ.
1. Learning from action-free video with IDMs (e.g. VPT, Baker et al. 2022; the IDM recipe of Morin et al. 2026 that
   we reproduce). Difference: they report label accuracy; we show why per-step accuracy misleads.
2. Noisy demonstrations and label noise in imitation learning. Difference: we control the *structure* of the error at
   matched size, which isolates the cause.
3. State estimation and fusion (Kalman filter, RTS smoother; image-based position estimation). Difference: fusion
   used to build training labels, not to control the robot.

To find and verify: label-noise robustness in behaviour cloning; latent-action methods (as the main alternative to
IDMs); ACT (Zhao et al. 2023); ManiSkill 3.

## III. Setup and notation (0.6 page)

- Task and policy: ManiSkill 3 `PickCube-v1`, Panda, one 128 × 128 RGB camera, ACT, `pd_ee_delta_pos` (action 1.0 =
  10 cm), 12k training steps, 1,000 motion-planning demos: N = 100 labelled (0–99), 900 action-free (100–999).
- Evaluation: CPU simulation, 100 test scenes, success at end; three training seeds; paired exact McNemar tests;
  failure stages (grasp, stable lift, goal reached).
- Pre-registration: each experiment's plan and prediction committed before its run (`experiments/phase3_*.md`).
- Equations:
  - (1) pseudo-label $\hat a_t = f_\theta(o_t, o_{t+1})$, label error $e_t = \hat a_t - a_t$.
  - (2) path implied by the labels $\hat p_t = p_0 + \kappa \sum_{s<t} \hat a_s$, $\kappa$ = 10 cm.
  - (3) label-quality measures: per-step R², slope $\beta$ (least-squares fit of $\hat a$ on $a$), lag-1 error
    autocorrelation $\rho$, $h$-step drift $E_h$ (defined in (4)).

## IV. F1: IDM labels fail despite high per-step accuracy (0.6 page)

- Labelled demos only (no action-free data): 3, 13, 3 (mean 6). IDM trained 3k steps: 0, 0, 0. IDM trained 60k
  steps: 17, 24, 31 (mean 24); the costlier recipe of Morin et al.: 27, 29, 39. True labels on all 1,000: 95, 97, 96.
  (`paired_tests.json` counts; `results/action_free/idm_budget/README.md`)
- The 60k labels look accurate: step R² 0.86–0.89, slope 0.86–0.88 (`error_metrics.json`).
- Failure stage (means of three seeds): the IDM-label policy grasps almost as often as with true labels (97 vs 100)
  and lifts stably in 83 vs 96, but reaches the goal in only 32 vs 97 (`fig_stages`).
- Figure: `fig_success` (b).

## V. F2: Structured errors break the policy, random ones do not (0.9 page)

- Controlled errors added to the true labels (three seeds; `paired_tests.json`):
  random x, y noise at the 3k IDM's size 93, 95, 93 (mean 94); persistent noise (AR(1), ρ = 0.9) 52, 48, 47
  (mean 49); x, y shrunk × 0.7: 25, 23, 26 (mean 25); × 0.4: 1, 1, 0.
- Rescaling the IDM labels to undo the shrinkage makes them worse: 10 vs 24 (p = 0.007, one seed), because it also
  enlarges their persistent errors (`experiments/phase3_idm_rescale.md`).
- Equations:
  - (4) accumulated error $E_h = \kappa \sum_{s=t}^{t+h-1} e_s$.
  - (5) for stationary errors with autocorrelation $r_k$: $\mathrm{Var}(E_h) = \kappa^2 \sigma^2 \big(h + 2\sum_{k=1}^{h-1}(h-k)\,r_k\big)$;
    for independent errors this is $h\sigma^2\kappa^2$, so $E_h$ grows as $\sqrt h$; correlated errors grow faster,
    and a slope $\beta < 1$ adds a systematic term $(1-\beta)\,\kappa \sum \hat a$ that never averages out.
- Check against the data (all from `error_metrics.json`, 10-step drift / 1-step error): random noise 3.15–3.17
  (= √10, as independence predicts); persistent noise 8.5; shrink × 0.7 9.9; raw 60k-IDM labels 8.1–8.4; anchored
  labels 6.0–6.8, with the smallest absolute 10-step drift of all learned labels (0.10–0.11 vs 0.20–0.23 action
  units). Do **not** quote the long-horizon factor (1+ρ)/(1−ρ): it overstates the growth seen at 10 steps.
- Figures: `fig_success` (a), `fig_stages`.

## VI. F3: Within a task, accumulated error predicts success, per-step accuracy does not (0.8 page)

- 33 label sets (synthetic, IDM, anchored), Spearman correlation with success, bootstrap 95% CI
  (`results/action_free/error_metrics/`): per-step R² +0.56 [+0.18, +0.84]; 10-step drift −0.86 [−0.95, −0.68];
  slope +0.84 [+0.62, +0.98]; error autocorrelation −0.77 [−0.93, −0.49]. Correlation peaks at 10–20 steps; ACT
  predicts chunks of 30.
- Caveat stated in the text: shrink × 0.7 and random CNN-level noise have nearly the same 10-step drift (0.155 vs
  0.156) but 25 vs 92.5 success, so drift is not the whole story; slope (systematic shrinkage) matters on its own.
  Exploratory analysis (no written prediction).
- Scope stated in the text: the 33 sets are all PickCube, so the claim is a ranking within one task. The level of
  drift that breaks a policy is task-specific: PullCube's raw IDM labels drift more than PickCube's and still work
  (Section VIII). Do not present a drift threshold as task-independent.
- One demo made concrete: `fig_trajectories` (a) the labels' commanded displacement on one action-free demo,
  (b) cube-to-goal distance at test time (medians: true 1.0, anchored 1.5, shrunk × 0.7 4.3, IDM 4.7 cm).
- Equation (6): the 10-step drift measure as computed (RMSE of $E_{10}$ over all windows and demos).

## VII. F4: Anchoring the labels to the images recovers most of the gap (1.3 pages)

- Method (one paragraph plus equations): a position CNN reads the gripper position from each frame; a Kalman / RTS
  smoother fuses it with the IDM's motion; labels are the smoothed position differences; gripper from the IDM.
  Trained on 80% of the labelled demos, noise variances fitted on the other 20%; no true action of an action-free
  demo is used.
  - (7) motion model $p_{t+1} = p_t + \kappa \hat a_t + w_t$, $w_t \sim \mathcal N(0, Q)$.
  - (8) measurement $y_t = p_t + v_t$, $v_t \sim \mathcal N(0, R)$; $Q, R$ from the calibration demos.
  - (9) labels $\tilde a_t = (\tilde p_{t+1} - \tilde p_t)/\kappa$ from the RTS-smoothed positions $\tilde p$.
- Results (`results/action_free/labeller_idm60k/README.md`, `paired_tests.json`): 64, 86, 78 (mean 76) vs raw IDM
  17, 24, 31 (paired p ≤ 2e-11 at each seed); true labels 95–97. A gap of about 20 to the upper bound remains.
- Label budget (`results/action_free/label_budget/README.md`): means raw / anchored at N = 100: 24 / 76; N = 50:
  10.3 / 57.7; N = 25: 3.3 / 19.3; anchored ahead in 9 of 9 paired runs (p ≤ 0.001 each). Recipe note: IDMs use
  LeakyReLU below N = 100. Labelled demos alone (sessions 42–45, `results/action_free/labelled_only/README.md`):
  N = 50: 0 / 0 / 0, N = 25: 0 / 0 / 1 (N = 100: 3 / 13 / 3); anchored ahead of them in 6 of 6 pairs. The
  labelled-only policies grasp and lift (56–85) but rarely reach the target (0–6): the anchored policy's success
  comes from the action-free demos.
- Figure: `fig_label_budget`.

## VIII. How far the findings hold (0.6 page)

- Table I (`paper/tables/predictions.tex`): 23 predictions, outcomes: held, partly held, not held, reversed,
  inconclusive, not testable, no gap (a rule's reading); none pending.
- Second tasks, reported as attempted: StackCube upper bound 36 (12k) and 15 (30k); PushCube 24, where raw IDM labels
  score higher (49); PullCube (sessions 37–39, RL demos, 50-step episodes, three seeds) is usable: upper bound
  83 / 75 / 77 (mean 78.3), and raw IDM labels come level with it (79 / 82 / 80, mean 80.3; no seed significant;
  step R² x 0.91–0.94, y 0.91–0.94, z 0.97). By the rule fixed beforehand, PullCube tolerates the IDM's errors.
  One seed for StackCube and PushCube, three for PullCube (`results/action_free/pullcube/README.md`).
- PullCube and F3 (exploratory, `results/action_free/error_metrics/README.md`, `pullcube_error_metrics.json`): the
  raw IDM labels drift 0.70–0.83 action units over 10 steps, about three times PickCube's raw IDM labels (0.20–0.23,
  success 17–31), yet reach true-label success; anchoring halves the drift (0.37–0.38) and success barely moves
  (80.3 → 83.3). So a drift level that breaks one task need not break another: F3 ranks label sets within a task.
  Do **not** write that PullCube errors "have few steps to accumulate" or that PullCube is "consistent with F3"; this
  check contradicts it. What does differ (description, not explanation): PullCube's per-step errors are ~4× larger in
  absolute terms (larger RL actions; 40% clipped), and relative to that they grow less over 10 steps (6.4–6.9× vs
  8.1–8.4×), shrink the motion less (slope 0.95 vs 0.87) and persist less (0.3 vs 0.8). Possible reasons for the
  tolerance, stated as untested: short episodes (median 12 steps), commands saturating at ±1, a generous 10 cm target.
  Caveat: true actions from a CPU replay on the Mac; 671–686 of 696 episodes matched per file.
- Anchored labels on PullCube (sessions 40–41; prediction 5, held): 82 / 84 / 84, mean 83.3, against raw IDM 80.3
  and true labels 78.3; no paired difference significant. Anchoring costs nothing where raw labels already work.

## IX. Limitations and conclusion (0.5 page)

- Limitations: simulation only; one task where raw IDM labels leave a gap (PullCube has none); the accumulated-error
  measure ranks label sets within a task, and how much drift a policy tolerates differs between tasks (Section VIII),
  so a task-independent threshold is open; one policy class (ACT) and one action space
  (end-effector position deltas); anchoring needs the gripper visible; a gap of ~20 remains; GPU vs CPU evaluation
  differences (CPU reported throughout).
- Conclusion: within a task, judge pseudo-labels by the error they accumulate over the policy's horizon, not by
  per-step accuracy;
  anchoring labels to what the images show removes most of that error.

## Appendix / supplementary (arXiv only)

Failure-stage tables per seed; label-quality tables; the IDM collapse and its fixes (gradient clipping, LeakyReLU);
GPU vs CPU evaluation gap; full paired-test list; code and data availability.

## Open items before drafting text

- Verify every citation (Section II).
- Choose the title.
- Decide whether `fig_stages` stays in the 8-page version.
