"""(a) What the labels command on one action-free demo: cumulative commanded gripper displacement from true, raw IDM
and anchored labels (seed 0, the label files the policies trained on). Demo chosen by a fixed rule: the one whose
raw-IDM end-point error is the median over the 900 demos (not picked by eye). (b) What the policies do: cube-to-goal
distance over the episode, median and interquartile range over 300 test episodes (3 seeds x 100 scenes).

Needs the local label files (runs/kaggle_s25/labels/); writes the demo id and its errors to stdout.
"""
import sys
import h5py
import numpy as np
import matplotlib.pyplot as plt
from style import C, INK, INK2, MUTED, FULL, ROOT, setup, bigger, save

sys.path.insert(0, str(ROOT))
from src.action_free.data import ACTION_FREE_POOL, DEFAULT_H5  # noqa: E402

setup()
bigger()
CM = 10.0  # pd_ee_delta_pos: action 1.0 commands 0.1 m = 10 cm (ManiSkill Panda, normalised action)
idm = np.load(ROOT / "runs/kaggle_s25/labels/noise_idm60k_wl.npz")
fus = np.load(ROOT / "runs/kaggle_s25/labels/noise_fusion_i60.npz")
with h5py.File(DEFAULT_H5, "r") as f:
    true = {f"traj_{i}": f[f"traj_{i}"]["actions"][:].astype(np.float64) for i in ACTION_FREE_POOL}
endpoint = lambda lab, k: np.linalg.norm(CM * (lab[k][:, :3].sum(0) - true[k][:, :3].sum(0)))
e_idm = {k: endpoint(idm, k) for k in true}
order = sorted(e_idm, key=e_idm.get)
demo = order[len(order) // 2]
print(f"demo {demo}: end-point error IDM {e_idm[demo]:.2f} cm, anchored {endpoint(fus, demo):.2f} cm; "
      f"median over 900: IDM {np.median(list(e_idm.values())):.2f} cm, anchored {np.median([endpoint(fus, k) for k in true]):.2f} cm")

fig = plt.figure(figsize=(FULL, 2.55))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.55], wspace=0.42)
series = [("True", true, C["true"], "-"), ("IDM", idm, C["idm"], "-"), ("Anchored", fus, C["fusion"], "-")]
for j, axis in enumerate("xyz"):
    ax = fig.add_subplot(gs[0, j])
    for lab, src, col, ls in series:
        y = CM * np.concatenate([[0], np.cumsum(src[demo][:, j].astype(np.float64))])
        ax.plot(y, color=col, lw=1.5 if lab != "True" else 1.8, ls=ls, zorder=3 if lab == "True" else 2)
    ax.set_title(f"{axis}", loc="center", fontsize=9)
    ax.set_xlabel("Step")
    ax.grid(axis="x", visible=False)
    if j == 0:
        ax.set_ylabel("Commanded displacement (cm)")
        ax.text(-0.42, 1.12, "(a) Labels on one action-free demo", transform=ax.transAxes, fontweight="bold", fontsize=9)
    if j == 0:
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color=col, lw=1.6, label=lab)
                           for lab, _, col, _ in series], loc="upper left", handlelength=1.0, handletextpad=0.4, borderaxespad=0.2, fontsize=7.5, labelspacing=0.3)

ax = fig.add_subplot(gs[0, 3])
M = ROOT / "results/action_free"
runs = [
    ("True labels", C["true"], [M / "upper_N1000/failure_analysis/metrics/timeseries_upper_N1000.npz",
                                M / "noise_sweep/failure_analysis/metrics/timeseries_seed1_upper.npz",
                                M / "noise_sweep/failure_analysis/metrics/timeseries_seed2_upper.npz"]),
    ("Anchored (ours)", C["fusion"], [M / f"noise_sweep/failure_analysis/metrics/timeseries_seed{s}_fusion_i60.npz" for s in range(3)]),
    ("Shrunk ×0.7", C["struct"], [M / "noise_sweep/failure_analysis/metrics/timeseries_noise_xy_shrink07_N100.npz",
                                  M / "noise_sweep/failure_analysis/metrics/timeseries_seed1_xy_shrink07.npz",
                                  M / "noise_sweep/failure_analysis/metrics/timeseries_seed2_xy_shrink07.npz"]),
    ("IDM labels", C["idm"], [M / f"idm_budget/failure_analysis/metrics/timeseries_seed{s}_idm60k_wl.npz" for s in range(3)]),
]
for lab, col, files in runs:
    d = 100 * np.concatenate([np.load(f)["obj_to_goal"] for f in files])  # cm, (300, 100)
    t = np.arange(d.shape[1])
    q1, med, q3 = np.percentile(d, [25, 50, 75], axis=0)
    ax.fill_between(t, q1, q3, color=col, alpha=0.13, lw=0)
    ax.plot(t, med, color=col, lw=1.6)
    print(f"{lab}: median cube-to-goal at step 99: {med[-1]:.2f} cm")
ax.axhline(2.5, color=MUTED, lw=0.7, ls=(0, (3, 2)))
ax.text(3, 2.6, "goal tolerance", fontsize=8, color=INK2, va="bottom")
ax.set_yscale("log"); ax.set_ylim(0.5, 40)
ax.set_yticks([0.5, 1, 2.5, 5, 10, 20], ["0.5", "1", "2.5", "5", "10", "20"]); ax.minorticks_off()
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
ax.legend([plt.Line2D([], [], color=c, lw=1.6) for _, c, _ in runs], ["True", "Anchored", "Shrunk ×0.7", "IDM"], loc="lower left",
          handlelength=1.2, borderaxespad=0.2, fontsize=7.5, labelspacing=0.3)
ax.set_xlabel("Step")
ax.set_ylabel("Cube-to-goal distance (cm)")
ax.grid(axis="x", visible=False)
ax.set_title("(b) Policies at test time", loc="left", x=-0.25)
save(fig, "fig_trajectories")
