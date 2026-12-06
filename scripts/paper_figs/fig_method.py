"""Page-1 overview: (a) demonstrations, (b) two ways to label the action-free demos, (c) why they differ: the gripper
path implied by the labels on one action-free demo, (d) policy success.

Everything shown is real: camera frames from the converted demos; in (c) the cumulative commanded displacement
(x, y; seen from above) of the seed-0 raw IDM and anchored labels the policies were trained on (Kaggle output,
runs/kaggle_s25/labels/, the same files as fig_trajectories) on demo traj_478, the demo fig_trajectories picks by its
median raw-IDM end-point error. The position dots come from a Mac run of the same labeller code
(data/action_free/pseudo_labels/labeller_idm60k/idm60k/pos_cnn.npz): the Kaggle kernel did not save the CNN's positions;
(d) mean CPU success over three seeds from paired_tests.json. Run from the repo root (needs the local h5 and labels).
"""
import sys

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from style import C, INK, INK2, MUTED, GRID, FULL, ROOT, setup, counts, save

sys.path.insert(0, str(ROOT))
from src.action_free.data import DEFAULT_H5  # noqa: E402

setup()
CM = 10.0  # pd_ee_delta_pos: action 1.0 commands 0.1 m
DEMO, LABELLED = "traj_478", "traj_7"
LAB = ROOT / "data/action_free/pseudo_labels/labeller_idm60k/idm60k"

with h5py.File(ROOT / DEFAULT_H5, "r") as f:
    true = f[DEMO]["actions"][:, :3].astype(float)
    rgb_free = f[DEMO]["obs"]["sensor_data"]["base_camera"]["rgb"][:]
    rgb_lab = f[LABELLED]["obs"]["sensor_data"]["base_camera"]["rgb"][:]
KG = ROOT / "runs/kaggle_s25/labels"
lab = {"idm": np.load(KG / "noise_idm60k_wl.npz")[DEMO][:, :3].astype(float),
       "fusion": np.load(KG / "noise_fusion_i60.npz")[DEMO][:, :3].astype(float),
       "pos_cnn": np.load(LAB / "pos_cnn.npz")[DEMO][:, :3].astype(float)}
path = lambda a: CM * np.vstack([np.zeros(3), np.cumsum(a, 0)])
P = {"true": path(true), **{k: path(v) for k, v in lab.items()}}
off = {k: float(np.linalg.norm(P[k][-1, :2] - P["true"][-1, :2])) for k in ("idm", "fusion")}  # top view (x, y)
print(f"{DEMO}: end-point error in x-y, IDM {off['idm']:.1f} cm, anchored {off['fusion']:.1f} cm")

k = counts()
S = "final_success"
mean = lambda keys: np.mean([k[x][S] for x in keys])
succ = [("True labels", mean(("U1000", "U1s1", "U1s2")), C["true"]),
        ("Anchored (ours)", mean(("FI60s0", "FI60s1", "FI60s2")), C["fusion"]),
        ("Raw IDM", mean(("I60WLs0", "I60WLs1", "I60WLs2")), C["idm"])]

W, H = FULL, 2.45
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, W); bg.set_ylim(0, H)


def title(x, s):
    bg.text(x, H - 0.1, s, fontweight="bold", va="top", ha="left", fontsize=8, color=INK)


def box(x, y, w, h, text, col, sub=None):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=col + "1a", ec=col,
                                lw=0.8))
    bg.text(x + w / 2, y + h / 2 + (0.07 if sub else 0), text, ha="center", va="center", fontsize=7.5,
            fontweight="bold", color=INK)
    if sub:
        bg.text(x + w / 2, y + h / 2 - 0.1, sub, ha="center", va="center", fontsize=6.5, color=INK2)


def arrow(p, q, col=INK2, ls="-", lw=0.8, rad=0.0):
    bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=col, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def strip(x, y, frames, idx, size=0.42, gap=0.03):
    for j, t in enumerate(idx):
        ax = fig.add_axes([(x + j * (size + gap)) / W, y / H, size / W, size / H])
        ax.imshow(frames[t]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(MUTED); s.set_linewidth(0.5)


# (a) demonstrations
title(0.02, "(a) Demonstrations")
T_lab, T_free = len(rgb_lab) - 1, len(rgb_free) - 1
strip(0.04, 1.4, rgb_lab, [0, T_lab // 2, T_lab])
bg.text(0.04, 1.3, "100 labelled demos", fontsize=7.5, fontweight="bold", va="center", color=INK)
bg.text(0.04, 1.16, "frames + actions", fontsize=7, va="center", color=INK2)
strip(0.04, 0.46, rgb_free, [0, T_free // 2, T_free])
bg.text(0.04, 0.34, "900 action-free demos", fontsize=7.5, fontweight="bold", va="center", color=INK)
bg.text(0.04, 0.2, "frames only", fontsize=7, va="center", color=INK2)

# (b) two ways to label
x0 = 1.62
title(x0, "(b) Labelling the action-free demos")
box(x0, 1.5, 0.98, 0.46, "IDM", C["idm"], "action from 3 frames")
box(x0, 0.5, 0.98, 0.46, "Position CNN", C["fusion"], "gripper in each frame")
box(x0 + 1.14, 0.5, 0.8, 0.46, "Smoother", C["fusion"], "Kalman / RTS")
arrow((x0 + 0.98, 0.73), (x0 + 1.14, 0.73), C["fusion"])
arrow((x0 + 0.75, 1.5), (x0 + 1.5, 0.96), INK2, ls=(0, (2, 1.5)), rad=0.15)
bg.text(x0 + 1.25, 1.26, "motion", fontsize=6.5, color=INK2, ha="left", va="center", style="italic")
# feeds into (c)
arrow((x0 + 0.98, 1.73), (4.02, 1.73), C["idm"], lw=1.0)
bg.text(3.3, 1.8, "raw labels", fontsize=7, color=C["idm"], fontweight="bold", ha="center", va="bottom")
arrow((x0 + 1.94, 0.73), (4.02, 0.73), C["fusion"], lw=1.0)
bg.text(3.8, 0.8, "anchored", fontsize=7, color=C["fusion"], fontweight="bold", ha="center", va="bottom")

# (c) drift: path implied by the labels, seen from above (x-y)
title(4.12, "(c) Gripper path the labels imply")
ax = fig.add_axes([4.42 / W, 0.36 / H, 1.42 / W, 1.68 / H])
xi, yi = 0, 1
ax.plot(P["pos_cnn"][::3, xi], P["pos_cnn"][::3, yi], ls="none", marker="o", ms=2.4, mfc="white",
        mec=C["fusion"], mew=0.6, zorder=2)
ax.plot(P["true"][:, xi], P["true"][:, yi], color=C["true"], lw=1.6, zorder=4)
ax.plot(P["idm"][:, xi], P["idm"][:, yi], color=C["idm"], lw=1.4, zorder=3)
ax.plot(P["fusion"][:, xi], P["fusion"][:, yi], color=C["fusion"], lw=1.4, zorder=3)
for key, col in (("true", C["true"]), ("idm", C["idm"]), ("fusion", C["fusion"])):
    ax.plot(*P[key][-1, [xi, yi]], marker="o", ms=3.8, color=col, mec="white", mew=0.6, zorder=5)
ax.plot(0, 0, marker="s", ms=3.5, color=INK2, zorder=5)
ax.annotate("start", (0, 0), xytext=(5, -3), textcoords="offset points", fontsize=6.5, color=INK2, va="top")
ix, iy = P["idm"][-1, [xi, yi]]
ax.annotate(f"IDM\n{off['idm']:.0f} cm off", (ix, iy), xytext=(-11, 0), textcoords="offset points", fontsize=7,
            color=C["idm"], fontweight="bold", ha="right", va="center")
fx, fy = P["fusion"][-1, [xi, yi]]
ax.annotate(f"anchored\n{off['fusion']:.0f} cm off", (fx, fy), xytext=(-2, -12), textcoords="offset points",
            fontsize=7, color=C["fusion"], fontweight="bold", ha="left", va="top")
tx, ty = P["true"][-1, [xi, yi]]
ax.annotate("true", (tx, ty), xytext=(0, 5), textcoords="offset points", fontsize=7, color=C["true"],
            fontweight="bold", ha="center", va="bottom")
q = P["pos_cnn"][66, [xi, yi]]
ax.annotate("position read\nfrom each frame", q, xytext=(q[0] + 4, q[1] - 13), fontsize=6.5, color=INK2,
            va="top", ha="left", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
ax.set_xlim(-8, 27); ax.set_ylim(-8, 36)
ax.set_xticks([0, 10, 20]); ax.set_yticks([0, 10, 20, 30])
ax.set_xlabel("x (cm)", labelpad=1); ax.set_ylabel("y (cm)", labelpad=1)
ax.grid(axis="both", visible=True); ax.set_aspect("equal")
ax.tick_params(labelsize=6.5)

# (d) policy success
x1 = 6.12
title(x1, "(d) Policy success")
bw = 0.88
for j, (name, v, col) in enumerate(succ):
    y = 1.62 - j * 0.5
    bg.text(x1, y + 0.14, name, fontsize=7, color=INK, va="bottom")
    bg.add_patch(plt.Rectangle((x1, y - 0.06), bw, 0.13, fc=GRID, ec="none"))
    bg.add_patch(plt.Rectangle((x1, y - 0.06), bw * v / 100, 0.13, fc=col, ec="none"))
    bg.text(x1 + bw * v / 100 + 0.03, y, f"{v:.0f}", fontsize=7.5, fontweight="bold", color=INK, va="center")
bg.text(x1, 0.2, "% of 100 test scenes,\nmean of 3 seeds (ACT)", fontsize=6.5, color=INK2, va="bottom")

save(fig, "fig_method")
