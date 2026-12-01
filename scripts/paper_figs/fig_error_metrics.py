"""Which label-error measure predicts policy success? Per-step R² vs error accumulated over 10 steps, and the rank
correlation as a function of the horizon. Data: results/action_free/error_metrics/error_metrics.json (exploratory)."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import C, INK, INK2, MUTED, FULL, ROOT, setup, save

setup()
d = json.load(open(ROOT / "results/action_free/error_metrics/error_metrics.json"))
G = {  # group: (legend name, colour, marker, filled)
    "true": ("True labels", C["true"], "o", True),
    "random": ("Random noise", C["random"], "o", True),
    "struct": ("Shrinkage / persistent noise", C["struct"], "D", True),
    "idm_under": ("IDM, undertrained", C["other"], "v", True),
    "idm": ("IDM", C["idm"], "^", True),
    "fusion": ("Anchored (ours)", C["fusion"], "s", True),
    "fusion_tg": ("Anchored, true gripper", C["fusion"], "s", False),
}
rows = d["sets"]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.05], "wspace": 0.36})


def scatter(ax, key, xlabel, rho_key, tx, ty, ha):
    for g, (lab, col, m, filled) in G.items():
        r = [x for x in rows if x["group"] == g]
        ax.scatter([x[key] for x in r], [x["success"] for x in r], s=22, marker=m, zorder=3,
                   color=col if filled else "white", edgecolor="white" if filled else col, linewidth=0.6 if filled else 1.1)
    rho, ci = d["all"][rho_key]["rho"], d["all"][rho_key]["ci95"]
    ax.text(tx, ty, f"Spearman ρ = {rho:+.2f}\n95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]", transform=ax.transAxes, ha=ha, va="top",
            fontsize=7.5, color=INK, linespacing=1.3)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-4, 104); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", visible=False)


def note(ax, name, key, text, dx, dy, ha="left"):
    r = next(x for x in rows if x["name"] == name)
    ax.annotate(text, (r[key], r["success"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color=INK2,
                ha=ha, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=2.5))


scatter(axes[0], "step_r2", "Per-step R² of the labels", "step_r2", 0.03, 0.66, "left")
axes[0].set_xlim(-0.05, 1.05)
axes[0].set_ylabel("Success rate (%)")
axes[0].set_title("(a) Per-step accuracy", loc="left")
note(axes[0], "random xy, R² 0.25", "step_r2", "random noise", 0, -14, "center")
note(axes[0], "shrunk ×0.7", "step_r2", "shrunk ×0.7", -10, -10, "right")

scatter(axes[1], "drift10_rmse", "10-step error (RMSE, action units)", "drift10_rmse", 0.97, 0.80, "right")
axes[1].set_xlim(-0.03, 0.95)
axes[1].set_title("(b) Error accumulated over 10 steps", loc="left")
note(axes[1], "random xy, R² 0.25", "drift10_rmse", "random noise", 22, 0)
note(axes[1], "shrunk ×0.7", "drift10_rmse", "shrunk ×0.7", 12, 4)
note(axes[1], "persistent xy (AR 0.9)", "drift10_rmse", "persistent noise", 8, 9)

ax = axes[2]
ks = [1, 2, 5, 10, 20, 30]
for scope, ls, lab in (("all", "-", f"all (n = {len(rows)})"),
                       ("true_gripper_only", (0, (3, 2)), f"true gripper (n = {sum(r['gripper_acc'] == 1 for r in rows)})")):
    r = np.array([-d[scope][f"drift{k}_rmse"]["rho"] for k in ks])
    lo = np.array([-d[scope][f"drift{k}_rmse"]["ci95"][1] for k in ks]); hi = np.array([-d[scope][f"drift{k}_rmse"]["ci95"][0] for k in ks])
    if scope == "all":
        ax.fill_between(ks, lo, hi, color=INK, alpha=0.08, lw=0)
    ax.plot(ks, r, color=INK, lw=1.5, ls=ls, marker="o", ms=3.5, mec="white", mew=0.6, label=lab)
ax.set_xscale("log"); ax.set_xticks(ks, [str(k) for k in ks]); ax.minorticks_off()
ax.set_xlabel("Horizon (steps)")
ax.set_ylabel("|ρ|, error vs success")
ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.axvline(30, color=MUTED, lw=0.6, ls=":")
ax.text(29, 0.04, "ACT chunk", ha="right", fontsize=6.8, color=INK2)
ax.set_title("(c) Correlation vs horizon", loc="left")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), handlelength=2.0, borderaxespad=0.2)

handles = [Line2D([], [], ls="", marker=m, ms=5, color=col if f else "white", markeredgecolor="white" if f else col,
                  markeredgewidth=0.6 if f else 1.1, label=lab) for lab, col, m, f in G.values()]
fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.17), handletextpad=0.2, columnspacing=1.1)
save(fig, "fig_error_metrics")
