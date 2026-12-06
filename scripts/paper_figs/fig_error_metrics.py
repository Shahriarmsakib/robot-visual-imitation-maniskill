"""Which label-error measure tracks policy success? (a) Every measure ranked by its rank correlation with success,
with a 95% bootstrap interval; (b) success against the error accumulated over 10 steps, with two label sets of the
same per-step R² highlighted (random vs persistent noise). PickCube only, 33 label sets.
Data: results/action_free/error_metrics/error_metrics.json (exploratory)."""
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from style import C, INK, INK2, GRID, FULL, ROOT, setup, save

setup()
d = json.load(open(ROOT / "results/action_free/error_metrics/error_metrics.json"))
rows = d["sets"]
GRP = {"true": "ok", "random": "ok", "struct": "struct", "idm_under": "idm", "idm": "idm", "fusion": "fusion",
       "fusion_tg": "fusion"}
G4 = {"ok": ("True labels / random noise", C["random"]), "struct": ("Structured noise", C["struct"]),
      "idm": ("Raw IDM", C["idm"]), "fusion": ("Anchored (ours)", C["fusion"])}
HL = {"random xy, R² 0.25": "random noise", "persistent xy (AR 0.9)": "persistent noise"}  # same per-step R² (0.50)
M = [("Per-step R²", "step_r2"), ("Per-step RMSE", "step_rmse"), ("Gripper accuracy", "gripper_acc"),
     ("Error persistence", "err_autocorr"), ("Slope (shrinkage)", "slope"),
     ("5-step error", "drift5_rmse"), ("10-step error", "drift10_rmse"), ("30-step error", "drift30_rmse")]
FOCUS = {"drift10_rmse": C["fusion"], "step_r2": C["idm"]}

fig, (fa, fb) = plt.subplots(1, 2, figsize=(FULL, 2.55), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.55})

# (a) |rho| of each measure with its 95% interval (sign folded: higher = stronger association)
for i, (lab, k) in enumerate(M):
    rho, (lo, hi) = d["all"][k]["rho"], d["all"][k]["ci95"]
    if rho < 0:
        rho, lo, hi = -rho, -hi, -lo
    col = FOCUS.get(k, INK2)
    fa.plot([lo, hi], [i, i], color=col, lw=1.4, solid_capstyle="round")
    fa.scatter([rho], [i], s=34, color=col, edgecolor="white", zorder=3)
    fa.text(1.02, i, f"{rho:.2f}", va="center", fontsize=7, color=col, fontweight="bold" if k in FOCUS else "normal")
fa.set_yticks(range(len(M)), [m[0] for m in M])
for t, (_, k) in zip(fa.get_yticklabels(), M):
    if k in FOCUS:
        t.set_color(FOCUS[k]); t.set_fontweight("bold")
fa.set_xlim(0, 1); fa.set_ylim(-0.6, len(M) - 0.4)
fa.grid(axis="y", visible=False); fa.grid(axis="x", visible=True, color=GRID, lw=0.5)
fa.set_xlabel("|Spearman ρ| with success (95% CI)")
fa.set_title("(a) How closely each label measure tracks success", loc="left")

# (b) success vs 10-step error
for g4, (lab, col) in G4.items():
    r = [x for x in rows if GRP[x["group"]] == g4 and x["name"] not in HL]
    fb.scatter([x["drift10_rmse"] for x in r], [x["success"] for x in r], s=24, color=col, alpha=0.85,
               edgecolor="white", lw=0.5, zorder=3)
for name, lab in HL.items():
    x = next(r for r in rows if r["name"] == name)
    fb.scatter([x["drift10_rmse"]], [x["success"]], s=70, color=G4[GRP[x["group"]]][1], edgecolor=INK, lw=1.0, zorder=5)
    fb.annotate(lab, (x["drift10_rmse"], x["success"]), xytext=(8, 0), textcoords="offset points", va="center",
                fontsize=7, color=INK, fontweight="bold")
rho, ci = d["all"]["drift10_rmse"]["rho"], d["all"]["drift10_rmse"]["ci95"]
fb.text(0.97, 0.80, f"ρ = {rho:+.2f}  [{ci[0]:+.2f}, {ci[1]:+.2f}]", transform=fb.transAxes, ha="right", va="top",
        fontsize=7.5, fontweight="bold", color=INK)
fb.text(0.97, 0.69, "random and persistent noise:\nsame per-step R² (0.50)", transform=fb.transAxes, ha="right",
        va="top", fontsize=6.8, color=INK2)
fb.set_xlim(-0.03, 0.95); fb.set_ylim(-5, 105); fb.set_yticks([0, 25, 50, 75, 100]); fb.grid(axis="x", visible=False)
fb.set_xlabel("10-step error (RMSE, action units)"); fb.set_ylabel("Success (%)")
fb.set_title("(b) Success vs 10-step error", loc="left")

h = [Line2D([], [], ls="", marker="o", ms=5.5, color=c, mec="white", label=l) for l, c in G4.values()]
h.append(Line2D([], [], ls="", marker="o", ms=7, color="white", mec=INK, mew=1.0, label="highlighted example"))
fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.10), handletextpad=0.2, columnspacing=1.4)
save(fig, "fig_error_metrics")
