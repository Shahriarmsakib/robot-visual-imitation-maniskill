"""Main result: CPU success at end (100 scenes) at N = 100, three training seeds; bar = mean, dots = seeds."""
import numpy as np
import matplotlib.pyplot as plt
from style import C, INK, INK2, MUTED, FULL, setup, counts, save

setup()
k = counts()
S = "final_success"
U = [k[x][S] for x in ("U1000", "U1s1", "U1s2")]
panels = [
    ("(a) Controlled label errors", [
        ("True\nlabels", ("U1000", "U1s1", "U1s2"), C["true"]),
        ("Random\nnoise", ("XY25", "XY25s1", "XY25s2"), C["random"]),
        ("Persistent\nnoise", ("AR09", "AR09s1", "AR09s2"), C["struct"]),
        ("Shrunk\n×0.7", ("SH07", "SH07s1", "SH07s2"), C["struct"]),
        ("Shrunk\n×0.4", ("SH04", "SH04s1", "SH04s2"), C["struct"]),
    ]),
    ("(b) Learned labels", [
        ("Labelled\ndemos only", ("A100", "A100s1", "A100s2"), C["other"]),
        ("Under-\ntrained IDM", ("B100", "B100s1", "B100s2"), C["other"]),
        ("IDM\nlabels", ("I60WLs0", "I60WLs1", "I60WLs2"), C["idm"]),
        ("Anchored\n(ours)", ("FI60s0", "FI60s1", "FI60s2"), C["fusion"]),
    ]),
]
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw={"width_ratios": [5, 4.2], "wspace": 0.08},
                         sharey=True)
rng = np.random.default_rng(0)
for ax, (title, bars) in zip(axes, panels):
    for i, (lab, keys, col) in enumerate(bars):
        v = np.array([k[x][S] for x in keys])
        ax.bar(i, v.mean(), width=0.62, color=col, edgecolor="white", linewidth=0)
        ax.scatter(i + np.array([-0.13, 0, 0.13]), v, s=9, color="white", edgecolor=INK, linewidth=0.6, zorder=3)
        ax.text(i, max(v.max(), v.mean()) + 2.5, f"{v.mean():.0f}", ha="center", va="bottom", fontsize=8,
                color=INK, fontweight="bold")
    ax.axhline(np.mean(U), color=C["true"], lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_title(title, loc="left", color=INK, pad=6)
    ax.set_xlim(-0.6, len(bars) - 0.4)
axes[1].text(len(panels[1][1]) - 0.42, np.mean(U) + 1.5, f"true labels {np.mean(U):.0f}", ha="right", va="bottom",
             fontsize=7, color=INK2)
axes[0].set_ylim(0, 110)
axes[0].set_yticks([0, 25, 50, 75, 100])
axes[0].set_ylabel("Success rate (%)")
axes[1].tick_params(axis="y", length=0)
save(fig, "fig_success")
