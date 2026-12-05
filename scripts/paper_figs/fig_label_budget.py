"""Label budget: CPU success at end (100 scenes) vs number of labelled demos N, three training seeds per point.

Line = mean, dots = seeds; the gap label at each N is the mean paired advantage of anchored over raw IDM labels.
Grey: the N labelled demos alone, no action-free demos (experiments/phase3_labelled_only.md; N = 100: arm A).
Below N = 100 both IDMs use LeakyReLU (ReLU at N = 100); see results/action_free/label_budget/README.md.
"""
import numpy as np
import matplotlib.pyplot as plt
from style import C, INK, INK2, COL, setup, counts, save

setup()
k = counts()
S = "final_success"
NS = [25, 50, 100]
KEYS = {
    "idm": {25: ("N25lI", "N25lIs1", "N25lIs2"), 50: ("N50lI", "N50lIs1", "N50lIs2"),
            100: ("I60WLs0", "I60WLs1", "I60WLs2")},
    "fusion": {25: ("N25lF", "N25lFs1", "N25lFs2"), 50: ("N50lF", "N50lFs1", "N50lFs2"),
               100: ("FI60s0", "FI60s1", "FI60s2")},
    "lab": {25: ("N25L", "N25Ls1", "N25Ls2"), 50: ("N50L", "N50Ls1", "N50Ls2"), 100: ("A100", "A100s1", "A100s2")},
}
U = np.mean([k[x][S] for x in ("U1000", "U1s1", "U1s2")])
vals = {c: {n: np.array([k[x][S] for x in KEYS[c][n]]) for n in NS} for c in KEYS}
x = np.log2(NS)

fig, ax = plt.subplots(figsize=(COL, 2.35))
ax.axhline(U, color=C["true"], lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(x[0] - 0.12, U + 1.5, f"True labels, 1000 demos ({U:.0f})", ha="left", va="bottom", fontsize=7, color=INK2)

off = {"idm": 0.05, "fusion": -0.05, "lab": 0.0}
for c, lab in (("fusion", "Anchored labels (ours)"), ("idm", "Raw IDM labels"), ("lab", "Labelled demos only")):
    m = np.array([vals[c][n].mean() for n in NS])
    edge = INK2 if c == "lab" else "white"  # the light reference grey needs a dark edge to read on white
    ax.plot(x, m, color=C["other"] if c == "lab" else C[c], lw=1.6, marker="o", ms=4.2, mec=edge, mew=0.8,
            zorder=2 if c == "lab" else 4, label=lab)
    if c == "lab":
        continue  # seeds overlap at the floor (0-13); the mean line carries it
    for xi, n in zip(x, NS):
        ax.scatter(np.full(3, xi + off[c]), vals[c][n], s=8, color="white", edgecolor=C[c], linewidth=0.7,
                   zorder=3)

for xi, n in zip(x, NS):
    hi, lo = vals["fusion"][n].mean(), vals["idm"][n].mean()
    ax.annotate("", xy=(xi + 0.2, lo), xytext=(xi + 0.2, hi),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.6, shrinkA=1, shrinkB=1))
    ax.text(xi + 0.25, (hi + lo) / 2, f"+{hi - lo:.0f}", ha="left", va="center", fontsize=7, color=INK,
            fontweight="bold")

ax.set_xticks(x, [str(n) for n in NS])
ax.set_xlim(x[0] - 0.25, x[-1] + 0.55)
ax.set_ylim(-4, 105)  # room for the labelled-only points at 0
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("Labelled demos (N)")
ax.set_ylabel("Success rate (%)")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), handlelength=1.6, borderaxespad=0.2)
save(fig, "fig_label_budget")
