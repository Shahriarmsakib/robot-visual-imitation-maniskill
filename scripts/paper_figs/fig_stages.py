"""Where each label type fails: stage counts (CPU, 100 scenes, N = 100), mean of three seeds, band = seed range."""
import numpy as np
import matplotlib.pyplot as plt
from style import C, INK, INK2, COL, setup, counts, save

setup()
k = counts()
stages = [("ever_grasped", "Grasped"), ("stable_lift", "Lifted\nstably"), ("reached_target", "Reached\ngoal"),
          ("final_success", "Success\nat end")]
rows = [
    ("True labels", ("U1000", "U1s1", "U1s2"), C["true"], "o"),
    ("Anchored (ours)", ("FI60s0", "FI60s1", "FI60s2"), C["fusion"], "s"),
    ("Shrunk ×0.7", ("SH07", "SH07s1", "SH07s2"), C["struct"], "D"),
    ("IDM labels", ("I60WLs0", "I60WLs1", "I60WLs2"), C["idm"], "^"),
]
fig, ax = plt.subplots(figsize=(COL, 2.35))
x = np.arange(len(stages))
ends = []
for lab, keys, col, m in rows:
    v = np.array([[k[r][s] for s, _ in stages] for r in keys], float)
    ax.fill_between(x, v.min(0), v.max(0), color=col, alpha=0.13, lw=0)
    ax.plot(x, v.mean(0), color=col, lw=1.6, marker=m, ms=3.8, mec="white", mew=0.7, zorder=3)
    ends.append([v.mean(0)[-1], lab, col])
# direct labels at the right end, nudged apart so they never overlap
ends.sort(key=lambda e: e[0])
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 9)
for y, lab, col in ends:
    ax.text(x[-1] + 0.12, y, lab, va="center", ha="left", fontsize=7.5, color=INK)
ax.set_xticks(x, [s[1] for s in stages])
ax.tick_params(axis="x", length=0, pad=5)
ax.set_xlim(-0.15, x[-1] + 1.15)
ax.set_ylim(0, 105)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Episodes (%)")
ax.spines["bottom"].set_bounds(0, x[-1])
save(fig, "fig_stages")
