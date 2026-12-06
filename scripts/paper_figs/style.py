"""Shared look for every paper figure: one colour per condition (fixed across figures), Arial, IEEE column widths.

Palette (indigo / copper / teal / ochre / ink, chosen 2026-12-02) checked for colour-vision deficiency (OKLab,
Machado 2009): every pair of the five condition colours stays >= 10 apart (x100) under protan, deutan and tritan
simulation and >= 19 apart for normal vision; grey-print lightness 15 / 31 / 46 / 53 / 70.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
COL = 3.5      # IEEE single column, inches
FULL = 7.16    # IEEE double column

INK, INK2, MUTED, GRID = "#1f1f1d", "#55544f", "#8a8981", "#ebeae6"
C = {
    "true": "#262626",      # true labels (upper bound): near-black ink
    "fusion": "#3b4ba8",    # position-anchored labels (ours): indigo
    "idm": "#b5683e",       # raw IDM pseudo-labels: burnt copper (toned)
    "random": "#3d9c8c",    # unstructured (i.i.d.) noise: muted teal
    "struct": "#d1b259",    # structured errors (shrinkage, persistent noise): ochre (toned)
    "other": "#c9c8c1",     # reference conditions shown with an axis label (labelled only, undertrained IDM)
}


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 8,
        "axes.labelweight": "bold",
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.labelpad": 2.0, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,  # tight label gaps (chosen 2026-12-05)
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def counts():
    """Per-condition stage counts (CPU failure analysis, 100 scenes) from the paired-test output."""
    return json.load(open(ROOT / "results/action_free/noise_sweep/paired_tests.json"))["counts"]


def bigger():
    """Larger text for full-width figures with many panels (fig_success, fig_trajectories)."""
    mpl.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 8.5})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    print("wrote", OUT / f"{name}.pdf")
