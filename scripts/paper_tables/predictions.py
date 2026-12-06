"""Prediction tables: every prediction written before its runs (experiments/phase3_*.md) and what happened.

One data source, two outputs:
- paper/tables/predictions.tex: Table I of the paper, the 23 predictions grouped into 13 rows (SUMMARY);
- paper/tables/predictions_full.md: the full record, one row per prediction with its plan file (GROUPS).
Numbers are CPU success at end on 100 test scenes unless stated.
Outcome words: Supported, Partly supported, Not supported, Reversed, Inconclusive, Not testable,
Tolerated (no gap; a prewritten rule's reading).
"""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "tables"

# (study, runs) -> rows of (prediction, bar, observed, outcome, plan file)
GROUPS = [
    (("IDM training", "3 seeds"), [
        ("Trained IDM labels exceed 25 and the ×0.7 shrink",
         "> 25", "27–39 in 5 of 6; level with ×0.7", "Partly supported",
         "phase3_idm_budget.md"),
        ("They stay below true labels at most seeds", "< 90", "24–39 (true labels 95–97)", "Supported",
         "phase3_idm_budget.md"),
        ("A 6× costlier IDM recipe is at least as good", "≥", "27, 29, 39 vs 30, 24, 31", "Inconclusive",
         "phase3_idm_budget.md"),
    ]),
    (("Rescaled labels", "1 seed"), [
        ("Undoing the shrinkage gives ≥ 80, 45–55 or ≈ 30", "≥ 30",
         "10 vs 24 unscaled ($p = 0.007$)", "Not supported", "phase3_idm_rescale.md"),
    ]),
    (("Anchored labels", "3 seeds"), [
        ("Anchored beat raw IDM labels at every seed", "+15", "+47, +62, +47 ($p \\le 2\\times10^{-11}$)", "Supported",
         "phase3_fusion_idm60k.md"),
        ("Better IDM helps inside the labeller", "≥", "mean 76 vs 71; seed 1: 86 vs 87", "Partly supported",
         "phase3_fusion_idm60k.md"),
        ("Anchored labels stay below true labels", "< 90", "64, 86, 78", "Supported", "phase3_fusion_idm60k.md"),
    ]),
    (("Label budget", "N = 25, 50; 3 seeds"), [
        ("Anchored beat raw IDM, every N and seed", "all", "9 of 9 pairs ($p \\le 0.001$)", "Supported",
         "phase3_label_budget.md"),
        ("Raw IDM labels collapse at N = 25", "< 15", "mean 3.3", "Supported", "phase3_label_budget.md"),
        ("Anchored advantage at N = 25 and 50", "≥ 15", "16.0 and 47.3", "Supported", "phase3_label_budget.md"),
    ]),
    (("Labelled demos only", "N = 25, 50; 3 seeds"), [
        ("Labelled demos alone stay low at N = 25 and 50", "≤ 10", "means 0.3 and 0.0", "Supported",
         "phase3_labelled_only.md"),
        ("Anchored beat labelled-only, every N and seed", "+10, +30", "6 of 6; +19.0 and +57.7",
         "Supported", "phase3_labelled_only.md"),
        ("Raw IDM ≥ labelled-only at N = 50", "≥", "10.3 vs 0.0", "Supported",
         "phase3_labelled_only.md"),
        ("At N = 25: inconclusive if both below 10", "< 10", "3.3 vs 0.3", "Inconclusive",
         "phase3_labelled_only.md"),
    ]),
    (("Second task", "1 seed; PullCube 3"), [
        ("StackCube true-label policy is usable (12k steps)", "≥ 70", "36", "Not supported", "phase3_stackcube.md"),
        ("StackCube raw IDM labels fall well below it", "≥ 30", "0; upper bound too low", "Not testable",
         "phase3_stackcube.md"),
        ("StackCube usable with the official 30k steps", "≥ 70", "15", "Not supported", "phase3_stackcube.md"),
        ("PushCube true-label policy is usable", "≥ 70", "24", "Not supported", "phase3_pushcube.md"),
        ("PushCube raw IDM labels fall well below it", "≥ 20", "49 vs 24 ($p = 0.0003$)", "Reversed",
         "phase3_pushcube.md"),
        ("PullCube true-label policy is usable", "≥ 70", "83", "Supported", "phase3_pullcube.md"),
        ("PullCube raw IDM: ≥ 20 below = carries over", "rule", "79 vs 83 ($p = 0.54$)", "Tolerated (no gap)",
         "phase3_pullcube.md"),
        ("PullCube raw IDM within 10 of true (mean)", "< 10", "80.3 vs 78.3", "Supported",
         "phase3_pullcube.md"),
        ("PullCube anchored ≤ 10 below raw IDM (mean)", "≤ 10", "83.3 vs 80.3",
         "Supported", "phase3_pullcube.md"),
    ]),
]
NEGATIVE = {"Not supported", "Reversed"}

# Table I: (study, runs) -> rows of (hypothesis, number of predictions, threshold, observed, outcome)
SUMMARY = [
    (("IDM training", "3 seeds"), [
        ("Well-trained IDM labels exceed 25 and the ×0.7 shrink, but stay below true labels", 2, "> 25; < 90",
         "24–39 (true 95–97); level with ×0.7", "Partly supported"),
        ("A 6× costlier IDM recipe is at least as good", 1, "≥", "27, 29, 39 vs 30, 24, 31", "Inconclusive"),
    ]),
    (("Action rescaling", "1 seed"), [
        ("Undoing the shrinkage raises success (≥ 80, 45–55 or ≈ 30)", 1, "≥ 30", "10 vs 24 ($p = 0.007$)",
         "Not supported"),
    ]),
    (("Position anchoring", "3 seeds"), [
        ("Anchored labels beat raw IDM labels at every seed, but stay below true labels", 2, "+15; < 90",
         "64, 86, 78 vs 17, 24, 31", "Supported"),
        ("A better IDM helps inside the labeller", 1, "≥", "mean 76 vs 71; seed 1: 86 vs 87", "Partly supported"),
    ]),
    (("Label budget", "N = 25, 50; 3 seeds"), [
        ("Anchoring beats raw IDM labels at every N and seed; raw IDM labels collapse at N = 25", 3, "≥ 15; < 15",
         "+16.0 and +47.3 (9 of 9 pairs); raw 3.3", "Supported"),
    ]),
    (("Labelled demos only", "N = 25, 50; 3 seeds"), [
        ("Labelled demos alone stay low, and anchored labels beat them at every N and seed", 2, "≤ 10; +10, +30",
         "means 0.3, 0.0; 6 of 6", "Supported"),
        ("Raw IDM labels at least match labelled demos alone", 2, "≥", "N = 50: 10.3 vs 0.0; N = 25: 3.3 vs 0.3",
         "Supported; N = 25 inconcl."),
    ]),
    (("StackCube", "1 seed"), [
        ("The true-label policy is usable (12k and 30k steps), so raw IDM labels can be compared", 3, "≥ 70",
         "36 and 15", "Not supported"),
    ]),
    (("PushCube", "1 seed"), [
        ("The true-label policy is usable, and raw IDM labels fall well below it", 2, "≥ 70; ≥ 20",
         "24; raw IDM 49 ($p = 0.0003$)", "Not supported"),
    ]),
    (("PullCube", "3 seeds"), [
        ("The true-label policy is usable", 1, "≥ 70", "83; mean 78.3", "Supported"),
        ("Raw IDM labels: ≥ 20 below means the gap carries over, < 10 that it is tolerated", 2, "rule; < 10",
         "79 vs 83 ($p = 0.54$); mean 80.3", "Tolerated (no gap)"),
        ("Anchored labels no more than 10 below raw IDM labels", 1, "≤ 10", "83.3 vs 80.3", "Supported"),
    ]),
]
assert sum(r[1] for _, rs in SUMMARY for r in rs) == sum(len(rs) for _, rs in GROUPS) == 23

TEX_ESC = {">": "$>$", "<": "$<$", "≈": "$\\approx$", "≥": "$\\ge$", "≤": "$\\le$", "×": "$\\times$", "–": "--", "−": "$-$", "%": "\\%"}


def tex(s):
    out = []
    in_math = False
    for ch in s:
        if ch == "$":
            in_math = not in_math
            out.append(ch)
        elif not in_math and ch in TEX_ESC:
            out.append(TEX_ESC[ch])
        else:
            out.append(ch)
    return "".join(out)


def write_tex():
    L = [
        "% Generated by scripts/paper_tables/predictions.py; edit the data there, not here.",
        "% Needs \\usepackage{booktabs,tabularx,xcolor} in the preamble.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Predictions written before their runs and their outcomes. The 23 predictions are grouped by study",
        "(\\#: predictions per row; the full list with thresholds and plan files is in the code repository). Success out of",
        "100 test scenes (CPU, $N = 100$ unless stated); threshold fixed beforehand; paired exact McNemar tests. Outcomes",
        "that went against the prediction in italics. The exploratory label-noise sweep and accumulated-error analysis had",
        "no written prediction and are not listed.}",
        "\\label{tab:predictions}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\renewcommand{\\arraystretch}{1.05}",
        "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{2.1cm} >{\\raggedright\\arraybackslash}X c c "
        ">{\\raggedright\\arraybackslash}p{4.3cm} l@{}}",
        "\\toprule",
        "Study & Hypothesis (written before the runs) & \\# & Threshold & Observed & Outcome \\\\",
        "\\midrule",
    ]
    for gi, ((study, runs), rows) in enumerate(SUMMARY):
        if gi:
            L.append("\\midrule")
        for ri, (hyp, n, thr, obs, outcome) in enumerate(rows):
            # Study name in bold, its seeds / label budget in grey underneath, on the group's first row only.
            first = (f"\\textbf{{{tex(study)}}}\\newline\\textcolor{{black!55}}{{{tex(runs)}}}" if ri == 0 else "")
            o = f"\\textit{{{outcome}}}" if outcome in NEGATIVE else outcome
            L.append(f"{first} & {tex(hyp)} & {n} & {tex(thr)} & {tex(obs)} & {o} \\\\")
    L += ["\\bottomrule", "\\end{tabularx}", "\\end{table*}", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "predictions.tex").write_text("\n".join(L))
    print("wrote", OUT / "predictions.tex")


def plain(s):
    return (s.replace("$p = ", "p = ").replace("$p \\le ", "p ≤ ").replace("2\\times10^{-11}", "2e-11")
            .replace("$\\ge$", "≥").replace("$", ""))


def write_full():
    L = ["# All predictions written before their runs (full record behind Table I)", "",
         "Generated by `scripts/paper_tables/predictions.py`. Success out of 100 test scenes (CPU, N = 100 unless stated);",
         "Bar: threshold fixed beforehand; paired exact McNemar tests. Plan and outcome of each: `experiments/<plan file>`.",
         "", "| Study | Runs | Prediction | Bar | Observed | Outcome | Plan file |", "|---|---|---|---|---|---|---|"]
    for (study, runs), rows in GROUPS:
        for pred, bar, obs, outcome, plan in rows:
            L.append(f"| {study} | {runs} | {pred} | {bar} | {plain(obs)} | {outcome} | `{plan}` |")
    (OUT / "predictions_full.md").write_text("\n".join(L) + "\n")
    print("wrote", OUT / "predictions_full.md")


if __name__ == "__main__":
    write_tex()
    write_full()
