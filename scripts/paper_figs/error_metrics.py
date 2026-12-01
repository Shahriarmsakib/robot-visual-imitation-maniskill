"""Which property of the action labels predicts policy success? (exploratory; PickCube, N = 100)

For every label set a policy was trained on (the exact file used on Kaggle, or a bit-identical CPU rebuild), compute
error metrics against the true actions of the 900 action-free demos, and rank-correlate each with CPU success at end
(mean over the training seeds that used that same label file). Labels are local only (data/, runs/, not committed);
the output JSON is committed.

    python scripts/paper_figs/error_metrics.py --rebuilt <dir with noise_xyz_cnnlevel.npz, noise_xyz_shrink_ar045.npz>
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.action_free.data import ACTION_FREE_POOL, DEFAULT_H5  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rebuilt", type=Path, required=True)
ap.add_argument("--out", type=Path, default=ROOT / "results/action_free/error_metrics/error_metrics.json")
args = ap.parse_args()
PL, KG, RB = ROOT / "data/action_free/pseudo_labels", ROOT / "runs", args.rebuilt
# (name, group, label file or None for true labels, policy keys in paired_tests.json trained on exactly that file)
SETS = [
    ("true", "true", None, ["U1000", "U1s1", "U1s2"]),
    ("random xy, R² 0.25", "random", PL / "noise_xy025.npz", ["XY25", "XY25s1", "XY25s2"]),
    ("random xy, R² 0.5", "random", PL / "noise_xy050.npz", ["XY50"]),
    ("random z + gripper flips", "random", PL / "noise_zg_idm.npz", ["ZG"]),
    ("random xyz, CNN level", "random", RB / "noise_xyz_cnnlevel.npz", ["XYZ", "XYZs1"]),
    ("persistent xy (AR 0.9)", "struct", PL / "noise_xy025_ar09.npz", ["AR09", "AR09s1", "AR09s2"]),
    ("shrunk ×0.7", "struct", PL / "noise_xy_shrink07.npz", ["SH07", "SH07s1", "SH07s2"]),
    ("shrunk ×0.4", "struct", PL / "noise_xy_shrink04.npz", ["SH04", "SH04s1", "SH04s2"]),
    ("mild shrink + AR 0.45", "struct", RB / "noise_xyz_shrink_ar045.npz", ["SAR", "SARs1"]),
    ("IDM 3k, seed 0", "idm_under", PL / "idm_N100_seed0.npz", ["B100"]),
    ("IDM 3k, seed 1", "idm_under", PL / "idm_N100_seed1.npz", ["B100s1"]),
    ("IDM 3k, seed 2", "idm_under", PL / "idm_N100_seed2.npz", ["B100s2"]),
    ("IDM 60k const, seed 0", "idm", KG / "kaggle_idm19/labels/noise_idm60k.npz", ["I60"]),
    ("IDM 60k const, seed 1", "idm", KG / "kaggle_idm20/labels/noise_idm60k.npz", ["I60s1"]),
    ("IDM 60k, seed 0", "idm", KG / "kaggle_s25/labels/noise_idm60k_wl.npz", ["I60WLs0"]),
    ("IDM 60k, seed 1", "idm", KG / "kaggle_idm22/labels/noise_idm60k_wl.npz", ["I60WLs1"]),
    ("IDM 60k, seed 2", "idm", KG / "kaggle_idm21/labels/noise_idm60k_wl.npz", ["I60WLs2"]),
    ("IDM 60k rescaled, seed 1", "idm", KG / "kaggle_idm22/labels/noise_idm60k_wl_vm.npz", ["I60VMs1"]),
    ("IDM Morin, seed 0", "idm", KG / "kaggle_idm19/labels/noise_idm_morin.npz", ["IMO"]),
    ("IDM Morin, seed 1", "idm", KG / "kaggle_idm20/labels/noise_idm_morin.npz", ["IMOs1"]),
    ("IDM Morin, seed 2", "idm", KG / "kaggle_idm21/labels/noise_idm_morin.npz", ["IMOs2"]),
    ("anchored, seed 0", "fusion", KG / "kaggle_s25/labels/noise_fusion_i60.npz", ["FI60s0"]),
    ("anchored, seed 1", "fusion", KG / "kaggle_s23/labels/noise_fusion_i60.npz", ["FI60s1"]),
    ("anchored, seed 2", "fusion", KG / "kaggle_s24/labels/noise_fusion_i60.npz", ["FI60s2"]),
    ("anchored, finger gripper, seed 0", "fusion", KG / "kaggle_noise6/labels/noise_fusion_gripw.npz", ["FGW"]),
    ("anchored, finger gripper, seed 1", "fusion", KG / "kaggle_s23/labels/noise_fusion_gripw.npz", ["FGWs1"]),
    ("anchored, finger gripper, seed 2", "fusion", KG / "kaggle_s24/labels/noise_fusion_gripw.npz", ["FGWs2"]),
    ("anchored, true gripper (build 6)", "fusion_tg", KG / "kaggle_noise6/labels/noise_fusion_truegrip.npz", ["FTG"]),
    ("anchored, true gripper (build 8)", "fusion_tg", KG / "kaggle_noise8/labels/noise_fusion_truegrip_s8.npz", ["FTG8"]),
    ("anchored, true gripper, seed 1", "fusion_tg", KG / "kaggle_seed10/labels/noise_fusion_truegrip.npz", ["FTGs1"]),
    ("anchored, true gripper, seed 2", "fusion_tg", KG / "kaggle_seed17r/labels/noise_fusion_truegrip.npz", ["FTGs2"]),
    ("anchored, errors shuffled", "fusion_tg", KG / "kaggle_noise8/labels/noise_fusion_errshuf.npz", ["ESH"]),
    ("positions read back, true gripper", "fusion_tg", KG / "kaggle_noise7/labels/noise_posrec_truegrip.npz", ["PREC"]),
]
KS = [1, 2, 5, 10, 20, 30]
counts = json.load(open(ROOT / "results/action_free/noise_sweep/paired_tests.json"))["counts"]
with h5py.File(DEFAULT_H5, "r") as f:
    true = {f"traj_{i}": f[f"traj_{i}"]["actions"][:].astype(np.float64) for i in ACTION_FREE_POOL}
keys = list(true)
T = np.concatenate([true[k] for k in keys])
tvar = T[:, :3].var(0)


def metrics(lab):
    P = np.concatenate([lab[k] for k in keys]).astype(np.float64)
    E = P[:, :3] - T[:, :3]
    m = {"step_r2": float(np.mean(1 - (E ** 2).mean(0) / tvar)),
         "step_rmse": float(np.sqrt((E ** 2).mean())),
         "slope": float(np.mean([np.polyfit(T[:, d], P[:, d], 1)[0] for d in range(3)])),
         "bias_abs": float(np.abs(E.mean(0)).mean())}
    a = np.concatenate([lab[k][:-1, :3] - true[k][:-1, :3] for k in keys]); b = np.concatenate([lab[k][1:, :3] - true[k][1:, :3] for k in keys])
    m["err_autocorr"] = float(np.mean([np.corrcoef(a[:, d], b[:, d])[0, 1] if a[:, d].std() > 0 else 0.0 for d in range(3)]))
    for h in KS:  # displacement over h steps: sum of actions in a sliding window, vs the true one
        St, Sp = [], []
        for k in keys:
            t, p = true[k][:, :3], lab[k][:, :3].astype(np.float64)
            if len(t) < h: continue
            ct, cp = np.cumsum(np.vstack([np.zeros(3), t]), 0), np.cumsum(np.vstack([np.zeros(3), p]), 0)
            St.append(ct[h:] - ct[:-h]); Sp.append(cp[h:] - cp[:-h])
        St, Sp = np.concatenate(St), np.concatenate(Sp)
        m[f"disp{h}_r2"] = float(np.mean(1 - ((Sp - St) ** 2).mean(0) / St.var(0)))
        m[f"drift{h}_rmse"] = float(np.sqrt(((Sp - St) ** 2).mean()))
    g = (P[:, 3] > 0) == (T[:, 3] > 0)
    m["gripper_acc"] = float(g.mean())
    return m


perfect = {"step_r2": 1.0, "step_rmse": 0.0, "slope": 1.0, "bias_abs": 0.0, "err_autocorr": 0.0, "gripper_acc": 1.0,
           **{f"disp{h}_r2": 1.0 for h in KS}, **{f"drift{h}_rmse": 0.0 for h in KS}}
rows = []
for name, group, path, pk in SETS:
    m = perfect if path is None else metrics(np.load(path))
    succ = [counts[k]["final_success"] for k in pk]
    rows.append({"name": name, "group": group, "file": None if path is None else str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name),
                 "policy_keys": pk, "success_each": succ, "success": float(np.mean(succ)), **{k: round(v, 4) for k, v in m.items()}})
    print(f"{name:36s} succ {np.mean(succ):5.1f}  R2 {m['step_r2']:.2f}  slope {m['slope']:.2f}  ac {m['err_autocorr']:.2f}  "
          f"d30 {m['disp30_r2']:.2f}  grip {m['gripper_acc']:.3f}")

MET = ["step_r2", "step_rmse", "slope", "err_autocorr", "gripper_acc"] + [f"disp{h}_r2" for h in KS] + [f"drift{h}_rmse" for h in KS]
rng = np.random.default_rng(0)


def corr(sub):
    s = np.array([r["success"] for r in sub]); out = {}
    for m in MET:
        x = np.array([r[m] for r in sub])
        if np.ptp(x) == 0: continue
        rho = spearmanr(x, s).statistic
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(sub), len(sub))
            if np.ptp(x[i]) > 0 and np.ptp(s[i]) > 0: bs.append(spearmanr(x[i], s[i]).statistic)
        out[m] = {"rho": round(float(rho), 3), "ci95": [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])]}
    return out


res = {"note": "Exploratory. One point per label file; success = CPU success at end (100 scenes), mean over the training "
               "seeds that used that file. Spearman rank correlation; 95% CI from 2,000 bootstrap resamples of the label "
               "sets. Label sets are not independent (shared demos, related recipes).",
       "sets": rows, "all": corr(rows), "true_gripper_only": corr([r for r in rows if r["gripper_acc"] == 1.0])}
args.out.write_text(json.dumps(res, indent=1) + "\n")
for scope in ("all", "true_gripper_only"):
    n = len(rows) if scope == "all" else sum(r["gripper_acc"] == 1.0 for r in rows)
    print(f"\n{scope} (n = {n})")
    for m in [m for m in MET if m in res[scope]]:
        print(f"  {m:14s} rho {res[scope][m]['rho']:+.2f}  CI {res[scope][m]['ci95']}")
