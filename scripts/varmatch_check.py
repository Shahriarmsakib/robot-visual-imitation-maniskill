"""Check variance-matching rescaling on saved IDM label files (labels only, no policy).

For each label file: the per-axis slope estimate var(labels on the 900 action-free demos) / var(true actions of the
100 labelled demos 0-99), the true slope of labels on the action-free demos' true actions (evaluation only), and the
slope and step R2 after dividing by the estimate. Same rescaling as `idm_sweep.py --rescale-varmatch` (N = 100).

Usage: PYTHONPATH=. python scripts/varmatch_check.py name=path.npz ... [--out file.json]
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.action_free.data import ACTION_FREE_POOL, DEFAULT_H5  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("labels", nargs="+", help="name=path.npz")
ap.add_argument("--out", type=Path)
args = ap.parse_args()
keys = [f"traj_{i}" for i in ACTION_FREE_POOL]
with h5py.File(DEFAULT_H5, "r") as f:
    T_lab = np.concatenate([f[f"traj_{i}"]["actions"][:, :3] for i in range(100)]).astype(np.float64)
    T = np.concatenate([f[k]["actions"][:, :3] for k in keys]).astype(np.float64)
r2 = lambda p, t: 1 - ((p - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)
slope = lambda p: [float(np.polyfit(T[:, d], p[:, d], 1)[0]) for d in range(3)]
out = {}
for name, path in (a.split("=", 1) for a in args.labels):
    lab = np.load(path)
    P = np.concatenate([lab[k][:, :3] for k in keys]).astype(np.float64)
    if P.std(0).min() < 1e-6:
        out[name] = {"error": "constant labels (collapsed IDM)"}; print(f"{name}: collapsed, skipped"); continue
    b = P.var(0) / T_lab.var(0)
    Q = np.clip(P / b, -1, 1)
    out[name] = {"slope_estimate": b.round(3).tolist(), "true_slope_raw": np.round(slope(P), 3).tolist(),
                 "true_slope_rescaled": np.round(slope(Q), 3).tolist(),
                 "step_r2_raw": r2(P, T).round(3).tolist(), "step_r2_rescaled": r2(Q, T).round(3).tolist()}
    print(name, json.dumps(out[name]))
if args.out:
    args.out.write_text(json.dumps(out, indent=1) + "\n")
