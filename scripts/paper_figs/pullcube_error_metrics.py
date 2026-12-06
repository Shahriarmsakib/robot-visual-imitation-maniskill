"""Does the PickCube label-error measure carry over to PullCube? (exploratory, 2026-12-05; no new training)

Computes the error_metrics.py label-quality measures (per-step R², slope, lag-1 error autocorrelation, h-step drift)
for the six PullCube label sets that policies were trained on (raw 60k-IDM labels, seeds 0-2; anchored labels,
seeds 0-2; Kaggle output in runs/kaggle_s37..s41/labels/, local).

True actions: the Kaggle kernels did not keep their converted demos, so they are rebuilt on the Mac by replaying the
same 1,000 RL demos on physx_cpu without images, then clipping to [-1, 1] as scripts/clip_actions.py does:

    source scripts/env_macos.sh
    mkdir -p <dir> && cp data/demos/PullCube-v1/rl/trajectory.none.pd_ee_delta_pos.physx_cuda.{h5,json} <dir>/
    (rename both to trajectory.h5 / trajectory.json)
    python -m mani_skill.trajectory.replay_trajectory --traj-path <dir>/trajectory.h5 --use-first-env-state \
        -c pd_ee_delta_pos -o none --save-traj -b physx_cpu --count 1000
    python scripts/paper_figs/pullcube_error_metrics.py --replay <dir>/trajectory.none.pd_ee_delta_pos.physx_cpu.h5

The Mac replay keeps 797 demos, Kaggle's kept 796, so the episode numbers differ by a few. Each label file's episodes
are matched to the replayed ones by an order-preserving alignment (same length, smallest label-vs-action error);
episodes that cannot be matched are left out and counted in the output.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KS = [1, 2, 5, 10, 20, 30]
SETS = [  # (name, group, label file, CPU success at end of the policy trained on it)
    ("raw IDM, seed 0", "idm", "runs/kaggle_s37/labels/noise_pl_idm60k_wl.npz", 79),
    ("raw IDM, seed 1", "idm", "runs/kaggle_s38/labels/noise_pl_idm60k_wl.npz", 82),
    ("raw IDM, seed 2", "idm", "runs/kaggle_s39/labels/noise_pl_idm60k_wl.npz", 80),
    ("anchored, seed 0", "fusion", "runs/kaggle_s40/labels/noise_pl_fusion_i60_s0.npz", 82),
    ("anchored, seed 1", "fusion", "runs/kaggle_s40/labels/noise_pl_fusion_i60_s1.npz", 84),
    ("anchored, seed 2", "fusion", "runs/kaggle_s41/labels/noise_pl_fusion_i60_s2.npz", 84),
]

ap = argparse.ArgumentParser()
ap.add_argument("--replay", type=Path, required=True, help="CPU replay of the PullCube RL demos (see docstring)")
ap.add_argument("--out", type=Path, default=ROOT / "results/action_free/error_metrics/pullcube_error_metrics.json")
args = ap.parse_args()

with h5py.File(args.replay, "r") as f:
    true = [np.clip(f[f"traj_{i}"]["actions"][:].astype(np.float64), -1, 1) for i in range(len(f.keys()))]


def align(lab, first=80, gap=0.05):
    """Order-preserving match of label episodes (traj_100..) to replayed episodes; returns {label id: replay id}."""
    ids = sorted(int(k[5:]) for k in lab.files)
    L = [lab[f"traj_{i}"].astype(np.float64) for i in ids]
    J = list(range(first, len(true)))
    n, m = len(L), len(J)
    D = np.full((n + 1, m + 1), np.inf); D[0, :] = 0; D[:, 0] = np.arange(n + 1) * gap
    B = np.zeros((n + 1, m + 1), np.int8)
    for a in range(1, n + 1):
        x = L[a - 1]
        for b in range(1, m + 1):
            y = true[J[b - 1]]
            c = np.mean((x[:, :3] - y[:, :3]) ** 2) if len(x) == len(y) else np.inf
            o = (D[a - 1, b - 1] + c, D[a - 1, b] + gap, D[a, b - 1] + gap * 0.2)
            k = int(np.argmin(o)); D[a, b] = o[k]; B[a, b] = k
    a, b, P = n, int(np.argmin(D[n])), {}
    while a > 0 and b > 0:
        k = B[a, b]
        if k == 0: P[ids[a - 1]] = J[b - 1]; a -= 1; b -= 1
        elif k == 1: a -= 1
        else: b -= 1
    return P


def metrics(lab, P):
    keys = sorted(P)
    t = {k: true[P[k]] for k in keys}; p = {k: lab[f"traj_{k}"].astype(np.float64) for k in keys}
    T = np.concatenate([t[k] for k in keys]); L = np.concatenate([p[k] for k in keys])
    E = L[:, :3] - T[:, :3]; tvar = T[:, :3].var(0)
    m = {"matched": len(keys), "episodes": len(lab.files),
         "r2_xyz": [round(float(v), 4) for v in 1 - (E ** 2).mean(0) / tvar],
         "step_r2": float(np.mean(1 - (E ** 2).mean(0) / tvar)), "step_rmse": float(np.sqrt((E ** 2).mean())),
         "slope": float(np.mean([np.polyfit(T[:, d], L[:, d], 1)[0] for d in range(3)])),
         "bias_abs": float(np.abs(E.mean(0)).mean())}
    a = np.concatenate([p[k][:-1, :3] - t[k][:-1, :3] for k in keys]); b = np.concatenate([p[k][1:, :3] - t[k][1:, :3] for k in keys])
    m["err_autocorr"] = float(np.mean([np.corrcoef(a[:, d], b[:, d])[0, 1] for d in range(3)]))
    for h in KS:  # as error_metrics.py: displacement summed over h steps, labels vs true actions
        St, Sp = [], []
        for k in keys:
            if len(t[k]) < h: continue
            ct = np.cumsum(np.vstack([np.zeros(3), t[k][:, :3]]), 0); cp = np.cumsum(np.vstack([np.zeros(3), p[k][:, :3]]), 0)
            St.append(ct[h:] - ct[:-h]); Sp.append(cp[h:] - cp[:-h])
        if not St: continue
        St, Sp = np.concatenate(St), np.concatenate(Sp)
        m[f"disp{h}_r2"] = float(np.mean(1 - ((Sp - St) ** 2).mean(0) / St.var(0)))
        m[f"drift{h}_rmse"] = float(np.sqrt(((Sp - St) ** 2).mean()))
        m[f"windows{h}"] = int(len(St))
    m["gripper_acc"] = float(((L[:, 3] > 0) == (T[:, 3] > 0)).mean())
    return m


lens = np.array([len(a) for a in true])
rows = []
for name, group, path, succ in SETS:
    lab = np.load(ROOT / path)
    m = metrics(lab, align(lab))
    rows.append({"name": name, "group": group, "file": path, "success": succ, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}})
    print(f"{name:18s} succ {succ}  matched {m['matched']}/{m['episodes']}  R2 {m['r2_xyz']}  slope {m['slope']:.2f}  "
          f"ac {m['err_autocorr']:.2f}  drift10 {m['drift10_rmse']:.3f}")
res = {"note": "Exploratory, post hoc. PullCube-v1 label sets vs true actions rebuilt by a CPU replay of the RL demos "
               "on the Mac (actions clipped to [-1, 1]); label episodes matched to replayed ones by an order-preserving "
               "alignment, unmatched episodes left out. Success = CPU success at end of the policy trained on that file "
               "(100 scenes, one training seed per file). Same measures as error_metrics.json (PickCube).",
       "replay": {"episodes_kept": int(len(true)), "length_median": float(np.median(lens)),
                  "share_at_least_10_steps": round(float(np.mean(lens >= 10)), 3)},
       "sets": rows}
args.out.write_text(json.dumps(res, indent=1) + "\n")
print("wrote", args.out)
