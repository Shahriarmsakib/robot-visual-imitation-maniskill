"""IDM pseudo-labelling sweep: train an inverse dynamics model on N labelled PickCube demos, label the 900
action-free demos, and measure label accuracy against their (hidden) true actions.

Usage:
    python scripts/idm_sweep.py [--ns 5 10 25 50 100] [--seeds 0 1 2] [--steps 3000]

Writes results/action_free/idm/{metrics.csv, summary.json, splits/*.json} and pseudo-labels to
data/action_free/pseudo_labels/idm_N{n}_seed{s}.npz (one (T, 4) array per action-free episode).

Scale calibration (--calibrate-holdout K): a second IDM, same settings, is trained on N - K of the N labelled demos
and predicts the K held out. Per x/y/z axis, the least-squares slope of its predictions on the true actions of the
held-out demos measures how much the IDM shrinks that axis. The main IDM's labels divided by these slopes (gripper
unchanged, clipped to [-1, 1]) are saved as <name>_cal_N{n}_seed{s}.npz. Only labelled demos are used to fit the
slopes; the action-free demos' true actions are used only to report label quality, as for the raw labels.
(Tested on the Mac at N = 100: the held-out IDM shrinks x more than the main IDM, so this overcorrects;
results/action_free/idm_calibration_mac/README.md.)

Variance matching (--rescale-varmatch): an IDM trained with squared error predicts the conditional mean of the action,
whose errors are uncorrelated with its predictions, so var(pred) = slope * var(true). Per x/y/z axis the slope is
estimated as var(labels on the action-free demos) / var(true actions of the N labelled demos used to train the IDM),
assuming both sets of demos come from the same expert. The labels divided by it (gripper unchanged, clipped to
[-1, 1]) are saved as <name>_vm_N{n}_seed{s}.npz. No true action of an action-free demo is used.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import numpy as np

    from src.action_free.data import ACTION_FREE_POOL, DEFAULT_H5, LABELLED_POOL, load_episodes, save_split
    from src.action_free.idm import label_quality, train_idm
    from src.utils import select_device, sha256_file

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--h5", default=DEFAULT_H5)
    p.add_argument("--ns", type=int, nargs="+", default=[5, 10, 25, 50, 100])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--offsets", type=int, nargs="+", default=[0, 1],
                   help="IDM frame window relative to t, chosen on the labelled-pool validation split")
    p.add_argument("--arch", default="small", choices=["small", "impala"],
                   help="impala = Morin et al.'s IDM recipe (see src/action_free/idm.py)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--schedule", default="constant", choices=["constant", "warmup_linear"])
    p.add_argument("--loss", default="mse", choices=["mse", "smoothl1"])
    p.add_argument("--act", default="relu", choices=["relu", "leaky"], help="small-IDM activation (default: relu)")
    p.add_argument("--grad-clip", type=float, default=None, help="clip the IDM's gradient norm (default: none)")
    p.add_argument("--res", type=int, default=None, help="IMPALA IDM input size (default: frame size)")
    p.add_argument("--name", default="idm", help="pseudo-label file prefix: <name>_N{n}_seed{s}.npz")
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", type=Path, default=Path("results/action_free/idm"))
    p.add_argument("--pseudo-dir", type=Path, default=Path("data/action_free/pseudo_labels"))
    p.add_argument("--max-action-free", type=int, default=None, help="limit the action-free pool (for tests)")
    p.add_argument("--calibrate-holdout", type=int, default=0,
                   help="K > 0: fit per-axis scale on K held-out labelled demos and also save rescaled labels")
    p.add_argument("--rescale-varmatch", action="store_true",
                   help="also save labels rescaled per axis by variance matching (<name>_vm_N{n}_seed{s}.npz)")
    args = p.parse_args()

    device = select_device(args.device)
    free_ids = list(ACTION_FREE_POOL)[: args.max_action_free]
    t0 = time.time()
    labelled_pool = load_episodes(args.h5, LABELLED_POOL)
    free = load_episodes(args.h5, free_ids)
    true_free = np.concatenate([free[i][1] for i in free_ids])
    print(f"device {device} | labelled pool {len(labelled_pool)} demos | action-free pool {len(free)} demos, "
          f"{len(true_free)} transitions | loaded in {time.time() - t0:.0f}s")

    args.out.mkdir(parents=True, exist_ok=True)
    args.pseudo_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in args.ns:
        for seed in args.seeds:
            ids = save_split(args.out / "splits" / f"N{n}_seed{seed}.json", n, seed)
            t1 = time.time()
            model, info = train_idm([labelled_pool[i] for i in ids], device, steps=args.steps, seed=seed,
                                    offsets=tuple(args.offsets), arch=args.arch, batch=args.batch, lr=args.lr,
                                    schedule=args.schedule, loss=args.loss, log_every=args.log_every,
                                    res=args.res, grad_clip=args.grad_clip, act=args.act)
            train_s = time.time() - t1
            preds = {i: model.predict(free[i][0], tuple(args.offsets)) for i in free_ids}
            q = label_quality(np.concatenate([preds[i] for i in free_ids]), true_free)
            np.savez_compressed(args.pseudo_dir / f"{args.name}_N{n}_seed{seed}.npz", **{f"traj_{i}": preds[i] for i in free_ids})
            row = {"n_labelled": n, "seed": seed, **info, "train_seconds": round(train_s, 1), **q}
            if args.calibrate_holdout:
                row.update(calibrate(args, n, seed, ids, labelled_pool, free_ids, preds, true_free, device))
            if args.rescale_varmatch:
                row.update(varmatch(args, n, seed, ids, labelled_pool, free_ids, preds, true_free))
            rows.append(row)
            print(f"N={n:3d} seed={seed}: xyz R2 x {q['x_r2']:.3f} y {q['y_r2']:.3f} z {q['z_r2']:.3f} | xyz MAE "
                  f"{q['xyz_mae']:.4f} (zero-action {q['xyz_zero_baseline_mae']:.4f}) | gripper acc "
                  f"{q['gripper_acc']:.3f} (majority {q['gripper_majority_baseline_acc']:.3f}) | {train_s:.0f}s")

    with open(args.out / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"h5": args.h5, "h5_sha256": sha256_file(args.h5), "device": str(device), "steps": args.steps,
               "offsets": args.offsets, "arch": args.arch, "batch": args.batch, "lr": args.lr,
               "schedule": args.schedule, "loss": args.loss, "res": args.res, "name": args.name,
               "labelled_pool": [LABELLED_POOL.start, LABELLED_POOL.stop - 1],
               "action_free_pool": [free_ids[0], free_ids[-1]], "action_free_transitions": int(len(true_free)),
               "by_n": {}}
    for n in args.ns:
        sub = [r for r in rows if r["n_labelled"] == n]
        summary["by_n"][str(n)] = {k: {"mean": float(np.mean([r[k] for r in sub])), "std": float(np.std([r[k] for r in sub])),
                                       "n_seeds": len(sub)}
                                   for k in ("x_r2", "y_r2", "z_r2", "xyz_mae", "gripper_acc")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {args.out / 'metrics.csv'}, {args.out / 'summary.json'}; total {time.time() - t0:.0f}s")


def calibrate(args, n, seed, ids, labelled_pool, free_ids, preds, true_free, device):
    import numpy as np

    from src.action_free.idm import label_quality, train_idm

    k = args.calibrate_holdout
    assert 0 < k < n, "--calibrate-holdout must be between 0 and N"
    order = np.random.default_rng(seed + 12345).permutation(len(ids))
    held = sorted(int(ids[j]) for j in order[:k])
    fit = sorted(int(ids[j]) for j in order[k:])
    t1 = time.time()
    model, info = train_idm([labelled_pool[i] for i in fit], device, steps=args.steps, seed=seed,
                            offsets=tuple(args.offsets), arch=args.arch, batch=args.batch, lr=args.lr,
                            schedule=args.schedule, loss=args.loss, log_every=args.log_every, res=args.res,
                            grad_clip=args.grad_clip, act=args.act)
    cal_s = time.time() - t1
    P = np.concatenate([model.predict(labelled_pool[i][0], tuple(args.offsets)) for i in held]).astype(np.float64)
    T = np.concatenate([labelled_pool[i][1] for i in held]).astype(np.float64)
    slope = np.array([np.polyfit(T[:, d], P[:, d], 1)[0] for d in range(3)])
    held_q = label_quality(P.astype(np.float32), T.astype(np.float32))
    if not np.all((slope > 0.3) & (slope < 1.5)):
        (args.out / f"calibration_N{n}_seed{seed}.json").write_text(json.dumps(
            {"n_labelled": n, "seed": seed, "holdout_ids": held, "slope_xyz": slope.round(4).tolist(),
             "error": "slope outside (0.3, 1.5): calibration IDM did not train; no calibrated labels written"}) + "\n")
        raise SystemExit(f"calibration slope {slope.round(3).tolist()} outside (0.3, 1.5); refusing to rescale")
    cal = {}
    clipped = 0
    for i in free_ids:
        c = preds[i].astype(np.float64).copy()
        c[:, :3] = c[:, :3] / slope
        clipped += int((np.abs(c[:, :3]) > 1).sum())
        cal[i] = np.clip(c, -1, 1).astype(preds[i].dtype)
    q = label_quality(np.concatenate([cal[i] for i in free_ids]), true_free)
    np.savez_compressed(args.pseudo_dir / f"{args.name}_cal_N{n}_seed{seed}.npz", **{f"traj_{i}": cal[i] for i in free_ids})
    record = {"n_labelled": n, "seed": seed, "holdout": k, "holdout_ids": held, "fit_ids": fit,
              "holdout_transitions": int(len(T)), "slope_xyz": slope.round(4).tolist(),
              "scale_applied_xyz": (1 / slope).round(4).tolist(), "clipped_values": clipped,
              "calibration_idm_final_loss": info.get("final_loss"), "calibration_idm_seconds": round(cal_s, 1),
              "holdout_quality": held_q, "calibrated_label_quality": q}
    (args.out / f"calibration_N{n}_seed{seed}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"calibration: slope x {slope[0]:.3f} y {slope[1]:.3f} z {slope[2]:.3f} on {k} held-out demos | "
          f"calibrated xyz R2 x {q['x_r2']:.3f} y {q['y_r2']:.3f} z {q['z_r2']:.3f} | clipped {clipped} | {cal_s:.0f}s")
    return {f"cal_slope_{a}": round(float(v), 4) for a, v in zip("xyz", slope)} | \
           {f"cal_{a}_r2": q[f"{a}_r2"] for a in "xyz"}


def varmatch(args, n, seed, ids, labelled_pool, free_ids, preds, true_free):
    """Rescale the labels per x/y/z axis by var(labels) / var(true labelled actions); see the module docstring."""
    import numpy as np

    from src.action_free.idm import label_quality

    P = np.concatenate([preds[i] for i in free_ids])[:, :3].astype(np.float64)
    T = np.concatenate([labelled_pool[i][1] for i in ids])[:, :3].astype(np.float64)
    slope = P.var(0) / T.var(0)
    if not np.all((slope > 0.3) & (slope < 1.5)):
        (args.out / f"varmatch_N{n}_seed{seed}.json").write_text(json.dumps(
            {"n_labelled": n, "seed": seed, "slope_estimate_xyz": slope.round(4).tolist(),
             "error": "estimate outside (0.3, 1.5): IDM did not train; no rescaled labels written"}) + "\n")
        raise SystemExit(f"variance-matching estimate {slope.round(3).tolist()} outside (0.3, 1.5); refusing to rescale")
    out, clipped = {}, 0
    for i in free_ids:
        c = preds[i].astype(np.float64).copy()
        c[:, :3] = c[:, :3] / slope
        clipped += int((np.abs(c[:, :3]) > 1).sum())
        out[i] = np.clip(c, -1, 1).astype(preds[i].dtype)
    q = label_quality(np.concatenate([out[i] for i in free_ids]), true_free)
    Q = np.concatenate([out[i] for i in free_ids])[:, :3].astype(np.float64)
    Tf = true_free[:, :3].astype(np.float64)
    fit = lambda a, d: float(np.polyfit(Tf[:, d], a[:, d], 1)[0])
    true_slope = [round(fit(P, d), 4) for d in range(3)]          # evaluation only
    after = [round(fit(Q, d), 4) for d in range(3)]               # evaluation only
    np.savez_compressed(args.pseudo_dir / f"{args.name}_vm_N{n}_seed{seed}.npz", **{f"traj_{i}": out[i] for i in free_ids})
    record = {"n_labelled": n, "seed": seed, "labelled_transitions": int(len(T)), "free_transitions": int(len(P)),
              "slope_estimate_xyz": slope.round(4).tolist(), "scale_applied_xyz": (1 / slope).round(4).tolist(),
              "clipped_values": clipped,
              "evaluation_only": {"true_slope_raw_xyz": true_slope, "true_slope_rescaled_xyz": after,
                                  "rescaled_label_quality": q}}
    (args.out / f"varmatch_N{n}_seed{seed}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"varmatch: slope estimate x {slope[0]:.3f} y {slope[1]:.3f} z {slope[2]:.3f} (true {true_slope}) | "
          f"rescaled slope {after} | xyz R2 x {q['x_r2']:.3f} y {q['y_r2']:.3f} z {q['z_r2']:.3f} | clipped {clipped}")
    return {f"vm_slope_est_{a}": round(float(v), 4) for a, v in zip("xyz", slope)} | \
           {f"vm_{a}_r2": q[f"{a}_r2"] for a in "xyz"}


if __name__ == "__main__":
    main()
