"""Keep only some cameras in a converted demo file (e.g. drop StackCube-v1's hand camera).

The policy is given the cameras in src.evaluation.envs.POLICY_CAMERAS; the training loader reads every camera in the
file, so the file must hold exactly those. Everything else (actions, states, other observations) is copied unchanged
with its storage settings. Writes <file>.tmp, checks it, then replaces <file>.

Usage: python scripts/keep_cameras.py <converted.h5> --keep base_camera
"""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("h5", type=Path)
ap.add_argument("--keep", nargs="+", required=True)
args = ap.parse_args()
keep = set(args.keep)
tmp = args.h5.with_name(args.h5.name + ".tmp")


def copy_group(src, dst):
    for name, obj in src.items():
        if src.name.endswith(("sensor_data", "sensor_param")) and name not in keep:
            continue
        if isinstance(obj, h5py.Group):
            copy_group(obj, dst.create_group(name))
        else:
            src.copy(obj, dst, name=name)
    for k, v in src.attrs.items():
        dst.attrs[k] = v


with h5py.File(args.h5, "r") as f, h5py.File(tmp, "w") as g:
    copy_group(f, g)
    dropped = sorted({n for k in f for n in f[k]["obs/sensor_data"]} - keep)
    missing = keep - set(f[next(iter(f))]["obs/sensor_data"])
    assert not missing, f"cameras not in the file: {missing}"
    for k in f:  # check every episode: same actions, same kept images, only kept cameras left
        assert set(g[k]["obs/sensor_data"]) == keep, k
        assert np.array_equal(f[k]["actions"][:], g[k]["actions"][:]), k
    for k in list(f)[:: max(1, len(f) // 20)]:
        for cam in keep:
            assert np.array_equal(f[k][f"obs/sensor_data/{cam}/rgb"][:], g[k][f"obs/sensor_data/{cam}/rgb"][:]), k
    n = len(f)
os.replace(tmp, args.h5)
print(f"{args.h5}: {n} episodes, kept {sorted(keep)}, dropped {dropped}, now {args.h5.stat().st_size / 1e9:.2f} GB")
