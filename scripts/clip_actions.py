"""Clip every episode's actions in a ManiSkill trajectory file to [-1, 1], in place.

ManiSkill's RL demos store the policy's raw outputs, which can exceed the normalised action range; the
pd_ee_delta_pos controller clips them before execution, so the clipped values are the commands actually executed.
"""
import argparse

import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("h5")
a = p.parse_args()
n = changed = 0
with h5py.File(a.h5, "r+") as f:
    for k in f:
        if not k.startswith("traj_"):
            continue
        act = f[k]["actions"][:]
        clipped = np.clip(act, -1.0, 1.0)
        n += act.size
        changed += int((clipped != act).sum())
        f[k]["actions"][...] = clipped
print(f"clip_actions: {changed} of {n} action values clipped to [-1, 1] ({100 * changed / max(n, 1):.1f}%)")
