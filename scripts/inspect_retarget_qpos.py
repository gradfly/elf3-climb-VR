"""Print base pose / joint summary of retarget npz files for coordinate debugging."""

import sys
from pathlib import Path

import numpy as np


def show(path: str) -> None:
    d = np.load(path, allow_pickle=True)
    print("===", path)
    print("keys:", list(d.keys()))
    for key in ("qpos", "root_translation", "body_pos_w", "body_quat_w", "joint_pos"):
        if key not in d:
            continue
        a = np.asarray(d[key])
        print(f"  {key}: shape={a.shape} dtype={a.dtype}")
        if key == "qpos" and a.ndim == 2:
            q = a[0, :7] if a.shape[1] >= 7 else a[0]
            print("    qpos[0,:7] (wxyz,xyz):", np.round(q, 4))
            print("    base z range:", round(float(a[:, 2].min()), 3), round(float(a[:, 2].max()), 3))
        elif key == "body_quat_w" and a.ndim >= 2:
            print("    body_quat_w[0,0]:", np.round(a[0, 0], 4))
        elif key == "body_pos_w" and a.ndim >= 2:
            print("    body_pos_w[0,0]:", np.round(a[0, 0], 4))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        show(p)
