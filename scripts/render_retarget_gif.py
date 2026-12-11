"""Render a Holosoma retarget npz [x,y,z,qw,qx,qy,qz,joints...] as an elf3 GIF.

Usage (local machine, repo root):
    python scripts/render_retarget_gif.py --input <retarget.npz> --output <out.gif>
"""

import argparse
from pathlib import Path

import numpy as np

from render_crawl_ref_gif import build_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--level-base", action="store_true",
                    help="zero out base roll/pitch (keep yaw only), for retarget diagnosis")
    args = ap.parse_args()

    import mujoco
    from PIL import Image

    d = np.load(args.input, allow_pickle=True)
    q = np.asarray(d["qpos"], dtype=float)
    print(f"{args.input}: qpos={q.shape}, keys={list(d.keys())}")

    model = build_model()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE.value)
    cam.distance = 2.6
    cam.azimuth = 200.0
    cam.elevation = -12.0
    torso_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"))

    frames = []
    for k in range(0, len(q), args.every):
        # Holosoma [x,y,z,qw,qx,qy,qz,...] -> MuJoCo [qw,qx,qy,qz,x,y,z,...]
        q_mj = np.zeros(model.nq, dtype=float)
        n = min(7, q.shape[1])
        q_mj[:4] = q[k, 3:7]
        if args.level_base:
            yaw_quat = np.array([q_mj[0], 0.0, 0.0, q_mj[3]])
            nq = np.linalg.norm(yaw_quat)
            q_mj[:4] = yaw_quat / nq if nq > 1e-6 else np.array([1.0, 0, 0, 0])
        q_mj[4:7] = q[k, 0:3]
        if q.shape[1] > 7:
            q_mj[7:7 + q.shape[1] - 7] = q[k, 7:]
        data.qpos[:] = q_mj
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        cam.lookat[:] = data.xpos[torso_bid]
        renderer.update_scene(data, camera=cam)
        frames.append(Image.fromarray(renderer.render()).resize(
            (args.width // 2, args.height // 2), Image.LANCZOS))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=100, loop=0, disposal=2)
    print(f"saved {out} ({len(frames)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
