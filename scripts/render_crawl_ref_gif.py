#!/usr/bin/env python3
"""把三段 crawl-omni 参考动作（烘焙的 qpos npz）逐帧渲染成 GIF。

用途：直观检查 retarget 出来的参考轨迹本身是什么动作（手膝爬行 / 地面翻滚），
与策略回放对比。纯开环回放 qpos，不跑 ONNX、不做 mj_step 控制。

用法（本机，仓库根）：
    python scripts/render_crawl_ref_gif.py
    python scripts/render_crawl_ref_gif.py --every 10 --out-dir logs/export
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3"
DATA = PKG / "data/mujoco_simulation"
EXPORT = REPO / "logs/export"
MODES = ("stand2crawl", "crawl", "crawl2stand")


def build_model():
    """用 elf3_play.build_model 生成 mjlab 同款 <position> 模型（平地）。"""
    import sys
    sys.path.insert(0, str(DATA))
    sys.path.insert(0, str(PKG / "launch"))
    import elf3_play as ep

    p = ep.TrainParams()
    # 参考动作回放不需要真实 kp/kd，给一组合理值即可（只影响执行器定义，不影响 qpos 渲染）
    p.stiffness = np.array([108.448, 162.672, 176.421, 176.421, 176.421, 54.224,
                            176.421, 33.493, 10.0, 176.421, 176.421, 54.224,
                            176.421, 33.493, 10.0, 54.224, 54.224, 16.747, 54.224,
                            16.747, 16.747, 16.747, 54.224, 54.224, 16.747, 54.224,
                            16.747, 16.747, 16.747], dtype=float)
    p.damping = p.stiffness / 15.7
    p.action_scale = np.ones(29, dtype=float)
    p.default_joint_pos = np.zeros(29, dtype=float)
    p.source = "reference qpos replay"
    return ep.build_model(p, scene="plane", xml_path=DATA / "elf3_prone.xml", effort="derived")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=8, help="每 N 帧取一帧")
    ap.add_argument("--out-dir", default=str(EXPORT))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--dist", type=float, default=2.2)
    ap.add_argument("--azim", type=float, default=200.0)
    ap.add_argument("--elev", type=float, default=-12.0)
    args = ap.parse_args()

    import mujoco
    from PIL import Image

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model()
    data = mujoco.MjData(model)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE.value)
    cam.distance = args.dist
    cam.azimuth = args.azim
    cam.elevation = args.elev
    torso_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"))

    all_frames = []
    for mode in MODES:
        src = EXPORT / f"crawl_omni_{mode}.npz"
        if not src.is_file():
            print(f"[ERR] 缺 {src}")
            return 2
        q = np.asarray(np.load(src, allow_pickle=True)["qpos"], dtype=float)
        frames = []
        for k in range(0, len(q), args.every):
            # npz 存的是 Holosoma 布局 [x,y,z,qw,qx,qy,qz,joints...]，
            # MuJoCo qpos 需要 [qw,qx,qy,qz,x,y,z,joints...]。不换会看到假“侧翻”。
            if q.shape[1] >= 7:
                q_mj = np.concatenate([q[k, 3:7], q[k, 0:3], q[k, 7:]])
            else:
                q_mj = q[k]
            data.qpos[:q.shape[1]] = q_mj
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            # 相机跟随躯干（参考轨迹有水平位移）
            cam.lookat[:] = data.xpos[torso_bid]
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()).resize(
                (args.width // 2, args.height // 2), Image.LANCZOS))
        out = out_dir / f"ref_{mode}.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:],
                       duration=100, loop=0, disposal=2)
        print(f"[OK] {mode}: {len(q)} 帧 -> {len(frames)} GIF 帧  {out}")
        all_frames.extend(frames)

    out_all = out_dir / "ref_crawl_omni_all.gif"
    all_frames[0].save(out_all, save_all=True, append_images=all_frames[1:],
                       duration=100, loop=0, disposal=2)
    print(f"[OK] 三段拼接: {len(all_frames)} 帧  {out_all}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
