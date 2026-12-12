#!/usr/bin/env python3
"""armcrawl 过渡段 ONNX 策略的本机 MuJoCo 闭环验证（纯 mujoco + onnxruntime，不需要 mjlab）。

    python scripts/verify_armcrawl_onnx.py --onnx logs/export/armcrawl_prone2stand.onnx --key prone2stand
    python scripts/verify_armcrawl_onnx.py --onnx logs/export/armcrawl_stand2prone.onnx --key stand2prone
    python scripts/verify_armcrawl_onnx.py ... --open-loop     # 零残差对照（纯参考跟踪）
    python scripts/verify_armcrawl_onnx.py ... --render        # 额外导出 GIF/关键帧拼图

复现的训练侧语义（2026-12-12 在训练机用 mjlab env 逐项对拍确认，误差 <1e-7）：
  * 模型：elf3_robot_only.xml + 平地 + 29 个 <position kp kv>（kp/kd 取 ONNX metadata）
  * 碰撞：**全部** `*_collision` geom 与地面碰撞、无自碰撞（contype=0/conaffinity=1/
    condim=3/priority=1/friction=0.6）—— 2026-12-11 修过的第二个根因，漏了会直接塌穿地面
  * 出生：pos=(0,0,z_ref[0]) + quat_ref[0] + q_ref[0]（xy 强制 0，与 _set_init_pose 一致；
    quat 是 2026-12-11 修过的第一个根因）
  * 控制 50 Hz（每帧 10 个 mj_step，timestep 0.002）
  * 观测 134 维（顺序按 metadata observation_names）：
      base_lin_vel(3)=R^T·qvel[0:3]   base_ang_vel(3)=qvel[3:6]（free joint 已是机体系）
      projected_gravity(3)=R^T·[0,0,-1]
      joint_pos(31)=qpos[7:38] − default，default = [q_ref[0](29), 0, 0]（**不是** metadata 的
        default_joint_pos —— 那个字段是 robot_cfg 常量，训练时 entity default 已被
        _set_init_pose 覆盖成参考首帧，用错会整体偏 2 rad）
      joint_vel(31)=qvel[6:37]        actions(29)=上一步策略原始输出（截幅前）
      traj_joint_err(29)=qpos[7:36] − q_ref[frame]
      traj_height_err(1)=root_z − z_ref[frame]
      traj_xy_err(2)=(root_xy − 0) − (ref_xy[frame] − ref_xy[0])
      traj_progress(2)=[sin(πp), cos(πp)]，p = frame/(T−1)
  * 动作：raw = clip(a, ±clip_rad/scale)；q_target = q_ref[frame] + scale·raw
    clip_rad 腿/腰/臂：prone2stand 0.40/0.20/0.40、stand2prone 0.30/0.15/0.30
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
XML = (REPO / "sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/data"
       / "mujoco_simulation/elf3_robot_only.xml")
REF_TABLE = REPO / "train/assets/ref_tables/armcrawl_ref_v1.npz"
OUT = REPO / "logs/export"

LEG_JOINTS = (
    "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint", "l_knee_y_joint",
    "l_ankle_y_joint", "l_ankle_x_joint",
    "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint", "r_knee_y_joint",
    "r_ankle_y_joint", "r_ankle_x_joint",
)
WAIST_JOINTS = ("waist_y_joint", "waist_x_joint", "waist_z_joint")
# 与 train/mjlab_tasks/crab/armcrawl_env_cfg.py 的 clip 字典保持一致
CLIP = {
    "armcrawl": (0.40, 0.20, 0.45),
    "stand2prone": (0.30, 0.15, 0.30),
    "prone2stand": (0.40, 0.20, 0.40),
}


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def build_model(joint_names, kp, kd, effort) -> mujoco.MjModel:
    """elf3_robot_only.xml + 平地 + 29 个 position 执行器 + 全碰撞体启用。"""
    txt = XML.read_text(encoding="utf-8")
    floor = ('  <geom name="floor" type="plane" size="0 0 0.05" contype="1" '
             'conaffinity="1" condim="3" friction="0.6 0.005 0.0001" '
             'rgba="0.75 0.75 0.78 1"/>\n')
    if "<worldbody>" in txt:
        txt = txt.replace("<worldbody>", "<worldbody>\n" + floor, 1)
    else:                                            # 兜底：紧跟 <mujoco> 之后
        txt = txt.replace("</mujoco>", floor + "</mujoco>", 1)

    acts = ["  <actuator>"]
    for n, p, d, e in zip(joint_names, kp, kd, effort):
        acts.append(f'    <position name="act_{n}" joint="{n}" kp="{p:.6f}" kv="{d:.6f}" '
                    f'forcerange="{-e:.3f} {e:.3f}" forcelimited="true" ctrlrange="-100 100"/>')
    acts.append("  </actuator>\n")
    txt = txt.replace("</mujoco>", "\n".join(acts) + "</mujoco>", 1)

    # include / meshdir 都是相对路径，必须落成同目录的真实文件再编译
    tmp = XML.parent / f"_verify_tmp_{os.getpid()}.xml"
    tmp.write_text(txt, encoding="utf-8")
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)
    n_col = 0
    for i in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if name.endswith("_collision"):
            m.geom_contype[i] = 0
            m.geom_conaffinity[i] = 1
            m.geom_condim[i] = 3
            m.geom_priority[i] = 1
            m.geom_friction[i] = [0.6, 0.005, 0.0001]
            n_col += 1
    if m.nu != 29:
        raise RuntimeError(f"期望 29 个执行器，实际 {m.nu}")
    if n_col < 30:
        raise RuntimeError(f"碰撞 geom 只有 {n_col} 个，训练侧是 37 个 —— 模型或规则不对")
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description="armcrawl 过渡段 ONNX 闭环验证（纯 mujoco）")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--key", required=True, choices=sorted(CLIP))
    ap.add_argument("--open-loop", action="store_true", help="零残差对照（不用策略）")
    ap.add_argument("--gain-scale", type=float, default=1.0)
    ap.add_argument("--render", action="store_true", help="导出 9 帧关键帧拼图")
    ap.add_argument("--gif", action="store_true", help="导出整段动作 GIF")
    ap.add_argument("--gif-every", type=int, default=2,
                    help="每隔几帧取一帧（2 = 25 fps，50 Hz 仿真）")
    ap.add_argument("--gif-size", default="480x270", help="GIF 宽x高")
    ap.add_argument("--gif-azimuth", type=float, default=115.0)
    ap.add_argument("--gif-elevation", type=float, default=-12.0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import onnxruntime as ort

    onnx_path = Path(args.onnx)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    md = sess.get_modelmeta().custom_metadata_map
    joint_names = md["joint_names"].split(",")
    kp = [float(x) for x in md["joint_stiffness"].split(",")]
    kd = [float(x) for x in md["joint_damping"].split(",")]
    scale = np.array([float(x) for x in md["action_scale"].split(",")], dtype=np.float64)
    obs_names = md["observation_names"].split(",")
    act_dim = 29
    if len(joint_names) != 31:
        raise RuntimeError(f"joint_names 应为 31 个（29 可控 + 2 头），实际 {len(joint_names)}")
    # 力矩上限与 train/mjlab_tasks/crab/robot_cfg.py 的 EFFORT_LIMIT 逐项一致
    effort = [100.0, 100.0, 100.0,
              100.0, 100.0, 50.0, 150.0, 50.0, 20.0,
              100.0, 100.0, 50.0, 150.0, 50.0, 20.0,
              50.0, 50.0, 25.0, 50.0, 25.0, 25.0, 25.0,
              50.0, 50.0, 25.0, 50.0, 25.0, 25.0, 25.0]

    m = build_model(joint_names[:act_dim], kp[:act_dim], kd[:act_dim], effort[:act_dim])
    if args.gain_scale != 1.0:
        m.actuator_gainprm[:, 0] *= args.gain_scale
        m.actuator_biasprm[:, 1] *= args.gain_scale
        m.actuator_biasprm[:, 2] *= args.gain_scale
    decim = int(round(0.02 / m.opt.timestep))
    d = mujoco.MjData(m)

    tab = np.load(REF_TABLE, allow_pickle=True)
    k = args.key
    q_ref = np.asarray(tab[f"{k}/q"], dtype=np.float64)          # [T,29]
    z_ref = np.asarray(tab[f"{k}/z"], dtype=np.float64)
    xy_ref = np.asarray(tab[f"{k}/xy"], dtype=np.float64)
    up_ref = np.asarray(tab[f"{k}/up"], dtype=np.float64)
    quat_ref = np.asarray(tab[f"{k}/quat"], dtype=np.float64)
    T = len(q_ref)
    xy_rel = xy_ref - xy_ref[0]

    default = np.zeros(31)
    default[:act_dim] = q_ref[0]

    d.qpos[0:3] = [0.0, 0.0, float(z_ref[0])]
    d.qpos[3:7] = quat_ref[0] / np.linalg.norm(quat_ref[0])
    d.qpos[7:7 + act_dim] = q_ref[0]
    d.qpos[7 + act_dim:38] = 0.0
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

    clip_leg, clip_waist, clip_arm = CLIP[k]
    clip_rad = np.array([
        clip_leg if n in LEG_JOINTS else clip_waist if n in WAIST_JOINTS else clip_arm
        for n in joint_names[:act_dim]
    ])
    clip_act = clip_rad / np.maximum(scale, 1e-6)

    last_action = np.zeros(act_dim)
    rows = []
    qpos_hist = []
    z_far_hits = 0
    for i in range(T):
        f = min(i, T - 1)
        qpos, qvel = d.qpos, d.qvel
        R = quat_to_mat(qpos[3:7] / np.linalg.norm(qpos[3:7]))
        obs = np.concatenate([
            R.T @ qvel[0:3],                       # base_lin_vel（link 机体系）
            qvel[3:6],                             # base_ang_vel（free joint 已是机体系）
            R.T @ np.array([0.0, 0.0, -1.0]),      # projected_gravity
            qpos[7:38] - default,                  # joint_pos（相对参考首帧）
            qvel[6:37],                            # joint_vel
            last_action,                           # actions
            qpos[7:7 + act_dim] - q_ref[f],        # traj_joint_err
            [qpos[2] - z_ref[f]],                  # traj_height_err
            qpos[0:2] - xy_rel[f],                 # traj_xy_err
            [np.sin(np.pi * f / (T - 1)), np.cos(np.pi * f / (T - 1))],
        ]).astype(np.float32)
        if obs.shape[-1] != 134:
            raise RuntimeError(f"obs 应为 134 维，实际 {obs.shape[-1]}")

        if args.open_loop:
            a = np.zeros(act_dim)
        else:
            a = np.asarray(sess.run(None, {"obs": obs[None, :]})[0], dtype=np.float64)[0]
        last_action = a.copy()
        raw = np.clip(a, -clip_act, clip_act)
        d.ctrl[:] = q_ref[f] + scale * raw
        for _ in range(decim):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)

        R2 = quat_to_mat(d.qpos[3:7] / np.linalg.norm(d.qpos[3:7]))
        # 参考表的 up = R^T·e_z（世界 z 轴在机体系里的方向，见 build_armcrawl_ref.py
        # 的 einsum("tji,j->ti", R, e_z)），不是 R·e_z —— 用反会恒差 ~90°。
        up_body = R2.T @ np.array([0.0, 0.0, 1.0])
        pitch_err = float(np.degrees(np.arccos(np.clip(np.dot(up_body, up_ref[f]), -1, 1))))
        err = d.qpos[7:7 + act_dim] - q_ref[f]
        dz = float(d.qpos[2] - z_ref[f])
        if abs(dz) > 0.35:
            z_far_hits += 1
        rows.append(dict(t=i * 0.02, frame=f, z=float(d.qpos[2]), z_ref=float(z_ref[f]), dz=dz,
                         pitch_err=pitch_err, joint_rmse=float(np.sqrt(np.mean(err ** 2))),
                         joint_max=float(np.max(np.abs(err))),
                         x=float(d.qpos[0]), x_ref=float(xy_rel[f, 0]),
                         xy_err=float(np.linalg.norm(d.qpos[0:2] - xy_rel[f])),
                         act_abs_max=float(np.max(np.abs(a)))))
        qpos_hist.append(d.qpos.copy())

    zz = np.array([r["z"] for r in rows])
    zr = np.array([r["z_ref"] for r in rows])
    pe = np.array([r["pitch_err"] for r in rows])
    jr = np.array([r["joint_rmse"] for r in rows])
    ae = np.array([r["act_abs_max"] for r in rows])
    tag = args.tag or (f"{k}_openloop" if args.open_loop else k)

    lines = []
    lines.append("=" * 78)
    lines.append(f"ONNX 闭环验证（纯 mujoco + ORT）  key={k}  "
                 f"{'零残差开环' if args.open_loop else 'ONNX 策略'}  gain={args.gain_scale}")
    lines.append(f"模型：{XML.name} + 平地 + 29 position 执行器，碰撞 geom 全启用；"
                 f"控制 50Hz × {decim} mj_step({m.opt.timestep}s)")
    lines.append("=" * 78)
    lines.append(f"参考：{T} 帧 / {(T - 1) * 0.02:.2f}s  z {z_ref[0]:.3f} → {z_ref[-1]:.3f}  "
                 f"x {xy_rel[0, 0]:+.3f} → {xy_rel[-1, 0]:+.3f}")
    lines.append(f"实际 z：{zz[0]:.3f} → {zz[-1]:.3f}   范围 [{zz.min():.3f}, {zz.max():.3f}]")
    lines.append(f"高度跟踪 |z − z_ref|：均值 {np.abs(zz - zr).mean():.3f} m，"
                 f"最大 {np.abs(zz - zr).max():.3f} m，末帧 {abs(zz[-1] - zr[-1]):.3f} m")
    lines.append(f"朝向误差：均值 {pe.mean():.1f}°，最大 {pe.max():.1f}°，末帧 {pe[-1]:.1f}°")
    lines.append(f"关节跟踪 RMSE：均值 {np.degrees(jr.mean()):.1f}°，最大 {np.degrees(jr.max()):.1f}°")
    lines.append(f"水平误差 |xy − ref|：均值 {np.mean([r['xy_err'] for r in rows]):.3f} m，"
                 f"末帧 {rows[-1]['xy_err']:.3f} m")
    lines.append(f"动作幅度 |a|max：均值 {ae.mean():.3f}，最大 {ae.max():.3f}"
                 f"（clip 后残差 ≤ {np.degrees(clip_rad.max()):.0f}°）")
    lines.append(f"z_far(|dz|>0.35) 触发帧数：{z_far_hits} / {T}")
    if k == "prone2stand":
        ok = zz[-1] >= 0.90
        lines.append(f"站起判据（末帧 z ≥ 0.90）：{'站起 ✔' if ok else '未站起 ✗'}  z={zz[-1]:.3f}")
    else:
        ok = zz[-1] <= 0.36
        lines.append(f"俯卧判据（末帧 z ≤ 0.36）：{'到位 ✔' if ok else '未到位 ✗'}  z={zz[-1]:.3f}")
    text = "\n".join(lines)
    print(text)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"verify_{tag}.txt").write_text(text + "\n", encoding="utf-8")
    (OUT / f"verify_{tag}.json").write_text(
        json.dumps(dict(key=k, open_loop=args.open_loop, frames=T,
                        z_end=float(zz[-1]), z_ref_end=float(zr[-1]),
                        dz_mean=float(np.abs(zz - zr).mean()),
                        dz_max=float(np.abs(zz - zr).max()),
                        pitch_err_mean=float(pe.mean()), pitch_err_max=float(pe.max()),
                        joint_rmse_mean_deg=float(np.degrees(jr.mean())),
                        z_far_hits=int(z_far_hits), rows=rows), ensure_ascii=False),
        encoding="utf-8")
    np.savez(OUT / f"verify_{tag}_qpos.npz", qpos=np.asarray(qpos_hist))
    print(f"\n-> {OUT / f'verify_{tag}.txt'}")
    print(f"-> {OUT / f'verify_{tag}.json'}")

    if args.render:
        try:
            from PIL import Image, ImageDraw
            opt = mujoco.MjvOption()
            r = mujoco.Renderer(m, 360, 640)
            idx = sorted(set(int(v) for v in np.linspace(0, T - 1, 9)))
            sheet = Image.new("RGB", (640 * 3, (360 + 22) * 3), "white")
            dr = ImageDraw.Draw(sheet)
            for j, fi in enumerate(idx):
                d.qpos[:] = qpos_hist[fi]
                mujoco.mj_forward(m, d)
                lookat = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")]
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(m, cam)
                cam.lookat[:] = lookat
                cam.distance = 2.4
                cam.azimuth = 115.0
                cam.elevation = -12.0
                r.update_scene(d, camera=cam, scene_option=opt)
                im = Image.fromarray(r.render()).convert("RGB")
                x0, y0 = (j % 3) * 640, (j // 3) * 382
                sheet.paste(im, (x0, y0 + 22))
                dr.text((x0 + 6, y0 + 4),
                        f"f{fi} t={fi * 0.02:.2f}s z={rows[fi]['z']:.3f} "
                        f"zref={rows[fi]['z_ref']:.3f} pitch_err={rows[fi]['pitch_err']:.1f}°",
                        fill="black")
            r.close()
            p = OUT / f"verify_{tag}_sheet.png"
            sheet.save(p)
            print(f"-> {p}")
        except Exception as e:                                # noqa: BLE001
            print(f"[warn] 渲染失败：{e!r}")

    if args.gif:
        try:
            from PIL import Image
            gw, gh = (int(v) for v in args.gif_size.lower().split("x"))
            opt = mujoco.MjvOption()
            r = mujoco.Renderer(m, gh, gw)
            torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(m, cam)
            cam.distance = 2.6
            cam.azimuth = args.gif_azimuth
            cam.elevation = args.gif_elevation
            frames = []
            step = max(1, int(args.gif_every))
            for fi in range(0, T, step):
                d.qpos[:] = qpos_hist[fi]
                d.qvel[:] = 0.0
                mujoco.mj_forward(m, d)
                cam.lookat[:] = d.xpos[torso]
                r.update_scene(d, camera=cam, scene_option=opt)
                frames.append(Image.fromarray(r.render()).convert("RGB"))
            r.close()
            dur = int(round(1000 * 0.02 * step))
            p = OUT / f"verify_{tag}.gif"
            frames[0].save(p, save_all=True, append_images=frames[1:],
                           duration=dur, loop=0, optimize=False)
            print(f"-> {p}  ({len(frames)} 帧 / {gw}x{gh} / {dur} ms 每帧 / "
                  f"{p.stat().st_size / 1e6:.1f} MB)")
        except Exception as e:                                # noqa: BLE001
            print(f"[warn] GIF 导出失败：{e!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
