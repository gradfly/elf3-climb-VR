"""armcrawl 参考轨迹的 mj_step 物理 rollout（开环位置跟踪）。

    python scripts/armcrawl_rollout.py                    # 默认跑 p2_cycle.npz 一个周期
    python scripts/armcrawl_rollout.py --cycles 2 --gif   # 两周期 + 渲染 GIF

关键点
------
1. **必须用 mjlab 等价的 <position> 执行器**，不能直接用 elf3_prone.xml 里的
   `<motor>`（力矩控制），否则给关节角当力矩会立刻翻。这里复用 elf3_play
   的 `build_model`（kp/kd/effort/armature 与训练一致）。
2. 参考 qpos 的前 7 维是基座，7:36 是 29 个可控关节，36:38 是头部被动关节；
   rollout 时基座**不钉**，只把 7:36 作为 PD 位置目标下发。
3. 控制频率 50 Hz（dt=0.02），模型 timestep=0.005 → 每帧 4 个 mj_step。
4. 判据：实际基座 x 位移、躯干高度/朝向、关节跟踪误差、地面接触分类。

产物：`logs/prone_armcrawl/p2_rollout.json` / `.txt`，可选 `p2_rollout.gif`。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import mujoco

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
LAUNCH = (REPO / "sim" / "vendor" / "bxi_controller_ros2" / "src"
          / "bxi_example_py_elf3" / "launch")
sys.path.insert(0, str(LAUNCH))
from elf3_play import TrainParams, build_model  # noqa: E402

SCENE = (REPO / "sim" / "vendor" / "bxi_controller_ros2" / "src"
         / "bxi_example_py_elf3" / "data" / "mujoco_simulation" / "elf3_prone.xml")
OUT = REPO / "logs" / "prone_armcrawl"
PRONE_QUAT = np.array([0.7071068, 0.0, 0.7071068, 0.0])


def is_ground(name: str | None) -> bool:
    if not name:
        return False
    n = name.lower()
    return "ground" in n or n == "floor" or "plane" in n


def classify(n: str) -> str:
    if "elbow_y" in n:
        return "forearm"
    if "wrist_z" in n:
        return "wrist"
    if "_foot" in n:
        return "sole"
    if "hip_z_2" in n:
        return "knee"
    if "torso" in n or "waist" in n:
        return "torso"
    return "other"


def contact_snapshot(m, d) -> dict:
    """返回每类接地的法向力合计 N 与 geom 命中次数。"""
    force = {k: 0.0 for k in ("forearm", "wrist", "sole", "knee", "torso", "other")}
    hit = {k: 0 for k in force}
    buf = np.zeros(6)
    GE = mujoco.mjtObj.mjOBJ_GEOM
    for i in range(d.ncon):
        c = d.contact[i]
        n1 = mujoco.mj_id2name(m, GE, c.geom1)
        n2 = mujoco.mj_id2name(m, GE, c.geom2)
        if is_ground(n1):
            nm = n2
        elif is_ground(n2):
            nm = n1
        else:
            continue
        k = classify(nm or "")
        mujoco.mj_contactForce(m, d, i, buf)
        force[k] += abs(float(buf[0]))
        hit[k] += 1
    return {"force": force, "hit": hit}


def rollout(qref: np.ndarray, dt: float, cycles: int, render_gif: bool,
            gain_scale: float = 1.0, settle: int = 0, tag: str = "p2"):
    m = build_model(TrainParams(), scene="stairs", xml_path=SCENE)
    if m.nu != 29:
        raise RuntimeError(f"期望 29 个 <position> 执行器，实际 {m.nu}")
    if gain_scale != 1.0:
        # <position>: gainprm[0]=kp, biasprm[1]=-kp, biasprm[2]=-kv
        m.actuator_gainprm[:, 0] *= gain_scale
        m.actuator_biasprm[:, 1] *= gain_scale
        m.actuator_biasprm[:, 2] *= gain_scale
    decim = int(round(dt / m.opt.timestep))
    if abs(decim * m.opt.timestep - dt) > 1e-9:
        raise RuntimeError(f"控制步长 {dt} 不是物理步长 {m.opt.timestep} 的整数倍")

    d = mujoco.MjData(m)
    d.qpos[:] = qref[0]
    d.qvel[:] = 0.0
    d.ctrl[:] = qref[0, 7:36]
    mujoco.mj_forward(m, d)
    for _ in range(settle):
        for __ in range(decim):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)

    n = len(qref) * cycles
    log = []
    qpos_hist = []
    for i in range(n):
        target = qref[i % len(qref), 7:36]
        d.ctrl[:] = target
        for _ in range(decim):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)   # 接触力/渲染需要
        qpos_hist.append(d.qpos.copy())
        cs = contact_snapshot(m, d)
        err = d.qpos[7:36] - target
        torso = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")]
        quat = d.qpos[3:7]
        qerr = 1.0 - abs(float(np.dot(quat, PRONE_QUAT)))
        log.append(dict(
            step=i, t=round(i * dt, 4),
            base_x=float(d.qpos[0]), base_y=float(d.qpos[1]), base_z=float(d.qpos[2]),
            torso_z=float(torso[2]), quat_err=round(qerr, 5),
            joint_rmse=float(np.sqrt(np.mean(err ** 2))),
            joint_max=float(np.max(np.abs(err))),
            contacts=cs,
        ))

    bx = np.array([r["base_x"] for r in log])
    bz = np.array([r["base_z"] for r in log])
    tz = np.array([r["torso_z"] for r in log])
    qe = np.array([r["quat_err"] for r in log])
    je = np.array([r["joint_rmse"] for r in log])
    jm = np.array([r["joint_max"] for r in log])
    per_cycle = np.diff(bx[::len(qref)]) if cycles > 1 else np.array([bx[-1] - bx[0]])

    # 接触统计（按帧计）
    hit_frames = {k: sum(1 for r in log if r["contacts"]["hit"][k] > 0)
                  for k in ("forearm", "sole", "knee", "torso", "other")}
    mean_force = {k: float(np.mean([r["contacts"]["force"][k] for r in log]))
                  for k in ("forearm", "sole", "knee", "torso", "other")}

    text = []
    text.append("=" * 74)
    text.append(f"物理 rollout：{n} 帧 / {n * dt:.2f}s / {cycles} 周期  "
                f"控制 {1 / dt:.0f}Hz  mj_step {m.opt.timestep:.3f}s×{decim}  "
                f"gain={gain_scale:.1f} settle={settle}")
    text.append("=" * 74)
    text.append(f"参考：{len(qref)} 帧 / {len(qref) * dt:.2f}s / "
                f"基座 x {qref[0, 0]:+.3f} → {qref[-1, 0]:+.3f} m "
                f"({qref[-1, 0] - qref[0, 0]:+.3f} m)")
    text.append(f"实际基座 x：{bx[0]:+.3f} → {bx[-1]:+.3f} m  "
                f"总位移 {bx[-1] - bx[0]:+.3f} m  "
                f"每周期 {np.mean(per_cycle):+.3f} m")
    text.append(f"实际基座 z：[{bz.min():.3f}, {bz.max():.3f}] m  "
                f"躯干 z：[{tz.min():.3f}, {tz.max():.3f}] m  "
                f"俯卧朝向误差（1-|q·q_ref|）峰值 {qe.max():.4f}")
    text.append(f"关节跟踪 RMSE 平均 {je.mean() * 180 / math.pi:.2f}°  "
                f"峰值 {je.max() * 180 / math.pi:.2f}°  "
                f"单关节最大误差 {jm.max() * 180 / math.pi:.2f}°")
    text.append("接触帧数（共 %d 帧）：" % n +
                "  ".join(f"{k}={v}" for k, v in hit_frames.items()))
    text.append("平均接地法向力(N)：" +
                "  ".join(f"{k}={v:.1f}" for k, v in mean_force.items()))
    # tag=s2p（站立→俯卧过渡）：起点站立，朝向误差天然大，不能用全程峰值判摔倒；
    # 改看末 20% 是否已进入俯卧（朝向误差小）且全程躯干没塌到地面。
    if tag.startswith("p2s"):
        fell = bool(bz[-1] < 0.90)
        text.append(f"站起判据（末帧基座 z≥0.90）："
                    f"{'未站起 ✗' if fell else '站起 ✓'}  z={bz[-1]:.3f}")
    elif tag.startswith("s2p"):
        tail = int(n * 0.8)
        qe_tail = qe[tail:]
        fell = bool(tz.min() < 0.12 or qe[-1] > 0.15)
        text.append(f"过渡末段朝向误差 {qe[-1]:.4f}（峰值 {qe.max():.4f}，"
                    f"峰值位置帧 {int(qe.argmax())}/{n}）")
        text.append(f"摔倒判据（躯干 z<0.12 或 末帧朝向误差>0.15）："
                    f"{'摔倒 ✗' if fell else '未摔倒 ✓'}")
    else:
        fell = bool(tz.min() < 0.12 or qe.max() > 0.15)
        text.append(f"摔倒判据（躯干 z<0.12 或 朝向误差>0.15）："
                    f"{'摔倒 ✗' if fell else '未摔倒 ✓'}")

    txt = "\n".join(text)
    print(txt)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}_rollout.txt").write_text(txt + "\n", encoding="utf-8")
    (OUT / f"{tag}_rollout.json").write_text(json.dumps({
        "n": n, "dt": dt, "cycles": cycles, "decimation": decim,
        "ref_dx": float(qref[-1, 0] - qref[0, 0]),
        "actual_dx": float(bx[-1] - bx[0]),
        "per_cycle_dx": [float(x) for x in per_cycle],
        "base_z": [float(bz.min()), float(bz.max())],
        "torso_z": [float(tz.min()), float(tz.max())],
        "quat_err_max": float(qe.max()),
        "joint_rmse_deg_mean": float(je.mean() * 180 / math.pi),
        "joint_rmse_deg_max": float(je.max() * 180 / math.pi),
        "joint_max_deg": float(jm.max() * 180 / math.pi),
        "contact_hit_frames": hit_frames,
        "contact_force_mean_N": mean_force,
        "fell": fell,
        "log": log,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    if render_gif:
        from PIL import Image
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[3] = 1
        opt.sitegroup[:] = 0
        m.site_rgba[:, 3] = 0.0
        r = mujoco.Renderer(m, 360, 640)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.azimuth, cam.elevation, cam.distance = 115.0, -30.0, 1.9
        frames = []
        for i in range(0, n, 2):
            d.qpos[:] = qpos_hist[i]       # 物理实际姿态
            mujoco.mj_forward(m, d)
            cam.lookat[:] = d.xpos[mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")]
            r.update_scene(d, camera=cam, scene_option=opt)
            frames.append(Image.fromarray(r.render()).convert(
                "P", palette=Image.ADAPTIVE, colors=128))
        r.close()
        gif = OUT / f"{tag}_rollout.gif"
        frames[0].save(gif, save_all=True, append_images=frames[1:],
                       duration=int(dt * 2 * 1000), loop=0, optimize=True)
        print(f"-> {gif}")
    return fell


def main() -> int:
    ap = argparse.ArgumentParser(description="armcrawl 参考轨迹 mj_step 物理 rollout")
    ap.add_argument("--cycle", default=str(OUT / "p2_cycle.npz"))
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--gain-scale", type=float, default=1.0,
                    help="PD kp/kv 同倍缩放（>1 更硬，力矩上限不变）")
    ap.add_argument("--tag", default="p2", help="产物前缀，避免覆盖 p2 结果")
    ap.add_argument("--settle", type=int, default=0,
                    help="跟踪前用第 0 帧姿态静置的帧数")
    args = ap.parse_args()
    z = np.load(args.cycle, allow_pickle=True)
    qref = z["qpos"]
    dt = float(z["dt"])
    # 去掉首帧与下一周期首帧的重复：参考 qpos 是 [0, T) 采样
    fell = rollout(qref, dt, args.cycles, args.gif,
                   gain_scale=args.gain_scale, settle=args.settle, tag=args.tag)
    return 1 if fell else 0


if __name__ == "__main__":
    raise SystemExit(main())
