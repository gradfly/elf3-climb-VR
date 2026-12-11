"""把 armcrawl 几何轨迹烘焙成训练用参考表。

输入（由 scripts/armcrawl_cycle.py 生成，gitignore 不进仓库）：
    logs/prone_armcrawl/p2_cycle.npz
      qpos [T,38] = [base(7) | 29 可控关节 | 2 头部被动关节]
      dt=0.02, joint_names[29], meta(JSON 字符串)

输出：train/assets/ref_tables/armcrawl_ref_v1.npz，单组键 `armcrawl/*`：

    armcrawl/q      [T,29]  29 个可控关节角（JOINT_NAMES 顺序）
    armcrawl/z      [T]     基座高度（参考 0.30 m）
    armcrawl/xy     [T,2]   基座水平位置（参考每周期前进 0.8 m）
    armcrawl/up     [T,3]   躯干本体系重力反方向 = R^T·e_z
    armcrawl/pitch  [T]     前倾角（度，仅日志）
    armcrawl/time   [T]     时间戳（秒）
    armcrawl/dt     标量     0.02 s = 50 Hz
    armcrawl/names  [29]    关节名（自检）
    armcrawl/meta           参数 / 帧数 / 时长

`up` 用 R^T·e_z（与 squat_mdp._up_body 一致），并做显式公式交叉校验，
防止四元数写成 (x,y,z,w) 时 up_track 完全失效。

用法：
    python scripts/armcrawl_cycle.py                 # 先生成 p2_cycle.npz
    python train/assets/build_armcrawl_ref.py
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SRC = REPO / "logs/prone_armcrawl/p2_cycle.npz"
SRC_S2P = REPO / "logs/prone_armcrawl/stand2prone.npz"
SRC_P2S = REPO / "logs/prone_armcrawl/prone2stand.npz"
OUT = HERE / "ref_tables/armcrawl_ref_v1.npz"
KEY = "armcrawl"
KEY_S2P = "stand2prone"   # 站立→俯卧首帧过渡（与爬行 KEY 并存，互不覆盖）
KEY_P2S = "prone2stand"   # 匍匐→预备→站立两阶段过渡（独立第三阶段）
# 匍匐转向三模式（scripts/armcrawl_turn.py 生成 turn_{mode}.npz，带 heading）
TURN_MODES = ("straight", "left", "right")
TURN_SOURCES = {m: REPO / "logs" / "prone_armcrawl" / f"turn_{m}.npz" for m in TURN_MODES}

# 与 crab/robot_cfg.py 的 JOINT_NAMES 完全一致（含顺序）
JOINT_NAMES = [
    "waist_y_joint", "waist_x_joint", "waist_z_joint",
    "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint", "l_knee_y_joint",
    "l_ankle_y_joint", "l_ankle_x_joint",
    "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint", "r_knee_y_joint",
    "r_ankle_y_joint", "r_ankle_x_joint",
    "l_shoulder_y_joint", "l_shoulder_x_joint", "l_shoulder_z_joint",
    "l_elbow_y_joint", "l_wrist_x_joint", "l_wrist_y_joint", "l_wrist_z_joint",
    "r_shoulder_y_joint", "r_shoulder_x_joint", "r_shoulder_z_joint",
    "r_elbow_y_joint", "r_wrist_x_joint", "r_wrist_y_joint", "r_wrist_z_joint",
]


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(w,x,y,z) -> 旋转矩阵（world <- body），支持批量 [T,4]。"""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_one(src: Path = SRC, key: str = KEY) -> dict:
    if not src.exists():
        raise SystemExit(
            f"[ERR] 找不到 {src}\n"
            "      先跑 python scripts/armcrawl_cycle.py 或 "
            "python scripts/armcrawl_stand2prone.py 生成源 npz"
        )
    d = np.load(src, allow_pickle=True)
    qpos = np.asarray(d["qpos"], dtype=np.float64)      # [T,38]
    # stand2prone.npz 只有 qpos/dt/stage，无 joint_names —— 用标准顺序兜底
    names = ([str(s) for s in d["joint_names"]] if "joint_names" in d
             else list(JOINT_NAMES))
    dt = float(d["dt"])
    if qpos.ndim != 2 or qpos.shape[1] != 38:
        raise SystemExit(f"[ERR] qpos 形状应为 [T,38]，实际 {qpos.shape}")
    if names != JOINT_NAMES:
        raise SystemExit(f"[ERR] 关节名顺序与 JOINT_NAMES 不一致\n{names}")

    q = qpos[:, 7:36].astype(np.float32)
    z = qpos[:, 2].astype(np.float32)
    # 基座四元数 (w,x,y,z) 归一化后入库：**出生姿态必须用它**。
    # 2026-12-11 实测踩坑：训练侧 _set_init_pose 只设了关节角和高度，没设
    # InitialStateCfg.rot（默认单位四元数=站立朝向），prone2stand 出生就是
    # 「俯卧关节 + 站立朝向」的折叠态，reset 帧朝向误差就是 90°，0.2 s 内弹开翻面，
    # 前四轮训练全灭（episode 卡 21~24 帧）。s2p 首帧本就是站立所以没暴露。
    quat = qpos[:, 3:7].astype(np.float64)
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat.astype(np.float32)
    xy = qpos[:, :2].astype(np.float32)
    # 转向轨迹带 heading [T]（机体绕世界 Z 的航向，弧度）；直行/过渡段没有该键，
    # 用 0 兜底 —— 老表零改动继续可用。
    heading = (np.asarray(d["heading"], dtype=np.float32) if "heading" in d
               else np.zeros(len(q), dtype=np.float32))

    R = quat_to_mat(qpos[:, 3:7])
    up64 = np.einsum("tji,j->ti", R, np.array([0.0, 0.0, 1.0]))
    # 显式公式交叉校验（与 squat_mdp._up_body 一致）
    qn = qpos[:, 3:7] / np.linalg.norm(qpos[:, 3:7], axis=-1, keepdims=True)
    qw, qx, qy, qz = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    up_formula = np.stack([2 * (qx * qz - qw * qy),
                           2 * (qy * qz + qw * qx),
                           1 - 2 * (qx * qx + qy * qy)], axis=-1)
    err = float(np.abs(up64 - up_formula).max())
    if err > 1e-6:
        raise SystemExit(f"[ERR] up 公式与 einsum 不一致（max|Δ|={err:.2e}），"
                         "检查四元数顺序 (w,x,y,z)")
    up = up64.astype(np.float32)
    pitch = np.degrees(np.arctan2(-up[:, 0], up[:, 2])).astype(np.float32)

    t = (np.arange(len(q)) * dt).astype(np.float32)
    dq = float(np.abs(np.diff(q, axis=0)).max())
    try:
        meta = json.loads(str(d["meta"]))
    except Exception:
        meta = {}
    print(f"[{key}] {len(q)} 帧 / {t[-1]:.2f} s  "
          f"z {z[0]:.3f} -> {z[-1]:.3f} m  "
          f"x {xy[0, 0]:+.3f} -> {xy[-1, 0]:+.3f} m  "
          f"单帧最大关节跳变 {np.degrees(dq):.2f}°")

    return dict(
        q=q, z=z, xy=xy, up=up, pitch=pitch, heading=heading, time=t,
        quat=quat,
        dt=np.float32(dt), names=np.array(JOINT_NAMES),
        meta=np.array(dict(key=key, source=src.name, builder="armcrawl_ik",
                           z0=float(z[0]), z_end=float(z[-1]),
                           x0=float(xy[0, 0]), x_end=float(xy[-1, 0]),
                           duration=float(t[-1]), frames=int(len(q)),
                           speed=meta.get("speed"), duty=meta.get("duty"),
                           cycle_time=meta.get("cycle_time"),
                           kind=("crawl" if key == KEY else
                                 "stand2prone" if key == KEY_S2P else "prone2stand")),
                      dtype=object),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="烘焙 armcrawl 参考表")
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--src-s2p", default=str(SRC_S2P))
    ap.add_argument("--src-p2s", default=str(SRC_P2S))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--crawl-only", action="store_true")
    ap.add_argument("--s2p-only", action="store_true")
    ap.add_argument("--p2s-only", action="store_true")
    args = ap.parse_args()

    payload = {}
    if not (args.s2p_only or args.p2s_only):
        one = build_one(Path(args.src), KEY)
        payload.update({f"{KEY}/{k}": v for k, v in one.items()})
    s2p = Path(args.src_s2p)
    if not args.crawl_only and s2p.exists():
        two = build_one(s2p, KEY_S2P)
        payload.update({f"{KEY_S2P}/{k}": v for k, v in two.items()})
        print(f"[{KEY_S2P}] 过渡段已并入同一参考表（独立键组，与 {KEY} 不混）")
    elif not args.crawl_only:
        print(f"[跳过] 找不到 {s2p}，过渡段未并入；"
              "先跑 python scripts/armcrawl_stand2prone.py")
    p2s = Path(args.src_p2s)
    if not args.crawl_only and p2s.exists():
        three = build_one(p2s, KEY_P2S)
        payload.update({f"{KEY_P2S}/{k}": v for k, v in three.items()})
        print(f"[{KEY_P2S}] 匍匐→站立两阶段已并入（独立键组）")
    elif not args.crawl_only:
        print(f"[跳过] 找不到 {p2s}；先跑 python scripts/armcrawl_prone2stand.py")
    # 转向三模式（独立键组 armcrawl_straight/left/right，各自带 heading 字段）
    if not (args.s2p_only or args.p2s_only):
        for mode in TURN_MODES:
            src = TURN_SOURCES[mode]
            if src.exists():
                one = build_one(src, f"{KEY}_{mode}")
                payload.update({f"{KEY}_{mode}/{k}": v for k, v in one.items()})
                print(f"[{KEY}_{mode}] 转向轨迹已并入（heading "
                      f"{math.degrees(float(one['heading'][-1])):+.1f}°）")
            else:
                print(f"[跳过] 找不到 {src}；先跑 python scripts/armcrawl_turn.py")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    print(f"[OK] {out}  ({out.stat().st_size / 1024:.1f} KB)")
    print("     键：", ", ".join(sorted(payload)))
    print("[next] 注册任务会自动加载该表；训练入口："
          "bash scripts/run_armcrawl_train.sh smoke")


if __name__ == "__main__":
    main()
