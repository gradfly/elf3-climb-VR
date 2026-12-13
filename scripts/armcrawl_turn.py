"""匍匐「前进 / 左转 / 右转」三条参考轨迹生成器（RL motion tracking 用）。

    python scripts/armcrawl_turn.py                 # 生成 straight/left/right + 自检
    python scripts/armcrawl_turn.py --no-render     # 只出 npz + 报告

## 思路（为什么要刚体变换，而不是重新 IK）
  现有 p2_cycle.npz 是 0.40 m/s **直线**爬行（x 0→0.792、y=0、躯干俯卧）。
  转向参考由它做**刚体变换**得到：每帧把整台机器人绕世界 Z 轴转 yaw(t)，
  同时把基座平移到半径 R 的圆弧上。关节角 q[7:38] 完全不动 →
    - 自碰、穿地、关节限位、max|Δq| 与已验证的直线轨迹**逐帧完全一致**；
    - 两条左右转与直行共享同一套步态相位，策略只需学「转向时重心/支撑 adaptations」。
  ⚠️ 局限（如实记录）：支撑手/脚的世界落点被刚体旋转带着划弧，不是重新 IK
  钉地，故参考在转向相有轻微「支撑点漂移」。这是给 RL 的运动骨架，残差策略
  会在闭环里补偿；真机精度需靠航向反馈 + 重训后的策略，不指望开环参考。

## 三种模式
  straight : yaw=0，位置即原直线（R=∞）。
  left     : 逆时针，yaw 从 0 增到 +S/R（S=0.792m 一周期前进量）；R=2.0m → 末航向 +22.7°。
  right    : 顺时针，yaw 从 0 减到 -S/R。
  每周期只转 ~23°，避免单周期大转角让刚体假设失真；真机连续按转向键即可累积转弯。

## 输出（每条 npz）
  logs/prone_armcrawl/turn_{straight,left,right}.npz
    qpos [T,38]、dt、stage、heading [T]（弧度，机体绕世界 Z 的航向）
    meta（turn_mode / radius / yaw_end_deg / source）

## 验收（纯几何，mj_forward）
  - 自碰 0、穿地 0（armcrawl 腕 -3.5/上臂 -8mm 口径）、max|Δq| < 12°/帧
  - 起止基座 x/y 与圆弧一致、heading 单调、首帧 heading=0

产物供 train/assets/build_armcrawl_ref.py 烘焙成 armcrawl_{straight,left,right}/* 键组。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armcrawl_pose import ArmKin, OUT, PRONE_QUAT  # noqa: E402
from armcrawl_stand2prone import GROUNDS  # noqa: E402
from armcrawl_prone2stand import _self_contact_pairs  # noqa: E402

LINE = OUT / "p2_cycle.npz"
DT = 0.02
RADIUS = 2.0          # 转向半径 m（一周期 0.792m → 末航向 22.7°）
MODES = ("straight", "left", "right")


def qz(yaw: float) -> np.ndarray:
    """绕世界 Z 轴转 yaw 的四元数（mujoco 顺序 w,x,y,z）。"""
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _ground_min(kin: ArmKin) -> float:
    """沿用 armcrawl 原始口径：腕球 -3.5/上臂末端 -8mm，其余关键体 -6mm。"""
    return min(
        kin.zmin("l_wrist_z_collision"), kin.zmin("r_wrist_z_collision"),
        kin.zmin("l_shoulder_z_2_collision"), kin.zmin("r_shoulder_z_2_collision"),
        kin.zmin("torso_collision"),
    )


def build_turn(qline: np.ndarray, mode: str, radius: float = RADIUS) -> dict:
    """把直线 qpos 刚体变换成指定转向轨迹。"""
    n = len(qline)
    ds = float(qline[-1, 0] - qline[0, 0]) / (n - 1)   # 每帧前进量 ≈ 0.008
    sign = {"straight": 0.0, "left": +1.0, "right": -1.0}[mode]
    q = qline.copy()
    heading = np.zeros(n)
    for i in range(n):
        s = i * ds
        a = sign * s / radius if radius > 0 else 0.0    # 圆弧角
        yaw = a
        heading[i] = yaw
        if mode == "straight":
            q[i, 0] = qline[i, 0]
            q[i, 1] = qline[i, 1]
        else:
            # 圆弧积分：沿自身 +x 前进 ds，航向 a = sign*s/R。
            #   x = (R/sign) sin(a) = sign*R sin(a)
            #   y = (R/sign) (1-cos(a)) = sign*R (1-cos(a))
            # ⚠️ x 必须带 sign：right(sign=-1) 时 sin(a)<0，漏 sign 会让位移反向（倒着走）。
            q[i, 0] = sign * radius * math.sin(a)
            q[i, 1] = sign * radius * (1.0 - math.cos(a))
        q[i, 3:7] = qmul(qz(yaw), PRONE_QUAT)
    return dict(qpos=q, heading=heading, meta=dict(
        turn_mode=mode, radius=radius if mode != "straight" else None,
        yaw_end_deg=float(math.degrees(heading[-1])),
        travel_m=float(ds * (n - 1)), source=LINE.name))


def check(kin: ArmKin, q: np.ndarray, heading: np.ndarray, meta: dict) -> tuple[str, bool]:
    L: list[str] = []
    mins = np.full(len(q), np.inf)
    coll = 0
    for i, x in enumerate(q):
        kin.d.qpos[:] = x
        kin.full_fwd()
        mins[i] = _ground_min(kin)
        coll += len(_self_contact_pairs(kin))
    dq = float(np.degrees(np.abs(np.diff(q[:, 7:36], axis=0))).max())
    n_bad = int((mins < -8e-3).sum())
    mono = bool(np.all(np.diff(heading) >= -1e-9) or np.all(np.diff(heading) <= 1e-9))
    # 位移方向必须与航向一致：圆弧弦方向 ≈ yaw_end/2（漏 sign 时 right 会差 180°）。
    disp_ang = math.atan2(float(q[-1, 1] - q[0, 1]), float(q[-1, 0] - q[0, 0]))
    expect_ang = float(heading[-1]) / 2.0
    dir_err = abs(math.degrees(disp_ang - expect_ang))
    L.append(f"[{meta['turn_mode']:8s}] {len(q)}帧/{len(q)*DT:.2f}s "
             f"R={meta['radius']} yaw_end={meta['yaw_end_deg']:+.2f}° "
             f"travel={meta['travel_m']:.3f}m")
    L.append(f"  最低点 {mins.min()*1000:+.1f}mm 穿地帧 {n_bad} 自碰对 {coll} "
             f"max|Δq| {dq:.2f}° heading单调 {mono} 首yaw={math.degrees(heading[0]):+.2f}°")
    L.append(f"  位移角 {math.degrees(disp_ang):+.2f}° / 期望 {math.degrees(expect_ang):+.2f}° "
             f"偏差 {dir_err:.2f}° (判据 <2°)")
    ok = (n_bad == 0 and coll == 0 and dq < 12.0 and mono
          and abs(heading[0]) < 1e-9 and dir_err < 2.0)
    L.append(f"  结论：{'PASS' if ok else 'FAIL'}")
    return "\n".join(L), bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser(description="匍匐前进/左转/右转参考轨迹生成器")
    ap.add_argument("--no-render", action="store_true", help="本脚本暂无 GIF，占位")
    ap.add_argument("--radius", type=float, default=RADIUS)
    args = ap.parse_args()

    if not LINE.is_file():
        raise SystemExit(f"[ERR] 缺 {LINE}，先跑 python scripts/armcrawl_cycle.py")
    qline = np.load(LINE)["qpos"]
    kin = ArmKin()
    all_ok = True
    for mode in MODES:
        r = build_turn(qline, mode, args.radius)
        q, heading, meta = r["qpos"], r["heading"], r["meta"]
        np.savez(OUT / f"turn_{mode}.npz", qpos=q, dt=DT,
                 heading=heading,
                 stage=np.array(["armcrawl"] * len(q)),
                 meta=json.dumps(meta, ensure_ascii=False))
        txt, ok = check(kin, q, heading, meta)
        print(txt)
        all_ok &= ok
        print(f"  -> {OUT / f'turn_{mode}.npz'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
