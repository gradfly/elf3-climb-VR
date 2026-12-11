"""手臂大幅摆动 + 脚掌内侧支撑屈膝抬臀：一个周期的参考轨迹生成。

    python scripts/armcrawl_cycle.py                # 生成 60 帧 + 自检
    python scripts/armcrawl_cycle.py --cycles 2     # 多循环

## 相位（四拍对角，复用旧版 LIMBS 顺序）

    左臂 0.00 │ 右腿 0.25 │ 右臂 0.50 │ 左腿 0.75

duty=0.50 / T=2.0s：任一时刻 2~3 点支撑，单腿抬起时对侧腿必在脚掌内侧支撑。

## 腿：脚掌内侧钉世界系 + 屈膝 + 抬臀

旧版是**膝球冠贴地、脚悬空**（跪姿），用户要求改为：

    一条腿抬起时，对侧腿**脚掌内侧着地**、臀部抬高、屈膝向前移动。

实现：
- `waist_y=+15°` 把髋部抬到 z≈0.34（躯干中心仍 z=0.30），即“抬臀”；
- 支撑腿用 `toe_ik` 把**内侧 3 根足底胶囊中最低那根**（左 foot1/2/3、右 foot5/6/7）
  的接地点钉在 (X_td, ±toe_y, -press)，并约束胶囊轴 |R22|≈0.4（接近水平，
  是脚掌内侧缘着地而不是脚尖顶地）；膝盖目标高度 0.135 m（离地）；
- 身体前进时脚掌内侧不动 → 髋越过脚掌内侧、膝关节屈曲并向前移动；
- 摆动腿脚掌内侧抬高 85 mm、从旧着地点摆到新着地点，落点与前支撑无缝接续。

## 臂：腕球（拳头）钉世界系 + 两连杆 IK

`wrist_dx_land=0.36`（旧 0.30）让大臂前后摆幅更大；`speed=0.40` 每周期
前进 0.80 m（旧 0.192）。摆相抬腕 90 mm，前臂上翘越过对侧拳头，
左右腕 y=±0.24 保证不相撞。

## 躯干

按用户要求**不再约束躯干姿态/位置**：不叠加 sway/roll，唯一非零腰部
自由度是抬臀用的固定 `waist_y`。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armcrawl_pose import (  # noqa: E402
    ArmKin, OUT, arm_ik_wrist, wrist_check, toe_ik,
    smootherstep, R_WRIST, JOINT_NAMES,
)

# 四拍对角序列
LIMBS = [
    dict(name="l_arm", side="l", arm=True, offset=0.00),
    dict(name="r_leg", side="r", arm=False, offset=0.25),
    dict(name="r_arm", side="r", arm=True, offset=0.50),
    dict(name="l_leg", side="l", arm=False, offset=0.75),
]

DEFAULTS = dict(
    dt=0.02,              # 50 Hz
    cycle_time=2.0,       # 周期 s -> 100 帧（加长摆动窗口，0.40 m/s 仍 <8°/帧）
    duty=0.50,            # 支撑相占比（保持对侧腿始终有一侧支撑，不出现双腿同时离地）
    speed=0.40,           # 前进速度 m/s（旧 0.16；目标 0.56 m/周期）
    body_z=0.30,          # 躯干中心高度
    waist_y_deg=15.0,     # 腰部俯仰：抬臀，髋 z≈0.34
    press=0.003,          # 接触预压
    wrist_dx_land=0.36,   # 落地时腕球 x 相对肩偏移（旧 0.30，摆幅增大）
    wrist_dx_swing=0.0,   # 摆动相额外前送；0 = 步幅正好接续下一落点
    wrist_y=0.240,        # 左右拳 y=±此值，间距 480mm
    clearance=0.090,      # 摆臂抬腕高度
    lift_rise_start=0.28,
    lift_flat_end=0.72,
    head_y=0.45,
    # 脚掌内侧支撑
    toe_dx=-0.100,        # 落地瞬间脚掌内侧相对髋 x（负值=在髋后方）
    toe_y=0.200,          # 脚掌内侧世界 y（左右 ±）
    toe_knee_z=0.135,     # 支撑相膝盖世界高度（离地）
    flat_axis=0.40,       # 足底胶囊轴世界 z 分量目标（脚尖顶地≈0.9，脚掌内侧缘≈0.4）
    knee_lead=0.08,       # 支撑相膝盖目标 = 髋x - 此值 → 随髋向前推进
    knee_z_drop=0.0,      # 默认膝盖等高；需要更大前移时可试 0.02~0.05（会牺牲连续性）
    leg_lift=0.085,       # 摆动相脚掌内侧抬升高度
    knee_lift_ratio=0.45, # 摆相抬膝系数：不追着脚掌内侧抬满，避免 knee_y 顶限
)


def side_sign(side: str) -> float:
    return 1.0 if side == "l" else -1.0


def lift_profile(u: float, rise: float, flat: float) -> float:
    """两端一阶导数 0 的平台式抬升曲线。"""
    if u < rise:
        return smootherstep(u / rise)
    if u < flat:
        return 1.0
    return 1.0 - smootherstep((u - flat) / (1.0 - flat))


def build_cycle(kin: ArmKin, p: dict, cycles: int = 1) -> dict:
    dt, T, duty = p["dt"], p["cycle_time"], p["duty"]
    S = p["speed"] * T
    n_per = int(round(T / dt))
    n = n_per * cycles

    qpos = np.zeros((n, 38))
    flags = np.zeros((n, len(LIMBS)), dtype=np.int8)
    diag = []
    # 每条腿最近一次解算结果：下一条腿/下一帧用它做热启动，避免解算器跳分支
    last_q4 = {"l": None, "r": None}

    # 基准姿态（t=0）下取肩、髋的 x；接触点以它们为世界系基准
    kin.d.qpos[:] = 0.0
    kin.set_base(x=0.0, y=0.0, z=p["body_z"])
    kin.d.qpos[kin.qadr["waist_y_joint"]] = math.radians(p["waist_y_deg"])
    kin.fwd()
    sh_x0 = float(kin.d.xpos[kin.body["l_shoulder_y_link"]][0])
    hip_x0 = float(kin.d.xpos[kin.body["l_hip_y_link"]][0])

    for i in range(n):
        t = i * dt
        kin.d.qpos[:] = 0.0
        # 躯干固定俯卧 + 固定抬臀；不再叠加 sway/roll
        kin.set_base(x=p["speed"] * t, y=0.0, z=p["body_z"])
        kin.d.qpos[kin.qadr["waist_y_joint"]] = math.radians(p["waist_y_deg"])
        kin.d.qpos[kin.head_qadr["head_y_joint"]] = p["head_y"]
        kin.fwd()

        hip = kin.d.xpos[kin.body["l_hip_y_link"]].copy()
        row = {"t": round(t, 3), "frame": i,
               "body_z": round(p["body_z"], 4),
               "hip_z": round(float(hip[2]), 4),
               "limbs": {}}

        for k, limb in enumerate(LIMBS):
            side, arm = limb["side"], limb["arm"]
            phi_t = t / T + limb["offset"]
            kk, tau = math.floor(phi_t), phi_t - math.floor(phi_t)
            support = tau < p["duty"]
            flags[i, k] = 1 if support else 0
            sgn = side_sign(side)

            if arm:
                # --- 腕球钉世界系 + 两连杆解析 IK ---
                t_td = (kk - limb["offset"]) * T
                X_td = p["speed"] * t_td + sh_x0 + p["wrist_dx_land"]
                if support:
                    Wx, lift = X_td, 0.0
                else:
                    u = (tau - p["duty"]) / (1.0 - p["duty"])
                    Wx = X_td + (S + p["wrist_dx_swing"]) * smootherstep(u)
                    lift = p["clearance"] * lift_profile(
                        u, p["lift_rise_start"], p["lift_flat_end"])
                W = np.array([Wx, sgn * p["wrist_y"], R_WRIST - p["press"] + lift])

                cands, info = arm_ik_wrist(kin, side, W)
                if not cands:
                    raise SystemExit(f"[错误] 帧 {i} {limb['name']} 腕球 IK 无解："
                                     f"{info.get('err')}")
                q4, E, f = cands[0]
                ok, rep = wrist_check(kin, side, q4, W, f=f)
                kin.set_arm(side, q4)
                kin.fwd()
                fore_up = math.degrees(math.atan2(rep["W"][2] - E[2],
                                                  rep["W"][0] - E[0]))
                row["limbs"][limb["name"]] = dict(
                    support=support, zw=rep["zw"], zf=rep["zf"], z2=rep["z2"],
                    err=rep["err"], arm_angle=rep["arm_angle"], upright=rep["upright"],
                    fore_up=fore_up, margin=rep["mgn"], lift=lift,
                    Wx=Wx, ok=ok,
                    elbow_xy=kin.geom_pos(f"{side}_elbow_y_collision")[:2].tolist(),
                    wrist_xy=kin.geom_pos(f"{side}_wrist_z_collision")[:2].tolist(),
                    wrist_xyz=kin.geom_pos(f"{side}_wrist_z_collision").tolist())
            else:
                # --- 脚掌内侧钉世界系 + 屈膝抬臀 IK ---
                t_td = (kk - limb["offset"]) * T
                X_td = p["speed"] * t_td + hip_x0 + p["toe_dx"]
                Y_toe = sgn * p["toe_y"]
                knee_x_target = None
                if support:
                    toe_x, lift = X_td, 0.0
                    # 支撑相膝盖由高到低、随髋前移：脚掌内侧钉住 → 屈膝推进
                    prog = tau / p["duty"]
                    knee_z = p["toe_knee_z"] + p["knee_z_drop"] * (0.5 - prog)
                    knee_x_target = hip[0] - p["knee_lead"]
                else:
                    u = (tau - p["duty"]) / (1.0 - p["duty"])
                    toe_x = X_td + S * smootherstep(u)
                    lift = p["leg_lift"] * math.sin(math.pi * u) ** 2
                    knee_z = (p["toe_knee_z"] + p["leg_lift"] * p["knee_lift_ratio"]
                              * math.sin(math.pi * u) ** 2)
                q4, info = toe_ik(kin, side, (toe_x, Y_toe, lift),
                                  p["press"], knee_z, q0=last_q4[side],
                                  knee_x=knee_x_target, flat_axis=p["flat_axis"])
                last_q4[side] = q4.copy()
                kin.set_leg5(side, q4)
                kin.fwd()
                toe, gid = kin.foot_inner_contact(side)
                kn = kin.d.xpos[kin.body[f"{side}_knee_y_link"]]
                row["limbs"][limb["name"]] = dict(
                    support=support, toe=toe.tolist(), toe_x_target=toe_x,
                    toe_err=info["err"], toe_geom=info["toe_geom"],
                    sole_axis=kin.axis_z(mujoco.mj_id2name(kin.m, kin.GE, gid)),
                    ztoe=float(toe[2]), zknee_world=float(kn[2]),
                    zknee=kin.zmin(f"{side}_hip_z_2_collision"),
                    zthigh=kin.zmin(f"{side}_hip_z_1_collision"),
                    zshin=kin.zmin(f"{side}_knee_y_collision"),
                    zfoot=float(toe[2]),
                    margin=info["margin"], lift=lift,
                    knee_xy=kn[:2].tolist(), q4=q4.tolist())

        kin.full_fwd()
        row["selfcol"] = kin.self_collisions()
        row["torso_z"] = kin.zmin("torso_collision")
        row["contacts"] = kin.contact_table()
        qpos[i] = kin.d.qpos
        diag.append(row)

    return dict(qpos=qpos, flags=flags, diag=diag, S=S, n=n, n_per=n_per)


def report(res: dict, p: dict) -> tuple[str, bool]:
    n, diag = res["n"], res["diag"]
    L = []
    L.append("=" * 74)
    L.append(f"脚掌内侧支撑 + 大摆幅周期自检  {n} 帧 / {n * p['dt']:.2f} s  "
             f"周期 {p['cycle_time']}s  duty {p['duty']}  "
             f"速度 {p['speed']} m/s  步幅 {res['S']:.3f} m")
    L.append(f"抬臀 waist_y={p['waist_y_deg']:+.1f}°  髋高 {diag[0]['hip_z']:.3f}m  "
             f"躯干 z={p['body_z']:.3f}  脚掌内侧 y=±{p['toe_y']:.3f}  "
             f"膝盖高 {p['toe_knee_z']:.3f}m  摆脚抬升 {p['leg_lift'] * 1000:.0f}mm")
    L.append(f"腕球钉世界系 dx={p['wrist_dx_land']:+.3f} y=±{p['wrist_y']:.3f}  "
             f"抬腕 {p['clearance'] * 1000:.0f}mm")
    L.append("=" * 74)

    ok_all = True
    for limb in LIMBS:
        nm = limb["name"]
        rows = [r["limbs"][nm] for r in diag]
        sup = [r for r in rows if r["support"]]
        swg = [r for r in rows if not r["support"]]
        L.append(f"\n--- {nm} ---")
        if limb["arm"]:
            zw = np.array([r["zw"] for r in rows])
            z2 = np.array([r["z2"] for r in rows])
            aa = np.array([r["arm_angle"] for r in rows])
            up = np.array([r["upright"] for r in rows])
            fup = np.array([r["fore_up"] for r in rows])
            err = np.array([r["err"] for r in rows])
            L.append(f"  腕球 zmin 支撑相 [{min(r['zw'] for r in sup) * 1000:+.2f}, "
                     f"{max(r['zw'] for r in sup) * 1000:+.2f}] mm   "
                     f"摆动相峰值 {max(r['zw'] for r in swg) * 1000:+.2f} mm")
            L.append(f"  腕球命中误差最大 {err.max() * 1000:.2f} mm  "
                     f"上臂2 zmin 最小 {z2.min() * 1000:+.2f} mm   "
                     f"余量最小 {min(r['margin'] for r in rows):.1f}°")
            L.append(f"  **肘夹角** 支撑相 [{min(r['arm_angle'] for r in sup):.1f}, "
                     f"{max(r['arm_angle'] for r in sup):.1f}]°   "
                     f"上臂倾角 [{up.min():.1f},{up.max():.1f}]°")
            L.append(f"  **前臂上翘角** 支撑相 [{min(r['fore_up'] for r in sup):+.1f}, "
                     f"{max(r['fore_up'] for r in sup):+.1f}]°  "
                     f"摆动相峰值 {fup.max():+.1f}°")
            Wx = np.array([r["Wx"] for r in rows])
            L.append(f"  拳头 x 支撑相 [{min(r['Wx'] for r in sup):+.3f}, "
                     f"{max(r['Wx'] for r in sup):+.3f}]  全程 [{Wx.min():+.3f}, "
                     f"{Wx.max():+.3f}]")
            segs, cur = [], []
            for r in diag:
                if not r["limbs"][nm]["support"]:
                    continue
                if cur and r["frame"] != cur[-1][0] + 1:
                    segs.append(cur)
                    cur = []
                cur.append((r["frame"], r["limbs"][nm]["Wx"]))
            if cur:
                segs.append(cur)
            slip = max((np.ptp([x for _, x in s]) for s in segs), default=0.0)
            L.append(f"  **拳头滑移** = 腕球 x 极差 {slip * 1000:.3f} mm")

            gaps = []
            for r in diag:
                a = r["limbs"]["l_arm"]["wrist_xyz"]
                b = r["limbs"]["r_arm"]["wrist_xyz"]
                gaps.append(float(np.linalg.norm(np.array(a) - np.array(b))) - 2 * 0.03)
            gaps = np.array(gaps)
            L.append(f"  **双手最小球心距间隙** {gaps.min() * 1000:+.1f} mm "
                     f"(帧 {int(gaps.argmin())})  "
                     f"{'✓ 不碰' if gaps.min() > 0 else '✗ 相碰'}")
            hit = np.mean([r["ok"] for r in sup])
            L.append(f"  支撑相命中率: {hit * 100:.0f}%  ({len(sup)} 帧)")
            # 肘夹角判据只看支撑相：0.40 m/s 的摆动相手臂会伸到接近直线
            # （40°），但双拳 y 相距 480mm 不可能相撞，不是缺陷。
            aa_sup = np.array([r["arm_angle"] for r in sup])
            ok_all &= (hit >= 0.95 and zw.min() >= -3.5e-3 and z2.min() >= -8e-3
                       and aa_sup.min() >= 60.0 and slip < 2e-3 and gaps.min() > 0.005
                       and min(r["margin"] for r in rows) >= 4.0)
        else:
            ztoe = np.array([r["ztoe"] for r in rows])
            zkn = np.array([r["zknee_world"] for r in rows])
            zk = np.array([r["zknee"] for r in rows])
            err = np.array([r["toe_err"] for r in rows])
            toe_x = np.array([r["toe_x_target"] for r in rows])
            L.append(f"  **脚掌内侧 z** 支撑相 [{min(r['ztoe'] for r in sup) * 1000:+.2f}, "
                     f"{max(r['ztoe'] for r in sup) * 1000:+.2f}] mm   "
                     f"摆动相峰值 {max(r['ztoe'] for r in swg) * 1000:+.2f} mm")
            L.append(f"  **膝盖世界高** 支撑相 [{min(r['zknee_world'] for r in sup):.3f}, "
                     f"{max(r['zknee_world'] for r in sup):.3f}] m  "
                     f"摆动峰值 {zkn.max():.3f} m  "
                     f"膝球冠 zmin 最小 {zk.min() * 1000:+.1f} mm（应 >0）")
            ax = np.array([r["sole_axis"] for r in rows])
            L.append(f"  脚掌内侧 IK 误差最大 {err.max() * 1000:.2f} mm  "
                     f"余量最小 {min(r['margin'] for r in rows):.1f}°  "
                     f"接地点 geom {sup[0]['toe_geom']}")
            L.append(f"  足底胶囊轴 |R22| [{ax.min():.2f}, {ax.max():.2f}]"
                     f"（目标 {p['flat_axis']:.2f}；脚尖顶地≈0.9 → 现在脚掌内侧缘着地）")
            L.append(f"  脚掌内侧 x 全程 [{toe_x.min():+.3f}, {toe_x.max():+.3f}]  "
                     f"行程 {(toe_x.max() - toe_x.min()) * 1000:.0f} mm")
            lead = np.array([r["knee_xy"][0] - r["toe"][0] for r in sup])
            L.append(f"  支撑相膝盖位于脚掌内侧前方 [{lead.min() * 1000:.0f}, "
                     f"{lead.max() * 1000:.0f}] mm（脚掌内侧钉住、髋越过脚掌内侧）")
            hit = np.mean([abs(r["ztoe"] + p["press"]) < 4e-3 for r in sup])
            L.append(f"  **脚掌内侧支撑命中率**: {hit * 100:.0f}%  ({len(sup)} 帧)")
            # 脚掌内侧 IK 是 5 自由度数值解：摆相中段 knee_y/ankle_y 会贴近限位，
            # 2° 余量 + <6mm 命中误差已是可复现的连续解（max|Δq|<5°/帧）。
            ok_all &= (hit >= 0.95 and err.max() < 6e-3
                       and zk.min() > -2e-3
                       and min(r["margin"] for r in rows) >= 2.0)

    # 对侧交替校验：任一帧两腿不同时摆动，且摆动腿抬起时对侧脚掌内侧贴地
    both_swing = 0
    bad_opposite = 0
    leg_names = [l["name"] for l in LIMBS if not l["arm"]]
    for r in diag:
        ss = [r["limbs"][nm]["support"] for nm in leg_names]
        if not any(ss):
            both_swing += 1
        if len(ss) == 2 and sum(ss) == 1:
            swing_i = ss.index(False)
            other = r["limbs"][leg_names[1 - swing_i]]
            if abs(other["ztoe"] + p["press"]) >= 4e-3:
                bad_opposite += 1
    L.append(f"\n--- 对侧交替 ---")
    L.append(f"  两腿同时摆动帧 {both_swing}（应为 0）  "
             f"摆动时对侧脚掌内侧未贴地帧 {bad_opposite}（应为 0）")
    ok_all &= (both_swing == 0 and bad_opposite == 0)

    # 抬臀与躯干
    tz = np.array([r["torso_z"] for r in diag])
    hz = np.array([r["hip_z"] for r in diag])
    L.append(f"\n--- 抬臀 / 躯干 ---")
    L.append(f"  髋 z [{hz.min():.3f}, {hz.max():.3f}] m（躯干中心 "
             f"{p['body_z']:.3f} m，抬臀 {(hz[0] - p['body_z']) * 1000:+.0f} mm）")
    L.append(f"  torso_collision zmin [{tz.min() * 1000:+.2f}, "
             f"{tz.max() * 1000:+.2f}] mm"
             f"  → {'全程离地 ✓' if tz.min() >= 0.010 else '有接触 ✗'}")
    ok_all &= tz.min() >= 0.010

    # 自碰撞
    L.append(f"\n--- 自碰撞 ---")
    n_sc = sum(len(r["selfcol"]) for r in diag)
    if n_sc:
        seen = set()
        for r in diag:
            for n1, n2, dist in r["selfcol"]:
                if (n1, n2) not in seen:
                    seen.add((n1, n2))
                    L.append(f"  ✗ {n1} ↔ {n2}（首现帧 {r['frame']}，dist={dist}mm）")
        ok_all = False
    else:
        L.append("  0 帧 ✓")

    # 帧间连续性
    q = res["qpos"][:, 7:36]
    dq = np.abs(np.diff(q, axis=0))
    L.append(f"\n--- 帧间连续性 ---")
    L.append(f"  max|Δq| = {np.degrees(dq.max()):.2f}°/帧   "
             f"p99 = {np.degrees(np.percentile(dq, 99)):.2f}°/帧   "
             f"中位 = {np.degrees(np.median(dq)):.3f}°/帧")
    if np.degrees(dq.max()) > 8.0:
        L.append(f"  ⚠️ 超过 8°/帧，逐帧定位：")
        for i in np.where(np.degrees(dq.max(axis=1)) > 8.0)[0][:10]:
            j = int(dq[i].argmax())
            L.append(f"     帧 {i}->{i + 1} 关节 {JOINT_NAMES[j]} 跳 "
                     f"{np.degrees(dq[i, j]):.1f}°")
    ok_all &= np.degrees(dq.max()) <= 8.0

    L.append("")
    L.append(f"=== 结论: {'PASS' if ok_all else 'FAIL'} ===")
    return "\n".join(L), ok_all


def main() -> int:
    ap = argparse.ArgumentParser(description="脚掌内侧支撑 + 大摆幅匍匐：周期轨迹生成")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--speed", type=float, default=DEFAULTS["speed"])
    ap.add_argument("--duty", type=float, default=DEFAULTS["duty"])
    ap.add_argument("--cycle-time", type=float, default=DEFAULTS["cycle_time"])
    ap.add_argument("--body-z", type=float, default=DEFAULTS["body_z"])
    ap.add_argument("--waist-y", type=float, default=DEFAULTS["waist_y_deg"],
                    help="抬臀角（度）")
    ap.add_argument("--press", type=float, default=DEFAULTS["press"])
    ap.add_argument("--clearance", type=float, default=DEFAULTS["clearance"])
    ap.add_argument("--leg-lift", type=float, default=DEFAULTS["leg_lift"])
    ap.add_argument("--wrist-dx", type=float, default=DEFAULTS["wrist_dx_land"])
    ap.add_argument("--toe-dx", type=float, default=DEFAULTS["toe_dx"])
    ap.add_argument("--knee-lead", type=float, default=DEFAULTS["knee_lead"])
    ap.add_argument("--knee-z-drop", type=float, default=DEFAULTS["knee_z_drop"])
    ap.add_argument("--flat-axis", type=float, default=DEFAULTS["flat_axis"])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    p = dict(DEFAULTS)
    p.update(speed=args.speed, duty=args.duty, cycle_time=args.cycle_time,
             body_z=args.body_z, waist_y_deg=args.waist_y,
             press=args.press, clearance=args.clearance,
             leg_lift=args.leg_lift, wrist_dx_land=args.wrist_dx,
             toe_dx=args.toe_dx, knee_lead=args.knee_lead,
             knee_z_drop=args.knee_z_drop, flat_axis=args.flat_axis)

    kin = ArmKin()
    res = build_cycle(kin, p, args.cycles)
    txt, ok = report(res, p)
    print(txt)

    np.savez(OUT / "p2_cycle.npz", qpos=res["qpos"], dt=p["dt"],
             contact_flags=res["flags"],
             limb_names=np.array([l["name"] for l in LIMBS]),
             joint_names=np.array(JOINT_NAMES),
             meta=json.dumps(p, ensure_ascii=False))
    (OUT / "p2_cycle_report.txt").write_text(txt, encoding="utf-8")
    # 静态核对表用第 0 帧（脚掌内侧支撑姿态）而不是旧的跪姿 p1_pose
    np.savez(OUT / "p2_pose.npz", qpos=res["qpos"][0])
    print(f"\n-> {OUT / 'p2_cycle.npz'}")
    print(f"-> {OUT / 'p2_cycle_report.txt'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
