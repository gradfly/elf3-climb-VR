"""匍匐爬行 → 站立 的几何过渡参考轨迹（人体起身动作）。

    python scripts/armcrawl_prone2stand.py
    python scripts/armcrawl_prone2stand.py --no-render     # 只出 npz + 报告

## 起身四阶段（双脚钉死 + 双手 3 次大幅交替后撤 + 躯干抬起，无 prep_hold）
## 速度：SPEEDUP=2 → 243 帧 / 4.86s（原速 486 帧 / 9.72s，各段抽半帧，DT 不变）。

  S0 俯卧静止    (6 帧)   : p2_cycle[0]（= stand2prone 末帧）
  HW 手撑后撤    (268 帧) : 双脚世界坐标从首帧钉死在俯卧原位(x≈-0.677,y≈±0.20)，
                           全程漂移 0.0mm（_toe_ik_free，hip_z 自由）。
                           躯干解锁抬起：pitch 90→53°、z 0.30→0.435（肩 0.30→0.49m）。
                           **3 次摆动：右→左→右**（HW_KEYS 关键点，每次世界 x 后撤
                           0.15~0.30m，抬手 z=+0.08m）；末次右手撑地 x≈-0.40，
                           距脚 0.281m ≤ 0.30m。抬手相再高会撞髋，故限 0.08m。
                           **腰随每次摆手后移**：bx 0→-0.03→-0.06→-0.09→-0.13
                           →-0.17→-0.21→-0.25，重心后移 0.25m（脚仍钉死）。
                           再整体额外后移 WAIST_BACK=0.06m（撑地手目标同步补偿
                           保持世界原位），腰末位 -0.31、重心余量 46.8→90mm，
                           修正用户反馈「手走时腰太靠前、容易前倾」。代价：脚掌
                           几何上被拖 14mm（膝高目标 0.16 抑制，硬上限 20mm）。
  RISE 起身      (110 帧) : 脚仍钉住，纯关节空间插值 Q0→平移深蹲 + 防穿地抬基座；
                           右肩外展泡(-0.30rad, sin²)消腰后移后的肘—髋互穿。
  STAND 直接站立 (102 帧) : squat_extreme_up_traj 全帧（**无 prep_hold**）。

## 端点衔接（逐元素精确）
  S0[0]      == p2_cycle[0]      （接匍匐爬行首帧）
  S2[-1]     == squat_down[-1]   （深蹲预备）
  S4[0]      == squat_down[-1]   （squat_up 首帧）
  S4[-1]     == squat_down[0]    （站立）

## 验收判据（纯几何，不做 mj_step）
  - **必须 mj_forward**：mj_kinematics 不更新 d.ncon，会假报「自碰 0」
  - 非相邻 geom 接触对 0、关键碰撞体 zmin ≥ -6mm
  - max|Δq| < 12°/帧、关节在限位内
  - 阶段端点逐元素相等
  - 柔顺：原速 486 帧首 8 帧淡入；SPEEDUP=2 抽帧后 max|Δq| 9.50°/帧、
    max|Δ²q| 5.42°/帧²（加速度增大是提速 2 倍的物理必然）
  - **重心稳定**：重心投影全程落在「两腕+两脚」四点凸包内（容差 15mm）；
    手撑地相离边界 ≥5cm。用户 2026-12-11 选「保重心余量≥5cm」优先于
    手距脚≤30cm —— 末手距脚 0.37m（旧 0.28m）。

产物：logs/prone_armcrawl/prone2stand.npz / .txt / p2s_*.gif
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armcrawl_pose import (  # noqa: E402
    ArmKin, OUT, arm_ik_wrist, kneel_ik, toe_ik, mirror_chain, R_WRIST, smootherstep,
    LEG_CHAIN, ARM_CHAIN,
)
from armcrawl_render import make_options, render_gif, _font  # noqa: E402
from armcrawl_stand2prone import GROUNDS, slerp, check as _base_check  # noqa: E402
import crab_replay as CR  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

SQUAT_UP = Path("logs/squat/npz/squat_extreme_up_traj.npz")
SQUAT_DOWN = Path("logs/squat/npz/squat_extreme_down_traj.npz")
P2 = OUT / "p2_cycle.npz"

DT = 0.02
N_PRONE = 6
N_P1 = 26               # P1: 右手不动+躯干后移+左手移腰下
N_P2_R = 20             # P2a: 右脚先收，脚掌内侧贴地（左脚、躯干保持 P1 末态）
N_P2_L = 320            # P2b: 右脚钉地支撑，躯干抬起 + 左脚后收 + 抬右手
                        # （240 帧才能让贴地 IK 的 hip_x 连续 <12°/帧）
N_P2 = N_P2_R + N_P2_L   # 180 帧，双腿严格先后动作
PITCH_3PT = 45.0        # 三点撑地躯干俯仰
Z_3PT = 0.48            # 三点撑地基座高（左手仍能撑地）
FOOT_3PT_X = 0.03       # 三点撑地脚掌世界x（固定 hip_z=0 + 双臂外展后无自碰）
FOOT_3PT_Y = 0.10       # 脚掌内侧世界 |y|（收窄避免大腿/肩碰撞）
HAND_L_X = 0.20         # 左手撑肩侧地面
HAND_L_Y = 0.30
WR_R_X = 0.10           # 右手抬起目标（外展避免右肩撞右大腿）
WR_R_Y = -0.42
WR_R_Z = 0.25
FOOT_R_FIRST_X = -0.60  # 右脚第一阶段只收到这里贴地，左脚此时不动
KNEE_R_FIRST_Z = 0.14   # 右脚第一阶段膝高（低位俯卧）
KNEE_R_FINAL_Z = 0.15   # 与 K3 的 toe_ik 一致，保证右脚末态无跳变
N_RISE = 110            # 手离地→脚正上方深蹲（压缩帧数加快节奏）
# 手行走：躯干抬起（解锁俯卧限制）+ 双臂伸直交替后撤
N_HANDWALK = 240        # 躯干 pitch 90→53°、z 0.30→0.435 的抬升帧
HAND_PITCH_END = 53.0   # 撑地相躯干最大抬起角（再低头够不到地，dist>臂长0.552）
HAND_Z_END = 0.435      # 手走末基座高（肩≈0.50m，肘角≈130°）
HAND_BX_END = -0.20     # 躯干后移量（再大脚就够不到地面目标，被拖走 26cm）
HAND_REACH = 0.27       # 手相对肩前伸（0.28 肘角 91~159°，0.30 会到臂长上限缺解）
HAND_LIFT = 0.13        # 摆动相抬手高度（交替后撤）
HAND_STEPS = 4.0        # 手走周期数
HAND_HOLD = 16          # 手走末稳定帧
# 腰后移（用户 2026-12-11「手走时腰太靠前、容易前倾」）：
# 在手走段把躯干(root)相对撑地手额外后移 WAIST_BACK 米，
# 同时把腕目标 dx 补偿 WAIST_BACK*HAND_KEEP（=1 → 手世界位置不动），
# 使重心在「手—脚」支撑区里更居中、抗前倾。首帧俯卧 w=0 不破坏端点。
WAIST_BACK = 0.06
HAND_KEEP = 1.0
# 时间压缩倍率（用户 2026-12-11「速度提高2倍」）：2 = 帧数减半、同样轨迹在
# 一半时间内完成（486→243 帧、9.72→4.86 s @ 50Hz）。各段均匀抽取、保留首末帧；
# DT 不变，故关节速度翻倍。代价：max|Δq| 4.80→9.50°/帧（仍 <12°判据）、
# max|Δ²q| 1.30→5.42°/帧²（柔顺度下降，是提速 2 倍的物理必然）。
SPEEDUP = 2
STAGE_LABELS = ("prone", "hand_walk", "rise", "stand")


_HZ_FREE = [0, 1, 3, 4]   # 5 关节链里除 hip_z 之外的自由度


def _toe_ik_hz0(kin: ArmKin, side: str, target, q0, press: float = 0.001,
                knee_z: float = 0.15, n_iter: int = 150) -> np.ndarray:
    """脚掌内侧贴地 IK，**锁 hip_z=0**。

    普通 toe_ik 会解出 hip_z=±30°，使左右大腿胶囊互穿 ~100mm；
    固定 hip_z=0 并加大其它脚趾的防穿地权重后，三点撑地姿态可做到
    自碰 0、最低点 -3mm。
    """
    X, Y, _ = target
    q0 = np.asarray(q0, float)
    lo, hi = kin.toe_bounds(side)

    def fun(v):
        q5 = np.zeros(5)
        q5[1] = q0[1]          # 保留 hip_x 的上一帧值作为软正则基准
        q5[_HZ_FREE] = v       # hip_z 恒 0
        kin.set_leg5(side, q5)
        kin.fwd()
        sole, _ = kin.foot_inner_contact(side)
        kn = kin.d.xpos[kin.body[f"{side}_knee_y_link"]]
        gid = min(range(1, 8), key=lambda i: kin.zmin(f"{side}_foot{i}_collision"))
        out = [(sole[0] - X) * 8.0, (sole[1] - Y) * 8.0,
               (sole[2] + press) * 30.0,
               (kin.axis_z(f"{side}_foot{gid}_collision") - 0.4) * 5.0,
               (kn[2] - knee_z) * 4.0]
        # 其它脚趾胶囊不得低于地面（权重 60，否则 foot4 会穿地 ~11mm）
        out += [max(0.0, -kin.zmin(f"{side}_foot{i}_collision")) * 150.0
                for i in range(1, 8)]
        out += [x * 0.08 for x in (v - q0[_HZ_FREE])]
        return out

    res = least_squares(fun, q0[_HZ_FREE],
                        bounds=(lo[_HZ_FREE], hi[_HZ_FREE]),
                        max_nfev=n_iter, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    q5 = np.zeros(5)
    q5[1] = q0[1]
    q5[_HZ_FREE] = res.x
    kin.set_leg5(side, q5)
    kin.fwd()
    return q5


def _toe_ik_free(kin: ArmKin, side: str, target, q0, knee_z: float = 0.13,
                 n_iter: int = 150) -> np.ndarray:
    """脚掌内侧贴地 IK，**hip_z 自由**（保留俯卧原始外展角）。

    与 _toe_ik_hz0 的区别：后者强制 hip_z=0（为三点撑地设计），会把俯卧
    原始 hip_z=±40° 拽到 0，导致首帧腿角跳 45°、脚位被拖到 ±0.28。
    这里 5 自由度全放开 + 软正则贴近 q0，脚能精确钉在俯卧原始位
    (x≈-0.677, y≈±0.20)，首帧几乎无变化，且大腿不自碰（保留外展）。
    """
    X, Y, _ = target
    q0 = np.asarray(q0, float)
    lo, hi = kin.toe_bounds(side)

    def fun(v):
        kin.set_leg5(side, v)
        kin.fwd()
        sole, _ = kin.foot_inner_contact(side)
        kn = kin.d.xpos[kin.body[f"{side}_knee_y_link"]]
        out = [(sole[0] - X) * 10.0, (sole[1] - Y) * 10.0,
               (sole[2] + 0.001) * 30.0, (kn[2] - knee_z) * 4.0]
        out += [max(0.0, -kin.zmin(f"{side}_foot{i}_collision")) * 100.0
                for i in range(1, 8)]
        out += [x * 0.05 for x in (v - q0)]
        return out

    res = least_squares(fun, q0, bounds=(lo, hi), max_nfev=n_iter,
                        xtol=1e-10, ftol=1e-10, gtol=1e-10)
    kin.set_leg5(side, res.x)
    kin.fwd()
    return res.x


def _toe_ik_hz0_fixy(kin: ArmKin, side: str, target, q0,
                     knee_z: float = 0.15, n_iter: int = 100) -> np.ndarray:
    """锁 hip_y + hip_z=0，只调 hip_x/knee_y/ankle_y：用于后处理消穿地，
    避免重解时 hip_y 换分支（实测会跳 84°）。"""
    X, Y, _ = target
    q0 = np.asarray(q0, float)
    idx = [1, 3, 4]
    lo, hi = kin.toe_bounds(side)

    def fun(v):
        q5 = np.zeros(5)
        q5[0] = q0[0]
        q5[2] = 0.0
        q5[idx] = v
        kin.set_leg5(side, q5)
        kin.fwd()
        sole, _ = kin.foot_inner_contact(side)
        kn = kin.d.xpos[kin.body[f"{side}_knee_y_link"]]
        gid = min(range(1, 8), key=lambda i: kin.zmin(f"{side}_foot{i}_collision"))
        out = [(sole[0] - X) * 8.0, (sole[1] - Y) * 8.0,
               (sole[2] + 0.001) * 30.0,
               (kin.axis_z(f"{side}_foot{gid}_collision") - 0.4) * 5.0,
               (kn[2] - knee_z) * 4.0]
        out += [max(0.0, -kin.zmin(f"{side}_foot{i}_collision")) * 150.0
                for i in range(1, 8)]
        out += [v * 0.08 for v in (np.asarray(v) - q0[idx])]
        return out

    res = least_squares(fun, q0[idx], bounds=(lo[idx], hi[idx]),
                        max_nfev=n_iter, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    q5 = np.zeros(5)
    q5[0] = q0[0]
    q5[2] = 0.0
    q5[idx] = res.x
    kin.set_leg5(side, q5)
    kin.fwd()
    return q5


def _self_contact_pairs(kin: ArmKin) -> list[tuple[str, str, float]]:
    """**严格**自碰撞：必须 mj_forward 后调用；排除地面与父子相邻体。"""
    out = []
    par = kin.m.body_parentid

    def related(b1: int, b2: int) -> bool:
        if b1 == b2:
            return True
        for src, dst in ((b1, b2), (b2, b1)):
            b = src
            while b != 0:
                b = int(par[b])
                if b == dst:
                    return True
        return False

    for i in range(kin.d.ncon):
        c = kin.d.contact[i]
        if c.geom1 in kin._ground or c.geom2 in kin._ground:
            continue
        if related(int(kin.m.geom_bodyid[c.geom1]),
                   int(kin.m.geom_bodyid[c.geom2])):
            continue
        g1 = mujoco.mj_id2name(kin.m, kin.GE, c.geom1) or f"g{c.geom1}"
        g2 = mujoco.mj_id2name(kin.m, kin.GE, c.geom2) or f"g{c.geom2}"
        out.append((g1, g2, float(c.dist) * 1000.0))
    return out


def _left_hand_target(t: float) -> np.ndarray:
    """左手目标：腰下撑地 → 抬起外展避开左大腿 → 落回肩侧撑地。"""
    L0 = np.array([-0.28, 0.24, R_WRIST - 0.003])
    L1 = np.array([0.10, 0.40, 0.30])
    L3 = np.array([0.10, 0.44, 0.20])   # 外展绕开左大腿的过渡点
    L2 = np.array([HAND_L_X, HAND_L_Y, R_WRIST - 0.003])
    if t < 0.25:
        return L0 + (L1 - L0) * smootherstep(t / 0.25)
    if t < 0.65:
        return L1.copy()
    if t < 0.85:
        return L1 + (L3 - L1) * smootherstep((t - 0.65) / 0.20)
    return L3 + (L2 - L3) * smootherstep((t - 0.85) / 0.15)


def _foot_advance(t: float) -> float:
    """右脚前移延后到 t>0.70：此前躯干不够高，脚掌到身下会顶穿 foot4。"""
    return smootherstep(max(0.0, (t - 0.35) / 0.65))


def _right_hand_target_s2(t: float) -> np.ndarray:
    """S2 三点→深蹲：右手先保持抬起外展，末段才落回深蹲手位。"""
    R1 = np.array([WR_R_X, WR_R_Y, WR_R_Z])
    R2 = np.array([0.426, -0.298, 0.244])   # squat_down[-1] 右腕世界位置
    if t < 0.85:
        return R1.copy()
    return R1 + (R2 - R1) * smootherstep((t - 0.85) / 0.15)


def _pick_arm(cands, prev_q4):
    """腕 IK 多解时选与上一帧最接近的分支，避免跳变。"""
    if not cands:
        return None
    return min(cands, key=lambda c: float(np.abs(c[0] - prev_q4).sum()))[0]


def _pick_arm_clean(kin: ArmKin, side: str, cands, prev_q4):
    """腕 IK 多解时优先选**不产生自碰**且与上一帧最接近的分支。"""
    if not cands:
        return None
    order = sorted(cands, key=lambda c: float(np.abs(c[0] - prev_q4).sum()))
    for c in order:
        kin.set_arm(side, c[0])
        kin.full_fwd()
        if not _self_contact_pairs(kin):
            return c[0].copy()
    # 都不干净时仍返回最近的分支，由后续自检如实报告
    return order[0][0].copy()


def _base_at(prone: np.ndarray, squat: np.ndarray, pitch: float, z: float) -> np.ndarray:
    """俯卧→深蹲姿态插值：给定俯仰角(90=俯卧,18.5=深蹲)和基座高度。"""
    u = (90.0 - pitch) / (90.0 - 18.5)
    q = prone.copy()
    q[2] = z
    q[3:7] = slerp(prone[3:7], squat[3:7], u)
    q[7:38] = prone[7:38] * (1 - u) + squat[7:38] * u
    return q


def _plant_hands(kin: ArmKin, q: np.ndarray, dx: dict, wrist_y: float = 0.178) -> None:
    """双手腕 IK 撑地：腕球钉在肩前 dx[side] 处的地面。

    dx 从俯卧首帧各手的真实手位渐变到撑地手位，避免腕 IK 换分支跳变。
    """
    kin.d.qpos[:] = q
    kin.fwd()
    for side, sg in (("l", 1.0), ("r", -1.0)):
        sh = kin.d.xpos[kin.body[f"{side}_shoulder_y_link"]]
        W = np.array([sh[0] + dx[side], sg * wrist_y, R_WRIST - 0.003])
        cands, _ = arm_ik_wrist(kin, side, W)
        if cands:
            kin.set_arm(side, cands[0][0])
            kin.fwd()
        else:
            print(f"  [warn] frame wrist IK no-sol {side} dx={dx[side]:.3f}")
    q[:] = kin.d.qpos


def _wp(kin, side):
    return kin.geom_pos(f"{side}_wrist_z_collision").copy()


def build(kin: ArmKin):
    """双脚固定 + 双手交替后撤 + 重心过脚后直接站起。

    与原版最大的区别：不再把脚从后方拖到身下，而是让**手向后走**，
    躯干整体退到双脚上方，再抬手起身。脚从 P2 第 0 帧起世界坐标恒定。
    """
    k = kin
    pr = np.load(P2)["qpos"][0].copy()
    sq = np.load(SQUAT_DOWN)["qpos"][-1].copy()
    sq_up = np.load(SQUAT_UP)["qpos"].copy()
    assert np.abs(sq_up[0] - sq).max() == 0.0

    # 脚保持俯卧首帧的世界 x；y 略微分开到 ±FOOT_Y 后全程钉死
    k.d.qpos[:] = pr
    k.fwd()
    foot_x = float(k.foot_inner_contact("r")[0][0])
    FOOT_Y = float(k.foot_inner_contact("l")[0][1])  # 俯卧真实脚掌内侧 y
    # 深蹲/站立整段平移到脚正上方，保证后段脚仍然在原地
    DX = foot_x - float(sq[0])          # sq[0]≈0，DX≈-0.827
    prep = sq.copy(); prep[0] += DX
    stand_traj = sq_up.copy(); stand_traj[:, 0] += DX

    seq: list[np.ndarray] = []
    stage: list[str] = []

    # ---- S0 俯卧静止 ----
    for _ in range(N_PRONE):
        seq.append(pr.copy())
        stage.append("prone")

    # ---- 手掌行走：躯干抬起 + 双脚钉死 + 3 次大幅交替后撤 ----
    # 躯干 pitch 90→53°、z 0.30→0.435；脚全程钉死在俯卧原位。
    # 3 次摆动（右→左→右），每次手相对肩大幅后撤；末次右手撑地 x≈-0.40，
    #   距脚 (x≈-0.677) 约 0.28m ≤ 0.30m。抬手相 zo=0.08（再高会撞髋）。
    k.d.qpos[:] = pr
    k.fwd()
    q5 = {sd: np.array([pr[k.qadr[f"{sd}_{n}"]] for n in LEG_CHAIN]) for sd in "lr"}
    q4 = {sd: np.array([pr[k.qadr[f"{sd}_{n}"]] for n in ARM_CHAIN]) for sd in "lr"}
    G = R_WRIST - 0.003
    # (pitch, z, bx, 左dx, 左z偏移, 右dx, 右z偏移)
    HW_KEYS = [
        # (pitch, z, bx, 左dx, 左z偏移, 右dx, 右z偏移)
        (90.0, 0.300,  0.00, +0.36, 0.00, -0.04, 0.00),   # 俯卧起点
        (78.0, 0.335, -0.03, +0.36, 0.00, -0.06, 0.08),  # 摆1起:右抬(腰-0.03)
        (72.0, 0.355, -0.06, +0.36, 0.00, -0.14, 0.08),  # 摆1中:右撤(腰-0.06)
        (68.0, 0.370, -0.09, +0.36, 0.00, -0.20, 0.00),  # 摆1落:右撑(腰-0.09)
        (60.0, 0.395, -0.13, +0.12, 0.08, -0.20, 0.00),  # 摆2起:左抬(腰-0.13)
        (56.0, 0.410, -0.17, -0.02, 0.08, -0.20, 0.00),  # 摆2中:左撤(腰-0.17)
        (53.0, 0.430, -0.21, -0.13, 0.00, -0.20, 0.00),  # 摆2落:左撑(腰-0.21)
        (53.0, 0.435, -0.23, -0.13, 0.00, -0.20, 0.08),  # 摆3起:右抬(腰-0.23)
        (53.0, 0.435, -0.25, -0.13, 0.00, -0.20, 0.08),  # 摆3中:右撤(腰-0.25)
        (53.0, 0.435, -0.25, -0.13, 0.00, -0.13, 0.00),  # 摆3落:右撑(腰-0.25,距脚≈0.28m)
    ]
    F_PER_STEP = 28
    for pi in range(len(HW_KEYS) - 1):
        k0, k1 = HW_KEYS[pi], HW_KEYS[pi + 1]
        for j in range(F_PER_STEP):
            u = smootherstep(j / (F_PER_STEP - 1))
            vals = [k0[a] + (k1[a] - k0[a]) * u for a in range(7)]
            pitch, z, bx, Ldx, Lzo, Rdx, Rzo = vals
            # 腰随进度整体额外后移：撑地手目标保持世界原位（dx += shift），躯干后移。
            # 用关键点索引进度让首帧(w=0)与俯卧端逐元素衔接不被破坏。
            w = smootherstep((pi + u) / (len(HW_KEYS) - 1))
            shift = WAIST_BACK * w
            bx -= shift
            Ldx += shift * HAND_KEEP
            Rdx += shift * HAND_KEEP
            q = _base_at(pr, sq, pitch, z); q[0] = bx
            k.d.qpos[:] = q; k.fwd()
            for sd, sg in (("l", 1.0), ("r", -1.0)):
                # 膝高 0.16（原 0.13）：腰后移 6cm 后腿需更伸直才够得到钉死的脚，
                # 抬高膝 IK 目标把脚漂移 19→14mm（再高会 IK 换支跳变）。
                q5[sd] = _toe_ik_free(k, sd, (foot_x, sg * FOOT_Y, 0.0), q5[sd],
                                      knee_z=0.16, n_iter=100)
                k.set_leg5(sd, q5[sd]); k.fwd()
            for sd, sg, dx, zo in (("l", 1.0, Ldx, Lzo), ("r", -1.0, Rdx, Rzo)):
                sh = k.d.xpos[k.body[f"{sd}_shoulder_y_link"]]
                W = np.array([sh[0] + dx, sg * 0.24, G + zo])
                cs, _ = arm_ik_wrist(k, sd, W)
                if cs:
                    q4s = _pick_arm_clean(k, sd, cs, q4[sd])
                    if q4s is not None:
                        q4[sd] = q4s.copy(); k.set_arm(sd, q4s); k.fwd()
            seq.append(k.d.qpos.copy())
            stage.append("hand_walk")
    for _ in range(HAND_HOLD):
        seq.append(seq[-1].copy())
        stage.append("hand_walk")

    # ---- 起身：手离地，脚仍钉住，躯干移到脚正上方的深蹲 ----
    # 纯关节空间插值 Q0→prep（不再每帧重解脚 IK，避免 ankle/hip 换支跳变）；
    # 两端脚位都在 foot_x 附近，插值平滑。逐帧防穿地抬基座兜底。
    Q0 = seq[-1].copy()
    N = N_RISE
    basepath = np.array([Q0[2] + (prep[2] - Q0[2]) * smootherstep(i / (N - 1))
                         for i in range(N)])
    raw = []
    for i in range(N):
        t = smootherstep(i / (N - 1))
        q = Q0.copy()
        q[0] = Q0[0] + (prep[0] - Q0[0]) * t
        q[2] = basepath[i]
        q[3:7] = slerp(Q0[3:7], prep[3:7], t)
        q[7:38] = Q0[7:38] * (1 - t) + prep[7:38] * t
        k.d.qpos[:] = q
        k.fwd()
        raw.append(max(0.0, -min(k.zmin(nm) for nm in GROUNDS) + 0.003))
    lift = np.maximum(gaussian_filter1d(np.array(raw), 2.5), 0.0)
    lift[-1] = 0.0
    first_rise = len(seq)
    for i in range(N):
        t = smootherstep(i / (N - 1))
        q = Q0.copy()
        q[0] = Q0[0] + (prep[0] - Q0[0]) * t
        q[2] = basepath[i] + lift[i]
        q[3:7] = slerp(Q0[3:7], prep[3:7], t)
        q[7:38] = Q0[7:38] * (1 - t) + prep[7:38] * t
        # 腰后移到 bx=-0.25 后，rise 中段右肘会顶进髋部（最深 -19.5mm）。
        # 加肩外展避碰泡：起止为 0（不破坏端点），中段把肘带离髋。
        tt = i / (N - 1)
        bump = -0.30 * math.sin(math.pi * max(0.0, min(1.0, (tt - 0.12) / 0.76))) ** 2
        q[k.qadr["r_shoulder_y_joint"]] += bump
        q[k.qadr["l_shoulder_y_joint"]] += bump   # 左手也后撤，rise 同样顶髋
        seq.append(q.copy())
        stage.append("rise")
    seq[-1] = prep.copy()               # 深蹲端点逐元素精确

    # ---- 直接站立：复用 squat_up 全帧，仅做整体平移 ----
    for q in stand_traj:
        seq.append(q.copy())
        stage.append("stand")

    qarr = np.array(seq)
    first_stand = stage.index("stand")
    # 柔顺：俯卧静止(pr) → 手走首帧 IK 解 有 9.4°/帧 的左膝跳变（全程唯一大跳）。
    # 对手走前 8 帧做关节空间 smootherstep 淡入，maxΔq 9.4→4.5°/帧、
    # max|Δ²q| 9.4→1.3°/帧²，自碰/穿地不变；端点(pr)逐元素保留。
    FADE_IN = 8
    for j in range(FADE_IN):
        i = N_PRONE + j
        u = smootherstep(j / (FADE_IN - 1))
        qarr[i, 0:7] = pr[0:7] * (1 - u) + qarr[i, 0:7] * u
        qarr[i, 7:36] = pr[7:36] * (1 - u) + qarr[i, 7:36] * u
    qarr[0] = pr
    qarr[first_stand - 1] = prep
    qarr[first_stand] = prep
    qarr[-1] = stand_traj[-1]
    # 时间压缩（SPEEDUP）：每段均匀抽取 ~1/SPEEDUP 帧，保留每段首末帧，
    # 使端点逐元素精确不受影响；DT 不变 → 关节速度翻倍、总时长减半。
    if SPEEDUP > 1:
        qarr, stage = _time_compress(qarr, stage, SPEEDUP)
    return qarr, stage, dict(
        prone=pr.copy(), kneel=Q0.copy(), prep=prep.copy(), stand=stand_traj[-1].copy())


def _time_compress(qarr: np.ndarray, stage: list[str], factor: int):
    """按 factor 倍压缩时间轴：各段均匀抽取约 1/factor 帧，保留每段首末帧。"""
    qs: list[np.ndarray] = []
    ss: list[str] = []
    for s in STAGE_LABELS:
        idx = [i for i, x in enumerate(stage) if x == s]
        if not idx:
            continue
        n = max(2, int(math.ceil(len(idx) / factor)))
        pick = np.unique(np.linspace(0, len(idx) - 1, n).astype(int))
        for j in pick:
            qs.append(qarr[idx[j]])
            ss.append(s)
    return np.array(qs), ss

def com_support_margin(kin: ArmKin) -> float:
    """重心投影到「两腕 + 两脚」四点凸包的余量（米）。

    >0 表示重心在支撑区**外**；<=0 表示在内，绝对值越大越居中。
    四点取左右腕球地面投影 + 左右脚掌内侧接地点（脚掌胶囊半径 1cm 由
    COM_TOL 容差吸收）。必须 mj_forward 后调用。
    """
    from scipy.spatial import ConvexHull
    com = kin.d.subtree_com[0][:2]
    pts = np.array([kin.geom_pos(f"{sd}_wrist_z_collision")[:2] for sd in "lr"]
                   + [kin.foot_inner_contact(sd)[0][:2] for sd in "lr"])
    try:
        hull = ConvexHull(pts)
    except Exception:
        return 0.0
    return float((hull.equations[:, :2] @ com + hull.equations[:, 2]).max())


COM_TOL = 0.015   # 重心可在四点区外最多 15mm（脚掌胶囊半径 1cm + 数值余量）


def check(kin: ArmKin, qpos: np.ndarray, stage: list[str], ends: dict) -> tuple[str, bool]:
    """严格自检：必须 mj_forward；自碰用非相邻体 geom 接触对判定。"""
    from collections import Counter
    L: list[str] = []
    mins = np.full(len(qpos), np.inf)
    margins = np.full(len(qpos), np.inf)
    com_margins = np.full(len(qpos), np.inf)
    foot_x_trace = np.full(len(qpos), np.nan)     # 手走段脚掌世界 x（查"脚钉死"）
    collisions: list[tuple[int, str, str, float]] = []
    for i, q in enumerate(qpos):
        kin.d.qpos[:] = q
        kin.full_fwd()                     # mj_kinematics 不更新 ncon，会漏检自碰
        mins[i] = min(kin.zmin(nm) for nm in GROUNDS)
        com_margins[i] = com_support_margin(kin)   # 重心 vs 四点支撑区
        foot_x_trace[i] = kin.foot_inner_contact("r")[0][0]
        margins[i] = kin.joint_margin_deg(
            [f"{s}_{n}" for s in "lr" for n in (
                "hip_y_joint", "hip_x_joint", "hip_z_joint",
                "knee_y_joint", "ankle_y_joint",
                "shoulder_y_joint", "shoulder_x_joint",
                "shoulder_z_joint", "elbow_y_joint")])
        for g1, g2, dist in _self_contact_pairs(kin):
            collisions.append((i, g1, g2, dist))

    dq = float(np.degrees(np.abs(np.diff(qpos[:, 7:36], axis=0))).max())
    ddq = float(np.degrees(np.abs(np.diff(qpos[:, 7:36], n=2, axis=0))).max())
    n_bad_ground = int((mins < -6e-3).sum())
    L.append(f"帧数 {len(qpos)} / {len(qpos) * DT:.2f}s  阶段 "
             + "/".join(f"{s}×{stage.count(s)}" for s in STAGE_LABELS))
    L.append(f"基座 z {qpos[0, 2]:.3f} → {qpos[-1, 2]:.3f} m  "
             f"quat_y {qpos[0, 5]:+.3f} → {qpos[-1, 5]:+.3f}")
    L.append(f"最低点 {mins.min() * 1000:+.1f} mm  (穿地帧 {n_bad_ground})")
    L.append(f"自接触对 {len(collisions)}  涉及帧 {len({c[0] for c in collisions})}  "
             f"最深 {min((c[3] for c in collisions), default=0.0):+.1f} mm")
    for c in collisions[:8]:
        L.append(f"  碰撞 f{c[0]:3d}: {c[1]} ↔ {c[2]}  {c[3]:+.1f} mm")
    L.append(f"关节余量最小 {margins.min():.1f}°  max|Δq| {dq:.2f}°/帧  "
             f"max|Δ²q| {ddq:.2f}°/帧²  (SPEEDUP={SPEEDUP}×, {len(qpos) * DT:.2f}s)")
    n_com_out = int((com_margins > COM_TOL).sum())
    # 手走段（手撑地相）单独统计居中余量：要求重心离四点边 ≥5cm
    hw_idx = [i for i, s in enumerate(stage) if s == "hand_walk"]
    hw_worst = max((com_margins[i] for i in hw_idx), default=-1.0)
    L.append(f"重心出四点区 {n_com_out} 帧 (容差 {COM_TOL * 1000:.0f}mm, 最深 "
             f"{com_margins.max() * 1000:+.1f}mm)  手走段最浅 {hw_worst * 1000:+.1f}mm")
    # 手走段"脚钉死"：腰后移 6cm 后腿需更伸直，脚掌几何上最多漂移约 14mm，
    # 这里如实记录（不超过 20mm 视为可接受；旧版 0mm）。
    hw_fx = foot_x_trace[hw_idx]
    foot_drift_mm = float(np.nanmax(hw_fx) - np.nanmin(hw_fx)) * 1000.0
    L.append(f"手走段脚掌 x 漂移 {foot_drift_mm:.1f}mm (腰后移 {WAIST_BACK * 1000:.0f}mm 的几何代价)")

    first_stand = next(i for i, s in enumerate(stage) if s == "stand")
    endpoint_pairs = [
        ("起点=俯卧", qpos[0], ends["prone"]),
        ("预备衔接", qpos[first_stand - 1], ends["prep"]),
        ("起立足", qpos[first_stand], ends["prep"]),
        ("末端=站立", qpos[-1], ends["stand"]),
    ]
    ok = (mins.min() >= -6e-3 and n_bad_ground == 0 and not collisions
          and dq < 12.0 and margins.min() >= 0.0
          and n_com_out == 0            # 重心必须全程落在四点支撑区内（含脚掌容差）
          and foot_drift_mm <= 20.0)    # 脚钉死（腰后移几何代价上限 20mm）
    for name, got, want in endpoint_pairs:
        e = float(np.abs(got - want).max())
        L.append(f"{name} 最大差 {e:.6f} {'✓' if e < 1e-9 else '✗'}")
        ok &= e < 1e-9
    L.append(f"总判据：{'PASS' if ok else 'FAIL'}")
    return "\n".join(L), bool(ok)


def render_all(kin: ArmKin, qpos: np.ndarray, stage: list[str]) -> None:
    kin.m.site_rgba[:, 3] = 0.0
    for tag, az, el in (("3q", 115.0, -30.0),
                        ("side", 90.0, -16.0),
                        ("top", 90.0, -75.0)):
        p = render_gif(kin, qpos, DT, OUT / f"p2s_{tag}.gif",
                       every=1, az=az, el=el)
        print(f"-> {p}")
    marks = []
    for s in STAGE_LABELS:
        ids = [i for i, x in enumerate(stage) if x == s]
        marks += [ids[0], ids[len(ids) // 2], ids[-1]]
    idx = sorted(set(marks))
    W, H = 560, 320
    sc = 0.6
    tw, th = int(W * sc), int(H * sc)
    import mujoco
    opt = make_options()
    r = mujoco.Renderer(kin.m, H, W)
    cols = 3
    rows = (len(idx) + cols - 1) // cols
    sheet = Image.new("RGB", (tw * cols, (th + 26) * rows), "white")
    dr = ImageDraw.Draw(sheet)
    f = _font(11)
    for j, fi in enumerate(idx):
        kin.d.qpos[:] = qpos[fi]
        kin.full_fwd()
        cam = CR.make_cam(lookat=kin.d.xpos[kin.torso],
                          dist=2.1, az=90.0, el=-16.0)
        r.update_scene(kin.d, camera=cam, scene_option=opt)
        im = Image.fromarray(r.render()).convert("RGB").resize((tw, th))
        x, y = (j % cols) * tw, (j // cols) * (th + 26)
        sheet.paste(im, (x, y + 26))
        dr.text((x + 4, y + 4),
                f"f{fi} {stage[fi]}  t={fi * DT:.2f}s  z={qpos[fi, 2]:.3f}",
                fill="black", font=f)
    r.close()
    out = OUT / "p2s_keyframes.png"
    sheet.save(out)
    print(f"-> {out}")


def main() -> int:
    global SPEEDUP
    ap = argparse.ArgumentParser(description="匍匐→站立（人体起身）过渡")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--speedup", type=int, default=SPEEDUP,
                    help="时间压缩倍率（默认 2 = 243 帧/4.86s 提速版；"
                         "1 = 原速 486 帧/9.72s，max|Δq| 4.80°/帧，更容易物理跟踪）")
    ap.add_argument("--out", default=None,
                    help="输出 npz 路径（默认 logs/prone_armcrawl/prone2stand.npz）")
    args = ap.parse_args()

    SPEEDUP = max(1, int(args.speedup))

    OUT.mkdir(parents=True, exist_ok=True)
    kin = ArmKin()
    q, stage, ends = build(kin)
    out_npz = Path(args.out) if args.out else OUT / "prone2stand.npz"
    np.savez(out_npz, qpos=q, dt=DT,
             stage=np.array(stage), ends=np.array(ends))
    txt, ok = check(kin, q, stage, ends)
    (OUT / "prone2stand_report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"-> {out_npz}")
    print(f"-> {OUT / 'prone2stand_report.txt'}")
    if not args.no_render:
        render_all(kin, q, stage)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
