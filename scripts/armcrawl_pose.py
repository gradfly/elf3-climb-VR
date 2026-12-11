"""前臂 + 膝盖四点支撑匍匐：静态姿态求解与自检。

    python scripts/armcrawl_pose.py                 # 求解 + 自检 + 写 p1_pose.npz
    python scripts/armcrawl_pose.py --scan          # 额外打印可行 (T, θ, 躯干z) 集合
    python scripts/armcrawl_pose.py --press 0.005   # 换预压深度

## 核心：前臂 IK 是闭式解，不需要 SLSQP

肩 3 关节 + 肘 1 关节 = 4 变量；给定肘位置 E（3 维）+ 前臂方向 f（2 维独立）= 4 方程，
链条 R_y(ψ)·R_x(φ)·R_z(σ)·R_y(ε) 可逐级反解。**已用 MuJoCo FK 实测验证**：

    目标 T          xy 误差    前臂 zmin   腕球 zmin   上臂2      肘高
    (0.104, 0.392)  0.34 mm   -2.97 mm    +0.35 mm   -3.12 mm   0.0510 ✓
    (0.18,  0.36)   0.34 mm   -2.97 mm    +0.35 mm   -3.02 mm   0.0510 ✓
    (0.20,  0.42)   0.34 mm   -2.97 mm    +0.35 mm   -3.42 mm   0.0510 ✓

之前认为的「4 约束 3 变量超定、可行域极窄（144 组合只 5 个可行）」是**伪命题** ——
把 shoulder_y 放开当第 4 个变量后恰好定解，解是孤立的 2 个分支（肘在 S-T 连线两侧）。
SLSQP 找不到是因为固定了 sh_y 且 press=5mm 把 θ 窗口压到 2.2° 宽。

## 两个分支的取舍（实测）

    分支0: shoulder_y ≈ -29°~-69°   上臂2 穿地 ~3mm（在 6mm 容差内）  关节余量大  ← 选它
    分支1: shoulder_y ≈ -156°~-162°  上臂2 不穿地                      余量仅 3~9°  ← 接近 -165° 限位

## 四处实测修正的几何（务必按此实现）

    腕球心位置   肘系 x = 0.296（腕关节 0.256 + 腕外 0.04），不是 0.256
    腕球窗口     press=3mm → θ ≤ 6.0°；press=5mm → θ ≤ 4.8°
    上臂末端     穿地量 = z_e - 0.0518（不是固定 5mm），θ=4° 时约 3mm
    膝球冠       是**胶囊** size=[0.05, 0.0125] 不是球，最低点 = z_knee - 0.05 - 0.0125*|R22|，
                 所以膝高要 ~0.059 不是 0.050
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import mujoco

REPO = Path(__file__).resolve().parents[1]
LAUNCH = (REPO / "sim" / "vendor" / "bxi_controller_ros2" / "src"
          / "bxi_example_py_elf3" / "launch")
DATA = LAUNCH.parent / "data" / "mujoco_simulation"
SCENE = DATA / "elf3_prone.xml"
OUT = REPO / "logs" / "prone_armcrawl"

# ---------------------------------------------------------------- 几何常量
L_UPPER = 0.256        # 上臂（肩 -> 肘）
L_FORE = 0.256         # 前臂（肘 -> 腕关节）
L_CAP = 0.14           # 肘 -> 前臂胶囊中心
R_FORE, H_FORE = 0.04, 0.06    # 前臂胶囊 半径 / 半长
R_WRIST = 0.03         # 腕球半径
L_WRIST = 0.296        # 肘 -> 腕球心（0.256 + 0.04）
L_THIGH = 0.32         # 大腿（髋 -> 膝）
R_KNEE, H_KNEE = 0.05, 0.0125  # 膝球冠 半径 / 半长
PRONE_QUAT = np.array([0.7071068, 0.0, 0.7071068, 0.0])   # 绕 +Y 前俯 90°

JOINT_NAMES = [
    "waist_y_joint", "waist_x_joint", "waist_z_joint",
    "l_hip_y_joint", "l_hip_x_joint", "l_hip_z_joint",
    "l_knee_y_joint", "l_ankle_y_joint", "l_ankle_x_joint",
    "r_hip_y_joint", "r_hip_x_joint", "r_hip_z_joint",
    "r_knee_y_joint", "r_ankle_y_joint", "r_ankle_x_joint",
    "l_shoulder_y_joint", "l_shoulder_x_joint", "l_shoulder_z_joint",
    "l_elbow_y_joint", "l_wrist_x_joint", "l_wrist_y_joint", "l_wrist_z_joint",
    "r_shoulder_y_joint", "r_shoulder_x_joint", "r_shoulder_z_joint",
    "r_elbow_y_joint", "r_wrist_x_joint", "r_wrist_y_joint", "r_wrist_z_joint",
]
ARM_CHAIN = ["shoulder_y_joint", "shoulder_x_joint", "shoulder_z_joint", "elbow_y_joint"]
LEG_CHAIN = ["hip_y_joint", "hip_x_joint", "hip_z_joint", "knee_y_joint", "ankle_y_joint"]
# 脚尖支撑求解动 5 个关节；hip_z 放开但加软限位，避免锁死时跑到机械极限分支
TOE_SOLVE_CHAIN = ["hip_y_joint", "hip_x_joint", "hip_z_joint", "knee_y_joint", "ankle_y_joint"]

# 判据容差
TOL_HIT = 2e-3         # 接触 geom 相对 -press 的容差
TOL_WRIST = -3e-3      # 腕球最低下限
TOL_UPPER1 = -3e-3     # 上臂中段下限
TOL_UPPER2 = -6e-3     # 上臂末端下限（中间段判据 6mm）
TOL_MID = -6e-3        # 中间段通用下限
TOL_MARGIN_DEG = 5.0   # 关节离限位最小余量


def smootherstep(x: float) -> float:
    """五次多项式：一阶、二阶导在两端都为 0。

    smoothstep（三次）的二阶导在端点等于 ±6，相位一切换加速度就跳一下 ——
    prone_crawl.py:604-612 实测 fast 档 jerk 峰值 7104 rad/s³ 有一半来自这里。
    """
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def Rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def mirror_chain(vec) -> np.ndarray:
    """左肢关节角 -> 右肢：第 1、2 个关节（shoulder_x/z 或 hip_x/z）取反。

    prone_crawl.py:252-262 实测：站姿 l_hip_y=-17.2/h_x=0/h_z=0/knee=34.4 与右侧完全相同；
    过渡段左腿 [-104.5, +55.6, +72.0, 113.9] 对应右腿 [-104.5, -55.6, -72.0, 113.9]。
    """
    v = np.array(vec, dtype=float).copy()
    v[1] = -v[1]
    v[2] = -v[2]
    return v


# ---------------------------------------------------------------- 运动学封装
class ArmKin:
    """加载 elf3_prone.xml，提供 FK / geom 最低点 / 接触表。"""

    def __init__(self, scene: Path = SCENE):
        # include / meshdir 按 cwd 解析，必须切到 xml 所在目录
        cwd = os.getcwd()
        os.chdir(scene.parent)
        try:
            self.m = mujoco.MjModel.from_xml_path(scene.name)
        finally:
            os.chdir(cwd)
        if self.m.nq != 38:
            raise SystemExit(f"[错误] 期望 nq=38，实际 {self.m.nq}")
        self.d = mujoco.MjData(self.m)
        GE = mujoco.mjtObj.mjOBJ_GEOM
        JO = mujoco.mjtObj.mjOBJ_JOINT
        BO = mujoco.mjtObj.mjOBJ_BODY
        self.GE, self.JO, self.BO = GE, JO, BO
        self.qadr = {n: int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, JO, n)])
                     for n in JOINT_NAMES}
        self.gid = {nm: mujoco.mj_name2id(self.m, GE, nm) for nm in [
            f"{s}_{p}_collision" for s in "lr" for p in (
                "elbow_y", "wrist_z", "shoulder_z_1", "shoulder_z_2", "shoulder_x",
                "hip_z_2", "hip_z_1", "knee_y", "hip_x")]
            + [f"{s}_foot{i}_collision" for s in "lr" for i in range(1, 8)]
            + ["torso_collision", "torso_2_collision",
               "waist_z_1_collision", "waist_z_2_collision", "head_collision"]}
        self.body = {b: mujoco.mj_name2id(self.m, BO, b) for b in (
            "torso_link", "l_shoulder_y_link", "l_elbow_y_link", "l_wrist_z_link",
            "l_hip_y_link", "l_knee_y_link", "l_ankle_x_link",
            "r_shoulder_y_link", "r_elbow_y_link", "r_wrist_z_link",
            "r_hip_y_link", "r_knee_y_link", "r_ankle_x_link")}
        self.torso = self.body["torso_link"]
        # 头是 2 个被动关节（不在 29 个可控关节里），单独取 qpos 地址
        self.head_qadr = {n: int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, JO, n)])
                          for n in ("head_z_joint", "head_y_joint")}
        self._ground = [g for g in range(self.m.ngeom)
                        if "ground" in (mujoco.mj_id2name(self.m, GE, g) or "")]

    # -- 位姿 ----------------------------------------------------
    def set_base(self, x=0.0, y=0.0, z=0.12, quat=None):
        self.d.qpos[0:3] = [x, y, z]
        self.d.qpos[3:7] = PRONE_QUAT if quat is None else quat

    def set_arm(self, side: str, q4):
        for n, v in zip(ARM_CHAIN, q4):
            self.d.qpos[self.qadr[f"{side}_{n}"]] = v
        for n in ("wrist_x_joint", "wrist_y_joint", "wrist_z_joint"):
            self.d.qpos[self.qadr[f"{side}_{n}"]] = 0.0

    def set_leg(self, side: str, q5):
        for n, v in zip(LEG_CHAIN, q5):
            self.d.qpos[self.qadr[f"{side}_{n}"]] = v
        self.d.qpos[self.qadr[f"{side}_ankle_x_joint"]] = 0.0

    def set_leg5(self, side: str, q5, hip_z: float = 0.0):
        """脚尖支撑用：只写 5 个求解关节，ankle_x 固定。hip_z 参数仅为兼容旧签名。"""
        for n, v in zip(TOE_SOLVE_CHAIN, q5):
            self.d.qpos[self.qadr[f"{side}_{n}"]] = v
        self.d.qpos[self.qadr[f"{side}_ankle_x_joint"]] = 0.0

    def foot_contact(self, side: str) -> tuple[np.ndarray, int]:
        """7 个足底胶囊里**最低**那个的 (x, y, zmin) 与 geom id。

        脚尖着地判据必须取最低 geom：指定 foot4 时其它脚趾会穿地 10~20 mm
        （实测），min 才能反映真实接地点。zmin 用胶囊解析式，不是 pos_z-r。
        """
        best = None
        for i in range(1, 8):
            gid = self.gid[f"{side}_foot{i}_collision"]
            z = self.zmin(f"{side}_foot{i}_collision")
            if best is None or z < best[1]:
                best = (gid, z)
        gid, z = best
        p = self.d.geom_xpos[gid]
        return np.array([p[0], p[1], z]), gid

    def foot_inner_contact(self, side: str) -> tuple[np.ndarray, int]:
        """**脚掌内侧**（靠身体中线一侧）3 根胶囊里最低那个的 (x,y,zmin) 与 geom id。

        实测 medial 编号：左腿 foot1/2/3（世界 y 更靠近 0），右腿 foot5/6/7。
        与 foot_contact（取全部 7 根最低点 = 脚尖）不同：这里只把内侧缘当接地面，
        并要求胶囊轴接近水平（见 toe_ik 的 flat_axis），这样才是脚掌内侧着地
        而不是脚尖顶地。
        """
        ids = (1, 2, 3) if side == "l" else (5, 6, 7)
        best = None
        for i in ids:
            gid = self.gid[f"{side}_foot{i}_collision"]
            z = self.zmin(f"{side}_foot{i}_collision")
            if best is None or z < best[1]:
                best = (gid, z)
        gid, z = best
        p = self.d.geom_xpos[gid]
        return np.array([p[0], p[1], z]), gid

    def toe_bounds(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """TOE_SOLVE_CHAIN 的机械限位（两端留 1° 余量）。"""
        ids = [mujoco.mj_name2id(self.m, self.JO, f"{side}_{n}")
               for n in TOE_SOLVE_CHAIN]
        lo = np.array([self.m.jnt_range[j][0] for j in ids]) + math.radians(1.0)
        hi = np.array([self.m.jnt_range[j][1] for j in ids]) - math.radians(1.0)
        return lo, hi

    def fwd(self):
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def full_fwd(self):
        """渲染/接触前必须用它（mj_kinematics 不更新 light_xpos，画面会暗一半）。"""
        mujoco.mj_forward(self.m, self.d)

    # -- geom 查询 -----------------------------------------------
    def zmin(self, name: str) -> float:
        """geom 最低点 z。胶囊用解析式 pos_z - (h*|R22| + r)。

        **不要用 pos_z - r**：膝球冠就是被这个近似坑了 12 mm（它是胶囊不是球）。
        """
        g = self.gid[name]
        p = self.d.geom_xpos[g]
        r = float(self.m.geom_size[g][0])
        if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            R = self.d.geom_xmat[g].reshape(3, 3)
            return float(p[2] - (float(self.m.geom_size[g][1]) * abs(R[2, 2]) + r))
        return float(p[2] - r)

    def axis_z(self, name: str) -> float:
        """geom 轴向（胶囊局部 z）的世界 z 分量绝对值。"""
        g = self.gid[name]
        return float(abs(self.d.geom_xmat[g].reshape(3, 3)[2, 2]))

    def geom_pos(self, name: str) -> np.ndarray:
        return self.d.geom_xpos[self.gid[name]].copy()

    def joint_margin_deg(self, names) -> float:
        """这些关节离机械限位的最小余量（度）。"""
        out = 1e9
        for n in names:
            j = mujoco.mj_name2id(self.m, self.JO, n)
            q = float(self.d.qpos[self.m.jnt_qposadr[j]])
            lo, hi = self.m.jnt_range[j]
            out = min(out, math.degrees(min(q - lo, hi - q)))
        return out

    def contact_table(self) -> list[dict]:
        """mj_forward 之后调。返回与地面的接触列表。"""
        rows, buf = [], np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in self._ground:
                g = g2
            elif g2 in self._ground:
                g = g1
            else:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, buf)
            rows.append({
                "geom": mujoco.mj_id2name(self.m, self.GE, g) or f"gid{g}",
                "dim": int(c.dim),
                "Fn_N": round(abs(float(buf[0])), 2),
                "Ft_N": round(float(np.hypot(buf[1], buf[2])), 2),
                "pos": [round(float(v), 4) for v in c.pos],
            })
        return rows

    def self_collisions(self) -> list[tuple[str, str, float]]:
        """mj_forward 之后调。返回**非地面**接触 = 自碰撞。

        「小臂横在身下」最大的风险是两条前臂在身下相撞（实测 T_y 偏大时
        l_wrist_z ↔ r_wrist_z、l_elbow_y ↔ r_elbow_y 相撞），以及前臂撞躯干。
        所以这个判据对横放构型是**必需**的，不能只查穿地。
        """
        out = []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in self._ground or c.geom2 in self._ground:
                continue
            n1 = mujoco.mj_id2name(self.m, self.GE, c.geom1) or f"gid{c.geom1}"
            n2 = mujoco.mj_id2name(self.m, self.GE, c.geom2) or f"gid{c.geom2}"
            out.append((n1, n2, round(float(c.dist) * 1000, 2)))
        return out


# ---------------------------------------------------------------- 前臂闭式 IK
def forearm_ik(kin: ArmKin, side: str, X0: float, az_deg: float, theta: float,
               press: float, waist_y: float = 0.0):
    """前臂贴地闭式 IK（**接触线钉住**参数化）。返回 ([q4], 诊断 dict)。

    X0     : 前臂接触线的世界 x（横放时接触是一条 x=const 的线，不是点）
    az_deg : 前臂世界方位角（从肘指向腕球）。左臂横在身下用 -90°，右臂 +90°
    theta  : 前臂下倾角（腕端更低为正），建议 +4~5°
    press  : 接触预压深度（前臂胶囊最低点目标 = -press）

    ## 为什么不用「钉胶囊中心」

    旧版钉住胶囊中心 xy，让前臂绕接触点转。**横放构型下这不可行**：
    胶囊中心钉在 T 时肘在圆(S,ρ)∩圆(T,L_CAP) 上，|T-S| 有下限
    |ρ-L_CAP|=0.0706，而肩正对接触线时 |T-S|≈0.02 落在环内无解（实测报错）。

    物理上横放的前臂是**一条线**贴地：接触线 x=X0 钉在世界系，肘沿这条线
    （y 方向）滑动。身体前进时肘先向外滑再向内滑（E_y = S_y + sqrt(ρ²-dx²)），
    接触线零滑移。实测 bz=0.22 时 a∈[-0.04,+0.20] 全程可行（余量 10.3~23.6°）。
    """
    kin.d.qpos[kin.qadr["waist_y_joint"]] = waist_y
    kin.set_arm(side, [0, 0, 0, 0])
    kin.fwd()
    S = kin.d.xpos[kin.body[f"{side}_shoulder_y_link"]].copy()

    # 肘高：让前臂胶囊最低点 = -press。胶囊中心在肘前 L_CAP，轴下倾 theta。
    z_e = R_FORE - press + (L_CAP + H_FORE) * math.sin(theta)
    drop = S[2] - z_e
    if abs(drop) >= L_UPPER:
        return [], {"err": f"肩高 {S[2]:.3f} 够不到肘高 {z_e:.4f}"}
    rho = math.sqrt(L_UPPER ** 2 - drop ** 2)

    dx = X0 - S[0]
    if abs(dx) > rho:
        return [], {"err": f"接触线偏移 |dx|={abs(dx):.4f} 超出上臂水平投影 ρ={rho:.4f}"}
    # 肘在接触线上、且在肩的外侧（左臂 +y / 右臂 -y）
    sgn = 1.0 if side == "l" else -1.0
    E = np.array([X0, S[1] + sgn * math.sqrt(max(rho ** 2 - dx ** 2, 0.0)), z_e])

    az = math.radians(az_deg)
    f = np.array([math.cos(az) * math.cos(theta), math.sin(az) * math.cos(theta),
                  -math.sin(theta)])
    f /= np.linalg.norm(f)
    u = (E - S) / L_UPPER
    # 逐级反解（躯干系内）
    Rt = kin.d.xmat[kin.torso].reshape(3, 3)
    u_t, f_t = Rt.T @ u, Rt.T @ f
    phi = math.asin(float(np.clip(u_t[1], -1, 1)))        # shoulder_x
    psi = math.atan2(-u_t[0], -u_t[2])                    # shoulder_y
    f_x = Rx(-phi) @ Ry(-psi) @ f_t
    eps = -math.asin(float(np.clip(f_x[2], -1, 1)))       # elbow_y
    sig = math.atan2(f_x[1], f_x[0])                      # shoulder_z
    q4 = np.array([psi, phi, sig, eps])
    return [(q4, E, f)], {"S": S, "rho": rho, "z_e": z_e, "dx": dx, "E": E}


def solve_arm_from_EF(kin: ArmKin, S, E, f) -> np.ndarray:
    """给定肩 S、肘 E、前臂世界方向 f，逐级反解 4 个手臂关节角。

    这是 forearm_ik / arm_ik_wrist 共用的反解核心。已用 MuJoCo FK 实测：
    腕球目标残差 0.00 mm。
    """
    u = (E - S) / L_UPPER
    Rt = kin.d.xmat[kin.torso].reshape(3, 3)
    u_t, f_t = Rt.T @ u, Rt.T @ f
    phi = math.asin(float(np.clip(u_t[1], -1, 1)))        # shoulder_x
    psi = math.atan2(-u_t[0], -u_t[2])                    # shoulder_y
    f_x = Rx(-phi) @ Ry(-psi) @ f_t
    eps = -math.asin(float(np.clip(f_x[2], -1, 1)))       # elbow_y
    sig = math.atan2(f_x[1], f_x[0])                      # shoulder_z
    return np.array([psi, phi, sig, eps])


def arm_ik_wrist(kin: ArmKin, side: str, W_xyz, waist_y: float = 0.0):
    """**腕球（拳头）钉世界系 + 两连杆解析 IK**。返回 ([(q4,E,f,W)], 诊断)。

    新构型（用户要求）：
      - 大臂近乎垂直：肘 E 落在肩正下方附近（两连杆"下分支"自动给出）
      - 大臂与小臂夹角大：肘夹角 ~85~100°（旧横放构型只有 40°，两臂都朝身下
        才导致拳头挤在中线相碰）
      - 摆动时抬腕球 → 前臂自然上翘（腕端高于肘），拳头从支撑臂上方越过

    W_xyz : 腕球心的世界坐标（含 z）。支撑相 z=R_WRIST-press，摆动相抬高。

    与 forearm_ik（接触线钉住 + 方位角固定）区别：那个保持前臂横放 az=±90°、
    整条前臂平移抬升；这个直接控制拳头，肘位置随腕球目标自动调整。
    """
    kin.d.qpos[kin.qadr["waist_y_joint"]] = waist_y
    kin.set_arm(side, [0, 0, 0, 0])
    kin.fwd()
    S = kin.d.xpos[kin.body[f"{side}_shoulder_y_link"]].copy()
    W = np.asarray(W_xyz, dtype=float)
    L1, L2 = L_UPPER, L_WRIST
    d3 = W - S
    dist = float(np.linalg.norm(d3))
    if dist > L1 + L2 - 1e-4 or dist < abs(L1 - L2) + 1e-4:
        return [], {"err": f"腕球超出可达 [{abs(L1 - L2):.3f},{L1 + L2:.3f}] "
                           f"dist={dist:.3f}", "S": S}
    u = d3 / dist
    a = (L1 ** 2 - L2 ** 2 + dist ** 2) / (2 * dist)
    h = math.sqrt(max(L1 ** 2 - a ** 2, 0.0))
    # 垂直向量取 x-z 平面内（双臂各自在自己的矢状面，左右 parallel 不交叉）
    v = np.array([-u[2], 0.0, u[0]])
    v /= np.linalg.norm(v)
    E = S + a * u - h * v          # "下分支"：肘低于 S-W 连线 → 大臂接近垂直
    f = (W - E) / np.linalg.norm(W - E)
    q4 = solve_arm_from_EF(kin, S, E, f)
    # 肘夹角（大臂反方向 vs 小臂方向）：180° = 完全伸直，90° = 直角
    arm_angle = math.degrees(math.acos(float(np.clip(
        np.dot((S - E) / np.linalg.norm(S - E), f), -1, 1))))
    upright = math.degrees(math.atan2(abs(E[0] - S[0]), S[2] - E[2]))
    return [(q4, E, f)], {"S": S, "W": W, "E": E, "arm_angle": arm_angle,
                          "upright": upright, "dist": dist}


def forearm_check(kin: ArmKin, side: str, q4, press: float,
                  f=None) -> tuple[bool, dict]:
    """摆好手臂并核对所有判据。

    f 给定时额外返回前臂世界方位角 az（从肘指向腕球）。「小臂横在身下」要求
    |az| ≈ 90°（垂直于前进方向），左臂朝 -y（az≈-90°）、右臂朝 +y。
    """
    kin.set_arm(side, q4)
    kin.fwd()
    zf = kin.zmin(f"{side}_elbow_y_collision")
    zw = kin.zmin(f"{side}_wrist_z_collision")
    z1 = kin.zmin(f"{side}_shoulder_z_1_collision")
    z2 = kin.zmin(f"{side}_shoulder_z_2_collision")
    zs = kin.zmin(f"{side}_shoulder_x_collision")
    tilt = math.degrees(math.asin(min(1.0, kin.axis_z(f"{side}_elbow_y_collision"))))
    mgn = kin.joint_margin_deg([f"{side}_{n}" for n in ARM_CHAIN])
    ok = (abs(zf + press) < TOL_HIT and zw >= TOL_WRIST
          and z1 >= TOL_UPPER1 and z2 >= TOL_UPPER2 and zs >= -1e-3
          and mgn >= TOL_MARGIN_DEG)
    rep = dict(zf=zf, zw=zw, z1=z1, z2=z2, zs=zs, tilt=tilt, margin=mgn)
    if f is not None:
        rep["az"] = math.degrees(math.atan2(float(f[1]), float(f[0])))
    return ok, rep


def wrist_check(kin: ArmKin, side: str, q4, W_target, f=None) -> tuple[bool, dict]:
    """摆好手臂，核对腕球命中 + 肘夹角 + 上臂垂直度 + 各 geom 不穿地。"""
    kin.set_arm(side, q4)
    kin.fwd()
    W = kin.geom_pos(f"{side}_wrist_z_collision")
    err = float(np.linalg.norm(W - np.asarray(W_target)))
    zf = kin.zmin(f"{side}_elbow_y_collision")     # 前臂胶囊（允许略穿）
    zw = W[2] - R_WRIST                            # 腕球最低点
    z1 = kin.zmin(f"{side}_shoulder_z_1_collision")
    z2 = kin.zmin(f"{side}_shoulder_z_2_collision")
    mgn = kin.joint_margin_deg([f"{side}_{n}" for n in ARM_CHAIN])
    # 肘夹角（由关节算：大臂方向 vs 小臂方向）
    S = kin.d.xpos[kin.body[f"{side}_shoulder_y_link"]]
    E = kin.d.xpos[kin.body[f"{side}_elbow_y_link"]]
    u1 = (S - E) / np.linalg.norm(S - E)
    u2 = (W - E) / np.linalg.norm(W - E)
    arm_angle = math.degrees(math.acos(float(np.clip(np.dot(u1, u2), -1, 1))))
    upright = math.degrees(math.atan2(abs(E[0] - S[0]), max(S[2] - E[2], 1e-6)))
    # 判据：腕球命中<2mm、腕球不穿地、上臂2不穿地、关节余量、肘夹角>=60°
    ok = (err < 2e-3 and zw >= TOL_WRIST - 5e-4 and z2 >= TOL_UPPER2
          and mgn >= 4.0 and arm_angle >= 60.0)
    rep = dict(err=err, W=W, zw=zw, zf=zf, z1=z1, z2=z2, mgn=mgn,
               arm_angle=arm_angle, upright=upright)
    return ok, rep


def transverse_dev(az_deg: float, side: str) -> float:
    """前臂方位角偏离「横放」的度数（0 = 完美垂直于前进方向）。

    左臂肘在外侧、前臂朝中线（-y）→ 目标 az = -90°；右臂镜像 → +90°。
    """
    want = -90.0 if side == "l" else 90.0
    d = (az_deg - want + 180.0) % 360.0 - 180.0
    return abs(d)


# ---------------------------------------------------------------- 膝盖闭式 IK
def knee_ik(kin: ArmKin, side: str, phi: float, press: float,
            lift: float = 0.0, eps_shank: float = math.radians(10.0),
            z_fix: float = 0.0) -> np.ndarray:
    """膝盖贴地闭式 IK。返回 [hip_y, hip_x, hip_z, knee_y, ankle_y]。

    phi    : hip_x（膝外展角），由扫掠曲线给定
    lift   : 抬离地面的量（摆动相用）
    z_fix  : 竖直方向的二分修正量（由 knee_ground_fix 给出）

    俯卧时大腿方向（世界系）= (-cosψ cosφ, sinφ, sinψ cosφ)，所以
    竖直落差 D = 髋z - 膝z = -L·sinψ·cosφ  →  ψ = -asin(D / (L·cosφ))
    """
    kin.set_leg(side, [0, phi, 0, 0, 0])
    kin.fwd()
    H = kin.d.xpos[kin.body[f"{side}_hip_y_link"]]
    z_knee = R_KNEE + H_KNEE - press + lift + z_fix
    D = H[2] - z_knee
    c = L_THIGH * math.cos(phi)
    if abs(c) < 1e-6 or abs(D / c) > 1.0:
        return np.array([0.0, phi, 0.0, 0.0, math.radians(-45.0)])
    psi = -math.asin(D / c)
    kappa = eps_shank - psi          # 保小腿仰角 +10°（脚离地不拖）
    return np.array([psi, phi, 0.0, kappa, math.radians(-45.0)])


def knee_ground_fix(kin: ArmKin, side: str, phi: float, press: float,
                    lift: float = 0.0, n_iter: int = 18,
                    foot_clear: float = 0.040) -> np.ndarray:
    """膝盖贴地 + 足底悬空的完整求解。两段二分：

    1. **hip_y** 二分：让膝球冠最低点 = -press + lift
       （闭式解把膝球冠当球，实际最低点还差 0.0125*|R22|，必须用 zmin 实测修正）
       z_fix 增大 → z_knee 增大 → 竖直落差 D 减小 → |hip_y| 减小 → **膝盖抬高**
       所以穿地（zmin < -press）要 lo = mid（往高处找），离地要 hi = mid。

    2. **knee_y** 二分：让足底最低点 = foot_clear + lift
       原先用 `kappa = eps_shank - psi` 想保住小腿仰角，但那个关系不成立 ——
       小腿世界仰角由 hip_y 和 knee_y 共同决定，不是简单相减。实测摆动相末段
       knee_y 掉到 21.8° 时足底穿地 8.78 mm。直接二分足底高度最可靠。
       knee_y 增大 = 屈膝 = 小腿更竖 = 踝更高。

    **foot_clear 默认 40 mm = 脚略微抬起悬空**（用户要求）。原先是 6 mm 贴地。
    """
    lo, hi = -0.03, 0.03
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        kin.set_leg(side, knee_ik(kin, side, phi, press, lift, z_fix=mid))
        kin.fwd()
        if kin.zmin(f"{side}_hip_z_2_collision") < -press + lift:
            lo = mid          # 穿地 → 抬高膝盖
        else:
            hi = mid          # 离地 → 降低膝盖
    q = knee_ik(kin, side, phi, press, lift, z_fix=0.5 * (lo + hi))

    # --- 第二段：knee_y 二分让足底悬空 foot_clear ---
    k_lo, k_hi = 0.0, math.radians(140.0)
    for _ in range(n_iter):
        k_mid = 0.5 * (k_lo + k_hi)
        q2 = q.copy()
        q2[3] = k_mid
        kin.set_leg(side, q2)
        kin.fwd()
        zf = min(kin.zmin(f"{side}_foot{i}_collision") for i in range(1, 8))
        if zf < foot_clear + lift:
            k_lo = k_mid      # 足底太低 → 屈膝抬高
        else:
            k_hi = k_mid
    q[3] = 0.5 * (k_lo + k_hi)
    return q


def toe_ik(kin: ArmKin, side: str, target, press: float, knee_z: float,
           q0=None, hip_z: float = 0.0, knee_x: float | None = None,
           flat_axis: float = 0.25, n_iter: int = 120) -> tuple[np.ndarray, dict]:
    """**脚掌内侧钉世界系 + 屈膝抬臀** IK。返回 5 维关节角 ([hip_y,hip_x,hip_z,knee_y,ankle_y], 诊断)。

    与旧版脚尖支撑的区别：

    - 旧版取 7 根足底胶囊的最低点（脚尖顶地，胶囊轴世界 z 分量 |R22|≈0.9）；
    - 新版只取**内侧 3 根**（左 foot1/2/3、右 foot5/6/7），并要求该胶囊
      `|R22|≈flat_axis`（0.25=接近水平），即脚掌内侧缘贴地而不是脚尖顶地。

    target = (sole_x, sole_y, lift)。lift>0 用于摆动相抬脚；支撑相 lift=0。
    knee_z 是膝盖关节的世界高度目标（脚掌内侧支撑时取 0.13~0.16 m，绝不贴地）。

    5 个关节全部放开，但给每个关节加 2° 的**软限位**（越界才罚）和
    对上一帧的连续性正则。实测锁死 hip_z=0 时摆动相踝关节会顶到 -49°
    机械限位并产生 26°/帧跳变；放开 hip_z 后解算器可在不越限的分支间连续走。
    """
    from scipy.optimize import least_squares

    X, Y, lift = target
    sgn = 1.0 if side == "l" else -1.0
    if q0 is None:
        q0 = np.array([math.radians(-60.0), math.radians(sgn * 20.0), 0.0,
                       math.radians(85.0), math.radians(-40.0)])
    q0 = np.asarray(q0, dtype=float).copy()
    lo, hi = kin.toe_bounds(side)
    q0 = np.minimum(np.maximum(q0, lo), hi)
    soft_lo = lo + math.radians(2.0)
    soft_hi = hi - math.radians(2.0)

    target_z = -press + lift

    def fun(q):
        kin.set_leg5(side, q)
        kin.fwd()
        sole, gid = kin.foot_inner_contact(side)
        axis = kin.axis_z(mujoco.mj_id2name(kin.m, kin.GE, gid))
        kn = kin.d.xpos[kin.body[f"{side}_knee_y_link"]]
        out = [(sole[0] - X) * 8.0, (sole[1] - Y) * 8.0,
               (sole[2] - target_z) * 30.0,
               (axis - flat_axis) * 5.0,          # 脚掌放平：内侧缘着地，不是脚尖
               (kn[2] - knee_z) * 4.0]
        if knee_x is not None:
            out.append((kn[0] - knee_x) * 0.5)   # 支撑相：膝盖随髋向前推进（弱约束，避免顶限位）
        # 其它脚趾/外侧胶囊不得低于内侧接地面（防穿地）
        for i in range(1, 8):
            z = kin.zmin(f"{side}_foot{i}_collision")
            out.append(max(0.0, target_z - z) * 10.0)
        out += [v * 0.08 for v in (q - q0)]
        out += [v * 4.0 for v in np.maximum(0.0, soft_lo - q)]
        out += [v * 4.0 for v in np.maximum(0.0, q - soft_hi)]
        return out

    res = least_squares(fun, q0, bounds=(lo, hi), max_nfev=n_iter,
                        xtol=1e-10, ftol=1e-10, gtol=1e-10)
    kin.set_leg5(side, res.x)
    kin.fwd()
    sole, gid = kin.foot_inner_contact(side)
    gname = mujoco.mj_id2name(kin.m, kin.GE, gid)
    axis = kin.axis_z(gname)
    kn = kin.d.xpos[kin.body[f"{side}_knee_y_link"]]
    info = dict(
        toe=sole.copy(),            # 兼容旧字段名；语义改为脚掌内侧接触点
        toe_geom=gname,
        sole=sole.copy(),
        sole_geom=gname,
        axis=axis,
        knee=kn.copy(),
        err=float(np.linalg.norm(sole - np.array([X, Y, target_z]))),
        knee_err=float(abs(kn[2] - knee_z)),
        knee_x_err=(float(abs(kn[0] - knee_x)) if knee_x is not None else None),
        margin=kin.joint_margin_deg([f"{side}_{n}" for n in LEG_CHAIN]),
        cost=float(res.cost), success=bool(res.success),
    )
    return res.x, info


def kneel_ik(kin: ArmKin, side: str, knee_target, foot_x: float,
             q0=None, foot_z: float = -0.003, n_iter: int = 120) -> tuple[np.ndarray, dict]:
    """**人体起身跪撑态**的腿 IK：膝球冠钉 (knee_x,knee_z) + 脚掌贴地且脚 x 固定。

    与 knee_ground_fix 的区别：那个硬编码俯卧时的大腿方向闭式解，
    躯干一旦抬起（pitch<90°）膝就穿地 -90~-166mm；这里用数值解，
    对任意躯干姿态都成立，膝目标 (x,z) 可直接给定（贴地时 z≈-press）。

    返回 5 维关节角 ([hip_y,hip_x,hip_z,knee_y,ankle_y], 诊断)。q0 热启动保连续。
    """
    from scipy.optimize import least_squares

    KX, KZ = knee_target
    if q0 is None:
        q0 = np.array([math.radians(-60.0), math.radians(20.0), 0.0,
                       math.radians(110.0), math.radians(-30.0)])
    q0 = np.clip(np.asarray(q0, dtype=float).copy(), *kin.toe_bounds(side))
    lo, hi = kin.toe_bounds(side)

    def setq(q):
        kin.set_leg5(side, q)
        kin.fwd()

    def fun(q):
        setq(q)
        kg = kin.geom_pos(f"{side}_hip_z_2_collision")
        kz = kin.zmin(f"{side}_hip_z_2_collision")
        fg, fz = min(
            ((kin.geom_pos(f"{side}_foot{i}_collision"),
              kin.zmin(f"{side}_foot{i}_collision")) for i in range(1, 8)),
            key=lambda t: t[1])
        out = [(kg[0] - KX) * 4.0, (kz - KZ) * 30.0,
               (fg[0] - foot_x) * 3.0, (fz - foot_z) * 20.0]
        # 所有脚趾胶囊都不得低于接地面（防脚背翻折后其它脚穿地）
        for i in range(1, 8):
            z = kin.zmin(f"{side}_foot{i}_collision")
            out.append(max(0.0, foot_z - z) * 20.0)
        out += [v * 0.06 for v in (q - q0)]
        out += [v * 3.0 for v in np.maximum(0.0, lo + math.radians(2) - q)]
        out += [v * 3.0 for v in np.maximum(0.0, q - hi + math.radians(2))]
        return out

    res = least_squares(fun, q0, bounds=(lo, hi), max_nfev=n_iter,
                        xtol=1e-10, ftol=1e-10, gtol=1e-10)
    setq(res.x)
    return res.x, dict(cost=float(res.cost), success=bool(res.success),
                       margin=kin.joint_margin_deg([f"{side}_{n}" for n in LEG_CHAIN]))


# ---------------------------------------------------------------- 静态姿态
def static_pose(kin: ArmKin, p: dict) -> dict:
    """组装完整 38 维 qpos 并自检。"""
    kin.d.qpos[:] = 0.0
    kin.set_base(x=p.get("x0", 0.0), y=0.0, z=p["body_z"])
    kin.d.qpos[kin.head_qadr["head_y_joint"]] = p.get("head_y", 0.45)
    kin.fwd()

    out: dict = {"params": p, "arms": {}, "legs": {}}

    # --- 手臂：腕球（拳头）钉世界系 + 两连杆 IK ---
    # 新构型：上臂接近垂直、肘夹角大（~85~100°）、左右拳分开在 y=±wrist_y
    # 不再「前臂横放平移抬升」（那个肘夹角只有 40°、拳头挤在中线会碰）。
    kin.fwd()
    wy = p.get("wrist_y", 0.178)
    W_l = np.array([p.get("x0", 0.0) + p["wrist_dx"], wy, R_WRIST - p["press"]])
    cands, info = arm_ik_wrist(kin, "l", W_l, p.get("waist_y", 0.0))
    if not cands:
        raise SystemExit(f"[错误] 腕球 IK 无解：{info.get('err')}")
    q4, E, f = cands[0]
    ok, rep = wrist_check(kin, "l", q4, W_l, f=f)
    if not ok:
        print(f"  [警告] 左臂判据未全过：腕球误差={rep['err'] * 1000:.2f}mm "
              f"zw={rep['zw'] * 1000:+.2f} z2={rep['z2'] * 1000:+.2f} "
              f"肘夹角={rep['arm_angle']:.1f}° 余量={rep['mgn']:.1f}°")
    kin.set_arm("l", q4)
    kin.set_arm("r", mirror_chain(q4))
    kin.fwd()
    W_r = np.array([W_l[0], -wy, W_l[2]])
    ok_r, rep_r = wrist_check(kin, "r", mirror_chain(q4), W_r, f=f)
    out["arms"]["l"] = dict(q=q4, **rep)
    out["arms"]["r"] = dict(q=mirror_chain(q4), **rep_r)
    out["forearm_info"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in info.items()}
    out["elbow_pos"] = E.tolist()
    out["forearm_dir"] = f.tolist()
    out["wrist_pos"] = {s: kin.geom_pos(f"{s}_wrist_z_collision").tolist()
                        for s in "lr"}
    out["wrist_line_x"] = W_l[0]

    # --- 腿：左腿闭式 + 二分修正，右腿镜像 ---
    phi = math.radians(p["phi_nom"])
    q5 = knee_ground_fix(kin, "l", phi, p["press"],
                         foot_clear=p.get("foot_clear", 0.040))
    kin.set_leg("l", q5)
    kin.set_leg("r", mirror_chain(q5))
    kin.fwd()
    for s in "lr":
        out["legs"][s] = dict(
            q=kin.d.qpos[[kin.qadr[f"{s}_{n}"] for n in LEG_CHAIN]].copy(),
            zknee=kin.zmin(f"{s}_hip_z_2_collision"),
            zthigh=kin.zmin(f"{s}_hip_z_1_collision"),
            zshin=kin.zmin(f"{s}_knee_y_collision"),
            zfoot=min(kin.zmin(f"{s}_foot{i}_collision") for i in range(1, 8)),
            zhipx=kin.zmin(f"{s}_hip_x_collision"),
            margin=kin.joint_margin_deg([f"{s}_{n}" for n in LEG_CHAIN]),
        )

    # --- 躯干 / 头 ---
    out["torso"] = dict(
        ztorso=kin.zmin("torso_collision"),
        ztorso2=kin.zmin("torso_2_collision"),
        zwaist=min(kin.zmin("waist_z_1_collision"), kin.zmin("waist_z_2_collision")),
        zhead=kin.zmin("head_collision"),
    )

    # --- 接触点 + 自碰撞（需要 mj_forward）---
    kin.full_fwd()
    out["contacts"] = kin.contact_table()
    out["ncon"] = int(kin.d.ncon)
    out["selfcol"] = kin.self_collisions()
    out["qpos"] = kin.d.qpos.copy()
    out["com"] = kin.d.subtree_com[0].copy()
    out["wrist_xy"] = {s: kin.geom_pos(f"{s}_wrist_z_collision")[:2].tolist()
                       for s in "lr"}
    out["elbow_xy"] = {s: kin.geom_pos(f"{s}_elbow_y_collision")[:2].tolist()
                       for s in "lr"}

    # --- 解析承重核算 ---
    pts = np.array([kin.geom_pos("l_wrist_z_collision")[:2],
                    kin.geom_pos("r_wrist_z_collision")[:2],
                    kin.geom_pos("l_hip_z_2_collision")[:2],
                    kin.geom_pos("r_hip_z_2_collision")[:2]])
    W = float(kin.m.body_mass.sum() * 9.81)
    A = np.vstack([np.ones(4), pts[:, 0], pts[:, 1]])
    b = np.array([W, W * out["com"][0], W * out["com"][1]])
    F = A.T @ np.linalg.solve(A @ A.T, b)
    S_l = kin.d.xpos[kin.body["l_shoulder_y_link"]]
    H_l = kin.d.xpos[kin.body["l_hip_y_link"]]
    out["load"] = dict(
        W=W,
        F=F.tolist(),
        arm_lever=float(np.hypot(pts[0][0] - S_l[0], pts[0][1] - S_l[1])),
        leg_lever=float(np.hypot(pts[2][0] - H_l[0], pts[2][1] - H_l[1])),
        tau_shoulder=float(F[0] * np.hypot(pts[0][0] - S_l[0], pts[0][1] - S_l[1])),
        tau_hip=float(F[2] * np.hypot(pts[2][0] - H_l[0], pts[2][1] - H_l[1])),
    )
    return out


# ---------------------------------------------------------------- 报告
def report(res: dict, kin: ArmKin) -> tuple[str, bool]:
    p = res["params"]
    L = []
    L.append("=" * 74)
    L.append("四点支撑静态姿态自检（小臂横在身下 + 膝盖着地 + 脚悬空）")
    L.append("=" * 74)
    L.append(f"躯干 z={p['body_z']:.3f}  press={p['press'] * 1000:.1f}mm  "
             f"腕球(拳头) x=肩x{p['wrist_dx']:+.3f} y=±{p.get('wrist_y', 0.178):.3f}  "
             f"(腕球钉世界系 + 两连杆 IK)")
    fi = res["forearm_info"]
    L.append(f"肩={np.round(fi['S'], 4).tolist()}  肘={np.round(fi['E'], 4).tolist()}  "
             f"肘夹角={fi['arm_angle']:.1f}°  上臂倾角={fi['upright']:.1f}°（越接近0越垂直）")
    L.append("")
    L.append(f"{'geom':<30s}{'zmin(mm)':>10s}  {'判据':<14s}{'结论'}")
    L.append("-" * 74)
    ok_all = True

    def row(name, z, crit, ok, note=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        L.append(f"{name:<30s}{z * 1000:>10.2f}  {crit:<14s}"
                 f"{'OK' if ok else 'FAIL'}{'  ' + note if note else ''}")

    for s in "lr":
        a = res["arms"][s]
        row(f"{s}_wrist_z_collision(拳头)", a["zw"], f">={TOL_WRIST * 1000:.0f}mm",
            a["zw"] >= TOL_WRIST, "← 拳头撑地")
        row(f"{s}_elbow_y_collision(前臂)", a["zf"], ">=-8mm",
            a["zf"] >= -8e-3)
        row(f"{s}_shoulder_z_1_collision", a["z1"], f">={TOL_UPPER1 * 1000:.0f}mm",
            a["z1"] >= TOL_UPPER1)
        row(f"{s}_shoulder_z_2_collision", a["z2"], f">={TOL_UPPER2 * 1000:.0f}mm",
            a["z2"] >= TOL_UPPER2, "← 上臂末端")
    for s in "lr":
        g = res["legs"][s]
        row(f"{s}_hip_z_2_collision(膝球冠)", g["zknee"], f"-press±{TOL_HIT * 1000:.0f}mm",
            abs(g["zknee"] + p["press"]) < TOL_HIT, "← 膝盖撑地")
        row(f"{s}_hip_z_1_collision(大腿)", g["zthigh"], f">={TOL_MID * 1000:.0f}mm",
            g["zthigh"] >= TOL_MID)
        row(f"{s}_knee_y_collision(小腿)", g["zshin"], ">=0mm", g["zshin"] >= 0.0)
        fc = p.get("foot_clear", 0.040)
        row(f"{s}_foot1..7(足底)", g["zfoot"], f">=+{fc * 1000:.0f}mm",
            g["zfoot"] >= fc - 2e-3, "← 脚悬空")
        row(f"{s}_hip_x_collision", g["zhipx"], ">=0mm", g["zhipx"] >= 0.0)
    t = res["torso"]
    row("torso_collision", t["ztorso"], ">=+10mm", t["ztorso"] >= 0.010,
        "← 躯干离地不承重")
    row("torso_2_collision", t["ztorso2"], ">=+10mm", t["ztorso2"] >= 0.010)
    row("waist_z_*_collision", t["zwaist"], ">=+10mm", t["zwaist"] >= 0.010)
    row("head_collision", t["zhead"], ">=0mm", t["zhead"] >= 0.0)

    L.append("")
    L.append("=== 大臂垂直 + 肘夹角核对（拳头左右分开，不碰）===")
    wl, wr = res["wrist_pos"]["l"], res["wrist_pos"]["r"]
    gap = float(np.linalg.norm(np.array(wl) - np.array(wr))) - 2 * R_WRIST
    L.append(f"  双拳球心距 - 2R = {gap * 1000:+.1f} mm  "
             f"{'✓ 不碰' if gap > 0 else '✗ 相碰'}")
    ok_all &= gap > 0
    for s in "lr":
        a = res["arms"][s]
        e, w = res["elbow_xy"][s], res["wrist_xy"][s]
        L.append(f"  {s}臂: 肘夹角={a['arm_angle']:6.1f}°（≥60°）  "
                 f"上臂倾角={a['upright']:5.1f}°（越接近0越垂直）  "
                 f"{'OK' if a['arm_angle'] >= 60 else 'FAIL'}")
        L.append(f"       肘=({e[0]:+.3f},{e[1]:+.3f})  腕球=({w[0]:+.3f},{w[1]:+.3f})")
        ok_all &= a["arm_angle"] >= 60.0

    L.append("")
    for s in "lr":
        a = res["arms"][s]
        g = res["legs"][s]
        L.append(f"  {s}臂: 腕球命中误差={a['err'] * 1000:.2f}mm  "
                 f"关节余量={a['mgn']:.1f}°  q={np.round(np.degrees(a['q']), 1).tolist()}")
        L.append(f"  {s}腿: 关节余量={g['margin']:.1f}°  "
                 f"q={np.round(np.degrees(g['q']), 1).tolist()}")

    L.append("")
    L.append(f"=== 接触点（mj_forward，ncon={res['ncon']}）===")
    names = {c["geom"] for c in res["contacts"]}
    for want, tag in (("elbow_y_collision", "前臂"), ("hip_z_2_collision", "膝球冠")):
        hit = sorted(n for n in names if want in n)
        L.append(f"  {tag}: {'  '.join(hit) if hit else '—— 无接触'}")
    torso_hit = [n for n in names if "torso" in n or "waist" in n]
    L.append(f"  躯干/腰: {'  '.join(torso_hit) if torso_hit else '—— 无接触 ✓（躯干离地）'}")
    ok_all &= not torso_hit
    foot_hit = [n for n in names if "_foot" in n]
    L.append(f"  足底: {'  '.join(foot_hit) if foot_hit else '—— 无接触 ✓（脚悬空）'}")
    ok_all &= not foot_hit
    for c in res["contacts"]:
        L.append(f"    {c['geom']:<30s} dim={c['dim']} Fn={c['Fn_N']:>8.2f}N "
                 f"Ft={c['Ft_N']:>7.2f}N")
    L.append("  警告：mj_forward 的接触力是软接触伪影（∝ press，不是 ∝ 体重），"
             "只能判断接触点存在性。")

    L.append("")
    L.append("=== 自碰撞（非地面接触）===")
    sc = res["selfcol"]
    if sc:
        for n1, n2, dist in sc:
            L.append(f"  ✗ {n1} ↔ {n2}  dist={dist}mm")
        ok_all = False
    else:
        L.append("  0 处 ✓（两条前臂在身下不相撞、不撞躯干）")

    L.append("")
    ld = res["load"]
    L.append("=== 解析承重核算（四点最小范数分配）===")
    L.append(f"  体重 {ld['W']:.1f} N   四点: " +
             "  ".join(f"{v:.0f}N" for v in ld["F"]))
    L.append(f"  前臂力臂={ld['arm_lever']:.3f}m → 肩力矩={ld['tau_shoulder']:.1f} Nm"
             f"（上限 50）{'✓' if ld['tau_shoulder'] <= 50 else '✗'}")
    L.append(f"  膝盖力臂={ld['leg_lever']:.3f}m → 髋力矩={ld['tau_hip']:.1f} Nm"
             f"（上限 150）{'✓' if ld['tau_hip'] <= 150 else '✗'}")
    ok_all &= ld["tau_shoulder"] <= 50 and ld["tau_hip"] <= 150

    L.append("")
    L.append(f"=== 结论: {'PASS' if ok_all else 'FAIL'} ===")
    return "\n".join(L), ok_all


def scan(kin: ArmKin, press: float) -> None:
    """扫 (躯干z × 接触线偏移 dx) 打印可行集合。

    dx = 接触线 x - 肩 x。支撑相内肩从 X0-a 移到 X0+a，dx 从 +a 变到 -a。
    """
    print()
    print("=== 可行性扫描（躯干z × 接触线偏移 dx）===")
    print(f"{'z':>6s}{'dx':>8s}{'肘y':>8s}{'腕球y':>8s}"
          f"{'前臂':>8s}{'腕球':>8s}{'上臂2':>8s}{'余量':>7s}{'自碰撞'}")
    n_ok = n_tot = 0
    for bz in (0.18, 0.20, 0.22, 0.24):
        for dx in np.arange(-0.24, 0.25, 0.04):
            kin.d.qpos[:] = 0.0
            kin.set_base(z=bz)
            kin.fwd()
            S0 = kin.d.xpos[kin.body["l_shoulder_y_link"]][0]
            n_tot += 1
            cands, info = forearm_ik(kin, "l", S0 + dx, -90.0,
                                     math.radians(5.0), press)
            if not cands:
                continue
            q4, E, f = cands[0]
            kin.set_arm("l", q4)
            kin.set_arm("r", mirror_chain(q4))
            kin.fwd()
            ok, rep = forearm_check(kin, "l", q4, press, f=f)
            kin.full_fwd()
            sc = kin.self_collisions()
            wr = kin.geom_pos("l_wrist_z_collision")[1]
            good = ok and not sc
            if good:
                n_ok += 1
            print(f"{bz:6.2f}{dx:+8.2f}{E[1]:8.3f}{wr:8.3f}"
                  f"{rep['zf'] * 1000:8.2f}{rep['zw'] * 1000:8.2f}"
                  f"{rep['z2'] * 1000:8.2f}{rep['margin']:7.1f}"
                  f"{'OK' if good else ('自碰撞' if sc else 'FAIL')}")
    print(f"可行 {n_ok}/{n_tot}")


def main() -> int:
    ap = argparse.ArgumentParser(description="四点支撑静态姿态求解与自检")
    ap.add_argument("--press", type=float, default=0.003)
    ap.add_argument("--body-z", type=float, default=0.30,
                    help="躯干高度。0.30 是新构型工作点：上臂倾角~10°接近垂直、"
                         "肘夹角84°、双拳间距296mm、膝盖φ可到40°")
    ap.add_argument("--wrist-dx", type=float, default=0.34,
                    help="腕球(拳头) x 相对肩 x 的偏移。0.34 时上臂倾角~10°、肘夹角~84°")
    ap.add_argument("--wrist-y", type=float, default=0.240,
                    help="腕球 y。左右各 ±此值，双拳相距 2×该值（0.24=间距480mm）")
    ap.add_argument("--phi-nom-deg", type=float, default=20.0)
    ap.add_argument("--head-y", type=float, default=0.45)
    ap.add_argument("--foot-clear", type=float, default=0.040,
                    help="足底悬空高度（脚略微抬起）")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    kin = ArmKin()
    p = dict(body_z=args.body_z, press=args.press,
             wrist_dx=args.wrist_dx, wrist_y=args.wrist_y,
             phi_nom=args.phi_nom_deg, head_y=args.head_y,
             foot_clear=args.foot_clear,
             x0=0.0, waist_y=0.0)

    if args.scan:
        scan(kin, args.press)

    res = static_pose(kin, p)
    txt, ok = report(res, kin)
    print(txt)

    np.savez(OUT / "p1_pose.npz", qpos=res["qpos"],
             meta=json.dumps({**p, "load": res["load"],
                              "forearm_info": res["forearm_info"]},
                             ensure_ascii=False))
    (OUT / "p1_pose_report.txt").write_text(txt, encoding="utf-8")
    print(f"\n-> {OUT / 'p1_pose.npz'}")
    print(f"-> {OUT / 'p1_pose_report.txt'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
