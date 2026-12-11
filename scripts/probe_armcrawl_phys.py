"""P0 物理可行性探针：混合贴地匍匐能不能在开环 PD 下推进。

回答三个问题（按重要性排序）：
  Q1 **腹部摩擦是不是瓶颈？** 扫 belly_mu，用已验收的 v9 gait 轨迹做开环 PD rollout，
     看推进率怎么变。v9 基线（mu=1.0）只有 4%。
  Q2 **腿蹬地能不能补上缺口？** 在轨迹上叠加腿蹬地（膝伸展 + 踝背屈），看推进率增量。
  Q3 **力矩上限到底是多少？** 打印 `jnt_actfrcrange` 实测值 —— 手臂承重的天花板。

为什么不直接测「前臂贴地」步态：那是 P1 的活（接触几何 + IK），而 P0 要先确认
「降低摩擦 + 腿蹬地」这条物理路线本身成立。如果连 v9 轨迹在低摩擦下都推不动，
说明瓶颈不在摩擦，整条路线要重新审视 —— 这时候越早发现越好。

关键机制（踩过的坑）：
  * MuJoCo 接触摩擦取两 geom 的 **max**（priority 相同时）。只改 `geom_friction`
    **完全无效**，必须同时设 `geom_priority[g] = 1`。
  * `jnt_actfrcrange` 是关节的 `actuatorfrcrange`，PD 力矩要按它夹，
    否则会高估机器人能力。

用法：
    python scripts/probe_armcrawl_phys.py                    # 默认扫描
    python scripts/probe_armcrawl_phys.py --quick            # 只跑 Q1 的粗扫
    python scripts/probe_armcrawl_phys.py --mu 0.3 0.4 0.5   # 指定摩擦档
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import mujoco

REPO = Path(__file__).resolve().parents[1]
DATA = (REPO / "sim" / "vendor" / "bxi_controller_ros2" / "src"
        / "bxi_example_py_elf3" / "data" / "mujoco_simulation")
SCENE = DATA / "elf3_prone.xml"
TRAJ = DATA / "prone_gait_traj.npz"
OUTDIR = REPO / "logs" / "prone_armcrawl"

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

# mjlab 训练同款 kp / kd（elf3_play._JOINT_STIFFNESS / _JOINT_DAMPING）
KP = np.array([
    108.448, 162.672, 176.421,
    176.421, 176.421, 54.224, 176.421, 33.493, 10.000,
    176.421, 176.421, 54.224, 176.421, 33.493, 10.000,
    54.224, 54.224, 16.747, 54.224, 16.747, 16.747, 16.747,
    54.224, 54.224, 16.747, 54.224, 16.747, 16.747, 16.747,
])
KD = np.array([
    6.904, 10.356, 11.231,
    11.231, 11.231, 3.452, 11.231, 2.132, 1.000,
    11.231, 11.231, 3.452, 11.231, 2.132, 1.000,
    3.452, 3.452, 1.066, 3.452, 1.066, 1.066, 1.066,
    3.452, 3.452, 1.066, 3.452, 1.066, 1.066, 1.066,
])

PHYS_HZ = 500.0
DT_CTRL = 0.02


# ---------------------------------------------------------------- 模型
class Probe:
    """加载 elf3_prone.xml，提供摩擦设置与接触力分类。"""

    def __init__(self, scene: Path = SCENE):
        # include / meshdir 按 cwd 解析，必须切到 xml 所在目录
        cwd = os.getcwd()
        os.chdir(scene.parent)
        try:
            self.m = mujoco.MjModel.from_xml_path(scene.name)
        finally:
            os.chdir(cwd)
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = 1.0 / PHYS_HZ

        GE = mujoco.mjtObj.mjOBJ_GEOM
        JO = mujoco.mjtObj.mjOBJ_JOINT
        BO = mujoco.mjtObj.mjOBJ_BODY
        self.GE, self.JO, self.BO = GE, JO, BO

        self.jid = {n: mujoco.mj_name2id(self.m, JO, n) for n in JOINT_NAMES}
        self.qadr = np.array([self.m.jnt_qposadr[self.jid[n]] for n in JOINT_NAMES])
        self.dadr = np.array([self.m.jnt_dofadr[self.jid[n]] for n in JOINT_NAMES])
        self.frc_lo = np.array([self.m.jnt_actfrcrange[self.jid[n]][0] for n in JOINT_NAMES])
        self.frc_hi = np.array([self.m.jnt_actfrcrange[self.jid[n]][1] for n in JOINT_NAMES])

        self.torso = mujoco.mj_name2id(self.m, BO, "torso_link")

        # geom 分类：臂 / 腹 / 腿 / 头 / 地面
        self.cls: dict[int, str] = {}
        self.geom_names = []
        for g in range(self.m.ngeom):
            nm = mujoco.mj_id2name(self.m, GE, g) or ""
            self.geom_names.append(nm)
            if "ground" in nm or "floor" in nm:
                self.cls[g] = "ground"
            elif "_foot" in nm or "_hip" in nm or "_knee" in nm or "_ankle" in nm:
                self.cls[g] = "leg"
            elif "_shoulder" in nm or "_elbow" in nm or "_wrist" in nm:
                self.cls[g] = "arm"
            elif "torso" in nm or "waist" in nm:
                self.cls[g] = "belly"
            elif "head" in nm:
                self.cls[g] = "head"
            else:
                self.cls[g] = "other"

        # 需要改摩擦的 geom：腹部 + 手臂（足底已是 priority=1 / mu=0.6，不动）
        self.belly_geoms = [g for g, c in self.cls.items() if c == "belly"]
        self.arm_geoms = [g for g, c in self.cls.items() if c == "arm"]

    # -- 摩擦 ----------------------------------------------------
    def set_friction(self, belly_mu: float | None, arm_mu: float | None = None):
        """改 geom friction + priority + **condim**。

        两个坑叠在一起，缺一不可：

        1. MuJoCo 接触摩擦在 priority 相同时取两 geom 的 **max**。只改
           `geom_friction` **完全无效**（地面 1.0 会盖掉躯干的 0.3）。
           必须把 `geom_priority` 提到 1（高于地面的 0）。
        2. **priority 一改，接触参数就完全取高 priority geom 的 —— 包括 condim。**
           机器人碰撞 geom 在 XML 里全是 `condim="1"`（无摩擦，只有法向力）。
           所以只提 priority 会把摩擦**彻底关掉**：实测躯干接触变成
           `dim=1 / Ft1=Ft2=0.00`，mu 扫描从 1.0 到 0.1 逐位相同。
           必须同时把 `geom_condim` 提到 3（法向 + 两个切向）。
        """
        for g in self.belly_geoms:
            if belly_mu is None:
                continue
            self.m.geom_friction[g, 0] = belly_mu
            self.m.geom_priority[g] = 1
            self.m.geom_condim[g] = 3
        for g in self.arm_geoms:
            if arm_mu is None:
                continue
            self.m.geom_friction[g, 0] = arm_mu
            self.m.geom_priority[g] = 1
            self.m.geom_condim[g] = 3

    def friction_report(self) -> dict:
        """实际生效的接触摩擦（拿地面 + 躯干/前臂/足底各算一次）。"""
        gnd = [g for g, c in self.cls.items() if c == "ground"]
        out = {}
        for label, grp in (("belly", self.belly_geoms), ("arm", self.arm_geoms),
                           ("foot", [g for g, c in self.cls.items() if c == "leg" and "_foot" in self.geom_names[g]])):
            if not grp or not gnd:
                continue
            g = grp[0]
            if self.m.geom_priority[g] > self.m.geom_priority[gnd[0]]:
                mu = float(self.m.geom_friction[g, 0])
            else:
                mu = float(max(self.m.geom_friction[g, 0], self.m.geom_friction[gnd[0], 0]))
            out[label] = {"geom": self.geom_names[g], "mu": round(mu, 4),
                          "priority": int(self.m.geom_priority[g]),
                          "condim": int(self.m.geom_condim[g])}
        return out

    def contact_friction_audit(self) -> list[dict]:
        """当前所有地面接触的 dim / mu / 切向力 —— 用来确认摩擦真的生效。"""
        rows = []
        buf = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.cls.get(g1) == "ground":
                g = g2
            elif self.cls.get(g2) == "ground":
                g = g1
            else:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, buf)
            rows.append({
                "geom": self.geom_names[g],
                "cls": self.cls.get(g, "other"),
                "dim": int(c.dim),
                "mu": round(float(c.friction[0]), 4),
                "Fn_N": round(abs(float(buf[0])), 2),
                "Ft_N": round(float(np.hypot(buf[1], buf[2])), 2),
            })
        return rows

    # -- 接触力 --------------------------------------------------
    def contact_forces(self) -> dict[str, float]:
        """按类别汇总接触法向力（N）。"""
        f = {"arm": 0.0, "belly": 0.0, "leg": 0.0, "head": 0.0, "other": 0.0}
        buf = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.cls.get(g1) == "ground":
                g = g2
            elif self.cls.get(g2) == "ground":
                g = g1
            else:
                continue                       # 自碰撞，不计入
            mujoco.mj_contactForce(self.m, self.d, i, buf)
            f[self.cls.get(g, "other")] += abs(float(buf[0]))
        return f


# ---------------------------------------------------------------- rollout
def rollout(pb: Probe, qpos: np.ndarray, meta: dict,
            leg_push: float = 0.0, push_phase: float = 0.0,
            max_cycles: float | None = None) -> dict:
    """开环 PD 跟踪 rollout，返回诊断数字。

    leg_push: 蹬地期膝伸展量（rad）。0 = 不蹬地（纯 v9 轨迹）。
    push_phase: 蹬地期占空比。
    """
    m, d = pb.m, pb.d
    n = len(qpos)
    n_sub = max(1, int(round(DT_CTRL * PHYS_HZ)))

    if max_cycles is not None:
        cyc = float(meta.get("cycle_time", 2.0))
        n = min(n, int(round(max_cycles * cyc / DT_CTRL)))
        qpos = qpos[:n]

    # 腿蹬地：在轨迹上叠加膝伸展 + 踝背屈（按相位）
    targets = qpos.copy()
    if leg_push > 0.0:
        cyc = float(meta.get("cycle_time", 2.0))
        for i in range(n):
            tau = (i * DT_CTRL / cyc) % 1.0
            w = 0.0
            if tau < push_phase:
                w = math.sin(math.pi * tau / max(push_phase, 1e-6)) ** 2
            for side, off in (("l", 0.5), ("r", 0.0)):
                t2 = (tau + off) % 1.0
                w2 = 0.0
                if t2 < push_phase:
                    w2 = math.sin(math.pi * t2 / max(push_phase, 1e-6)) ** 2
                kj = pb.jid[f"{side}_knee_y_joint"]
                aj = pb.jid[f"{side}_ankle_y_joint"]
                targets[i, m.jnt_qposadr[kj]] -= leg_push * w2
                targets[i, m.jnt_qposadr[aj]] -= 0.4 * leg_push * w2

    d.qpos[:] = targets[0]
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    z0 = float(d.xpos[pb.torso][2])
    x0 = float(d.qpos[0])

    sat_cnt = np.zeros(len(JOINT_NAMES))
    tot_cnt = 0
    trk = []
    f_sum = {"arm": 0.0, "belly": 0.0, "leg": 0.0, "head": 0.0, "other": 0.0}
    f_max = {"arm": 0.0, "belly": 0.0, "leg": 0.0}
    ft_sum = {"arm": 0.0, "belly": 0.0, "leg": 0.0}
    z_trace = []
    audit = []
    fell = False
    t_fall = None

    for s in range(n * n_sub):
        i = min(s // n_sub, n - 1)
        q_des = targets[i]
        d.qfrc_applied[:] = 0.0
        tau = (d.qfrc_bias[pb.dadr]
               + KP * (q_des[pb.qadr] - d.qpos[pb.qadr])
               - KD * d.qvel[pb.dadr])
        tau = np.clip(tau, pb.frc_lo, pb.frc_hi)
        d.qfrc_applied[pb.dadr] = tau
        mujoco.mj_step(m, d)

        if s % n_sub == 0:
            tot_cnt += 1
            sat_cnt += (np.abs(tau) >= 0.98 * np.maximum(np.abs(pb.frc_lo), np.abs(pb.frc_hi)))
            trk.append(float(np.abs(d.qpos[pb.qadr] - q_des[pb.qadr]).max()))
            f = pb.contact_forces()
            for k in f_sum:
                f_sum[k] += f[k]
            for k in f_max:
                f_max[k] = max(f_max[k], f.get(k, 0.0))
            # 切向力（摩擦是否真生效的唯一证据）+ 中途接触审计
            if tot_cnt % 25 == 1:
                rows = pb.contact_friction_audit()
                for r in rows:
                    if r["cls"] in ft_sum:
                        ft_sum[r["cls"]] += r["Ft_N"]
                if len(audit) < 3 and rows:
                    audit.append({"t": round(s / PHYS_HZ, 2), "contacts": rows})
            zt = float(d.xpos[pb.torso][2])
            z_trace.append(zt)
            if (zt < 0.03 or not np.isfinite(zt)) and not fell:
                fell = True
                t_fall = s / PHYS_HZ

    dur = n * DT_CTRL
    adv = float(d.qpos[0]) - x0
    want = float(meta.get("speed", 0.0)) * dur
    arm_idx = [i for i, nm in enumerate(JOINT_NAMES) if "_shoulder" in nm or "_elbow" in nm]
    n_audit = max(1, tot_cnt // 25)

    return {
        "frames": int(n),
        "duration_s": round(dur, 3),
        "advance_m": round(adv, 4),
        "target_m": round(want, 4),
        "advance_ratio": round(adv / want, 4) if want > 1e-6 else None,
        "speed_mps": round(adv / dur, 5),
        "torso_z0": round(z0, 4),
        "torso_z_end": round(float(d.xpos[pb.torso][2]), 4),
        "torso_z_drift_mm": round((float(d.xpos[pb.torso][2]) - z0) * 1000, 2),
        "torso_z_range_mm": round((max(z_trace) - min(z_trace)) * 1000, 2) if z_trace else 0.0,
        "N_arm_mean": round(f_sum["arm"] / max(tot_cnt, 1), 2),
        "N_belly_mean": round(f_sum["belly"] / max(tot_cnt, 1), 2),
        "N_leg_mean": round(f_sum["leg"] / max(tot_cnt, 1), 2),
        "N_arm_max": round(f_max["arm"], 2),
        "N_leg_max": round(f_max["leg"], 2),
        "Ft_arm_mean": round(ft_sum["arm"] / n_audit, 2),
        "Ft_belly_mean": round(ft_sum["belly"] / n_audit, 2),
        "Ft_leg_mean": round(ft_sum["leg"] / n_audit, 2),
        "contact_audit": audit,
        "sat_ratio_all": round(float(sat_cnt.mean() / max(tot_cnt, 1)), 4),
        "sat_ratio_arm": round(float(sat_cnt[arm_idx].sum() / max(tot_cnt * len(arm_idx), 1)), 4),
        "track_err_med_deg": round(float(np.degrees(np.median(trk))), 2) if trk else None,
        "track_err_p95_deg": round(float(np.degrees(np.percentile(trk, 95))), 2) if trk else None,
        "fell": bool(fell),
        "t_fall_s": round(t_fall, 3) if t_fall is not None else None,
    }


# ---------------------------------------------------------------- 报告
def print_forcerange(pb: Probe) -> dict:
    print("=== Q3 力矩上限（jnt_actfrcrange 实测）===")
    out = {}
    for grp, keys in (("腰", ("waist_y", "waist_x", "waist_z")),
                      ("臂", ("shoulder_y", "shoulder_x", "shoulder_z", "elbow_y")),
                      ("腿", ("hip_y", "hip_x", "hip_z", "knee_y", "ankle_y"))):
        vals = []
        for k in keys:
            # 腰关节没有 l_/r_ 前缀
            name = f"{k}_joint" if k.startswith("waist") else f"l_{k}_joint"
            j = pb.jid[name]
            vals.append((k, float(pb.m.jnt_actfrcrange[j][1])))
        out[grp] = {k: v for k, v in vals}
        print(f"  {grp}: " + "  ".join(f"{k}=±{v:.0f}Nm" for k, v in vals))
    w = float(pb.m.body_mass.sum() * 9.81)
    print(f"  整机 {pb.m.body_mass.sum():.2f} kg / {w:.1f} N")
    # 上臂水平撑 80% 体重需要的肩力矩
    need = 0.80 * w * 0.25
    print(f"  水平上臂撑 80% 体重需肩力矩 ≈ {need:.0f} Nm（上限 "
          f"{out['臂']['shoulder_y']:.0f}/{out['臂']['shoulder_x']:.0f}/"
          f"{out['臂']['shoulder_z']:.0f} Nm）→ "
          f"{'不足' if need > out['臂']['shoulder_x'] else '够'}")
    return {"torque": out, "weight_N": round(w, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description="P0 混合匍匐物理可行性探针")
    ap.add_argument("--traj", default=str(TRAJ))
    ap.add_argument("--scene", default=str(SCENE))
    ap.add_argument("--mu", type=float, nargs="*", default=[1.0, 0.5, 0.4, 0.3, 0.2, 0.1],
                    help="**腹部**摩擦系数（阻碍源）")
    ap.add_argument("--arm-mu", type=float, nargs="*", default=[1.0],
                    help="**手臂**摩擦系数（推进源）。第一版把它和腹部一起降，"
                         "两个效应正好抵消 —— 推进率纹丝不动。必须分开调。")
    ap.add_argument("--leg-push", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    ap.add_argument("--push-phase", type=float, default=0.35)
    ap.add_argument("--max-cycles", type=float, default=2.0, help="只跑前 N 个循环（省时间）")
    ap.add_argument("--quick", action="store_true", help="只跑 mu 扫描，不跑蹬地")
    ap.add_argument("--out", default=str(OUTDIR / "p0_probe.json"))
    args = ap.parse_args()

    tp = Path(args.traj)
    if not tp.is_file():
        print(f"[错误] 找不到轨迹 {tp}", file=sys.stderr)
        return 2
    z = np.load(tp, allow_pickle=True)
    qpos = z["qpos"]
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    print(f"[轨迹] {tp.name}  {len(qpos)} 帧  speed={meta.get('speed')} "
          f"cycle={meta.get('cycle_time')} duty={meta.get('duty')}")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    pb = Probe(Path(args.scene))
    rep: dict = {"traj": tp.name, "frames": int(len(qpos)),
                 "meta_speed": meta.get("speed"), "meta_cycle_time": meta.get("cycle_time")}
    rep.update(print_forcerange(pb))

    mus = args.mu
    arm_mus = args.arm_mu
    pushes = [0.0] if args.quick else args.leg_push

    print()
    print("=== Q1/Q2 腹部摩擦 × 手臂摩擦 × 腿蹬地 扫描（开环 PD，500 Hz）===")
    print("  注：腹部摩擦是**阻碍源**，手臂摩擦是**推进源**，必须分开调 ——")
    print("      两者同降会相互抵消（第一版就是这么把推进率跑成常数的）。")
    print(f"{'mu_b':>5} {'mu_a':>5} {'push':>5} {'adv_m':>8} {'ratio':>7} {'v_mps':>8} "
          f"{'N_arm':>7} {'N_belly':>8} {'N_leg':>7} {'sat_arm':>8} "
          f"{'trk_med':>8} {'dz_mm':>7} {'fall':>5}")
    rows = []
    t0 = time.time()
    for arm_mu in arm_mus:
        for mu in mus:
            for push in pushes:
                pb.set_friction(belly_mu=mu, arm_mu=arm_mu)
                r = rollout(pb, qpos, meta, leg_push=push,
                            push_phase=args.push_phase, max_cycles=args.max_cycles)
                r["mu"] = mu
                r["arm_mu"] = arm_mu
                r["leg_push"] = push
                r["friction"] = pb.friction_report()
                rows.append(r)
                ratio = f"{r['advance_ratio'] * 100:.0f}%" if r["advance_ratio"] is not None else "n/a"
                print(f"{mu:5.2f} {arm_mu:5.2f} {push:5.2f} {r['advance_m']:8.4f} {ratio:>7} "
                      f"{r['speed_mps']:8.4f} {r['N_arm_mean']:7.1f} {r['N_belly_mean']:8.1f} "
                      f"{r['N_leg_mean']:7.1f} {r['sat_ratio_arm'] * 100:7.1f}% "
                      f"{r['track_err_med_deg'] or 0:8.1f} {r['torso_z_drift_mm']:+7.1f} "
                      f"{'YES' if r['fell'] else 'no':>5}")

    rep["rows"] = rows
    rep["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("=== 结论 ===")
    base = [r for r in rows if abs(r["mu"] - 1.0) < 1e-9 and r["leg_push"] == 0.0
            and abs(r["arm_mu"] - 1.0) < 1e-9]
    if base:
        b = base[0]
        print(f"  基线（腹mu=1.0, 臂mu=1.0, 不蹬地）: 推进 {b['advance_m']:.4f} m / 目标 "
              f"{b['target_m']:.4f} m = {(b['advance_ratio'] or 0) * 100:.0f}%   "
              f"臂N={b['N_arm_mean']:.1f} 腹N={b['N_belly_mean']:.1f} 腿N={b['N_leg_mean']:.1f}")
    best = max(rows, key=lambda r: r["advance_m"])
    print(f"  最好一档: 腹mu={best['mu']} 臂mu={best['arm_mu']} push={best['leg_push']} → "
          f"推进 {best['advance_m']:.4f} m（{(best['advance_ratio'] or 0) * 100:.0f}%）"
          f"  v={best['speed_mps']:.4f} m/s")
    if base and base[0]["advance_m"] > 1e-6:
        gain = best["advance_m"] / base[0]["advance_m"]
        print(f"  相对基线提升 {gain:.2f}×")
    else:
        print(f"  基线推进 {base[0]['advance_m']:.4f} m ≤ 0 —— 载体轨迹本身推不动，"
              f"「提升多少倍」没有意义。")
        print("  → 瓶颈不在摩擦/蹬地参数，而在接触模式本身（见报告 §根因）。")
    print(f"  报告: {args.out}   耗时 {rep['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
