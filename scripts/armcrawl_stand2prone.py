"""站立 → 俯卧首帧（p2_cycle.npz[0]）的几何过渡参考轨迹。

    python scripts/armcrawl_stand2prone.py
    python scripts/armcrawl_stand2prone.py --no-render     # 只出 npz + 报告

## 阶段（三段 smootherstep 拼接，末端精确等于 p2 首帧）

  S0 站立站定 (12 帧)   : squat_extreme_down_traj[0]，脚掌着地
  S1 深蹲 (46 帧)       : squat_extreme_down_traj[0..123]，脚掌全程钉住
  S2 撑起身→放平 (60 帧): quat 由深蹲末姿态 slerp 到俯卧，
                          四肢从深蹲末关节角线性过渡到 p2 首帧；
                          基座 z 走 0.523 → 0.30，中间抬 +0.245m 驼峰避免手脚扫地穿地。
  S3 收敛 (20 帧)       : 直接收敛到 p2 首帧 qpos（最后 1 帧精确相等）

## 验收判据（纯几何，不做 mj_step）
  - 所有关键碰撞体 zmin ≥ -6mm（p2 首帧自身脚掌内侧 -3mm 是设计压地）
  - 自碰撞 0 帧
  - 关节角限位内、max|Δq| < 12°/帧
  - 末端 qpos 与 p2 首帧逐元素完全相同

产物：logs/prone_armcrawl/stand2prone.npz / .txt / s2p_*.gif
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armcrawl_pose import ArmKin, OUT, smootherstep  # noqa: E402
from armcrawl_render import make_options, render_gif, _font  # noqa: E402
import crab_replay as CR  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

SQUAT = Path("logs/squat/npz/squat_extreme_down_traj.npz")
CYCLE = OUT / "p2_cycle.npz"

DT = 0.02
N_STAND = 12
N_SQUAT = 82
N_PLANTA = 60
N_SETTLE = 20
BASE_HUMP = 0.245       # 下蹲→俯卧中间基座抬高（撑起身再放下，防手脚扫地）
GROUNDS = [
    "torso_collision",
    "l_elbow_y_collision", "r_elbow_y_collision",
    "l_wrist_z_collision", "r_wrist_z_collision",
    "l_hip_z_2_collision", "r_hip_z_2_collision",
    *[f"{s}_foot{i}_collision" for s in "lr" for i in range(1, 8)],
]


def slerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = float(np.dot(a, b))
    if d < 0:
        b = -b
        d = -d
    if d > 0.9995:
        out = a * (1 - u) + b * u
        return out / np.linalg.norm(out)
    th = math.acos(np.clip(d, -1.0, 1.0))
    st = math.sin(th)
    return (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / st


def build(kin: ArmKin, stand_frames=N_STAND, squat_frames=N_SQUAT,
          planta_frames=N_PLANTA, settle_frames=N_SETTLE,
          base_hump: float = BASE_HUMP):
    sq = np.load(SQUAT)["qpos"]
    pr = np.load(CYCLE)["qpos"][0].copy()
    stand = sq[0].copy()
    squat = sq[-1].copy()
    seq: list[np.ndarray] = []
    stage: list[str] = []

    # S0 站立站定
    for _ in range(stand_frames):
        seq.append(stand.copy())
        stage.append("stand")

    # S1 深蹲：直接复用已验证脚掌钉地的 squat_extreme_down
    for i in range(squat_frames):
        u = smootherstep(i / max(squat_frames - 1, 1))
        seq.append(sq[round(u * (len(sq) - 1))].copy())
        stage.append("squat")

    # S2 撑起身→放平：基座 slerp 到俯卧，四肢线性过渡，
    # 基座 z 走一道驼峰把整台机器人抬离地面，避免手脚扫地穿地。
    for i in range(planta_frames):
        u = smootherstep(i / max(planta_frames - 1, 1))
        q = squat.copy()
        q[2] = (squat[2] * (1 - u) + pr[2] * u
                + base_hump * math.sin(math.pi * u))
        q[3:7] = slerp(squat[3:7], pr[3:7], u)
        q[7:36] = squat[7:36] * (1 - u) + pr[7:36] * u
        q[36:38] = squat[36:38] * (1 - u) + pr[36:38] * u
        seq.append(q.copy())
        stage.append("planta")

    # S3 收敛到 p2 首帧（末端精确相等）
    prev = seq[-1]
    for i in range(1, settle_frames + 1):
        u = smootherstep(i / settle_frames)
        q = prev * (1 - u) + pr * u
        q[3:7] = slerp(prev[3:7], pr[3:7], u)
        if i == settle_frames:
            q = pr.copy()
        seq.append(q)
        stage.append("settle")

    return np.array(seq), stage, pr


def check(kin: ArmKin, qpos: np.ndarray, stage: list[str]) -> tuple[str, bool]:
    L: list[str] = []
    ok = True
    mins = np.full(len(qpos), np.inf)
    nsc = 0
    margin = np.full(len(qpos), np.inf)
    for i, q in enumerate(qpos):
        kin.d.qpos[:] = q
        kin.fwd()
        mins[i] = min(kin.zmin(nm) for nm in GROUNDS)
        nsc += len(kin.self_collisions())
        margin[i] = kin.joint_margin_deg(
            [f"{s}_{n}" for s in "lr" for n in (
                "hip_y_joint", "hip_x_joint", "hip_z_joint",
                "knee_y_joint", "ankle_y_joint",
                "shoulder_y_joint", "shoulder_x_joint",
                "shoulder_z_joint", "elbow_y_joint")])
    dq = np.degrees(np.abs(np.diff(qpos[:, 7:36], axis=0))).max()
    L.append(f"帧数 {len(qpos)} / {len(qpos) * DT:.2f}s  阶段 " +
             "/".join(f"{s}×{stage.count(s)}" for s in
                      dict.fromkeys(stage)))
    L.append(f"基座 z {qpos[0, 2]:.3f} → {qpos[-1, 2]:.3f} m  "
             f"quat_y {qpos[0, 5]:+.3f} → {qpos[-1, 5]:+.3f}")
    L.append(f"最低点 {mins.min() * 1000:+.1f} mm  "
             f"(穿地帧 {int((mins < -6e-3).sum())})  "
             f"自碰撞 {nsc} 帧")
    L.append(f"关节余量最小 {margin.min():.1f}°  max|Δq| {dq:.2f}°/帧")
    err = float(np.abs(qpos[-1] - np.load(CYCLE)["qpos"][0]).max())
    L.append(f"末端与 p2 首帧最大差 {err:.6f}")
    good = (mins.min() >= -6e-3 and nsc == 0 and dq < 12.0
            and margin.min() >= 0.0 and err < 1e-9)
    L.append(f"结论：{'PASS' if good else 'FAIL'}")
    ok &= good
    return "\n".join(L), bool(ok)


def render_all(kin: ArmKin, qpos: np.ndarray) -> None:
    kin.m.site_rgba[:, 3] = 0.0
    for tag, az, el in (("3q", 115.0, -30.0),
                        ("side", 90.0, -16.0),
                        ("top", 90.0, -75.0)):
        p = render_gif(kin, qpos, DT, OUT / f"s2p_{tag}.gif",
                       every=1, az=az, el=el)
        print(f"-> {p}")
    # 首/中/末关键帧拼图
    idx = [0, 12, 40, 58, 78, 98, 118, 138, len(qpos) - 1]
    idx = sorted(set(i for i in idx if i < len(qpos)))
    W, H = 480, 270
    sc = 0.62
    tw, th = int(W * sc), int(H * sc)
    import mujoco
    opt = make_options()
    r = mujoco.Renderer(kin.m, H, W)
    sheet = Image.new("RGB", (tw * 3, (th + 24) * 3), "white")
    dr = ImageDraw.Draw(sheet)
    f = _font(11)
    for j, fi in enumerate(idx):
        kin.d.qpos[:] = qpos[fi]
        kin.full_fwd()
        cam = CR.make_cam(lookat=kin.d.xpos[kin.torso],
                          dist=2.0, az=115.0, el=-30.0)
        r.update_scene(kin.d, camera=cam, scene_option=opt)
        im = Image.fromarray(r.render()).convert("RGB").resize((tw, th))
        x, y = (j % 3) * tw, (j // 3) * (th + 24)
        sheet.paste(im, (x, y + 24))
        dr.text((x + 4, y + 4), f"frame {fi}  t={fi * DT:.2f}s  z={qpos[fi, 2]:.3f}",
                fill="black", font=f)
    r.close()
    sheet.save(OUT / "s2p_keyframes.png")
    print(f"-> {OUT / 's2p_keyframes.png'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="站立→俯卧首帧几何过渡")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--base-hump", type=float, default=BASE_HUMP)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    kin = ArmKin()
    q, stage, pr = build(kin, base_hump=args.base_hump)
    np.savez(OUT / "stand2prone.npz", qpos=q, dt=DT, stage=np.array(stage))
    txt, ok = check(kin, q, stage)
    (OUT / "stand2prone_report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"-> {OUT / 'stand2prone.npz'}")
    print(f"-> {OUT / 'stand2prone_report.txt'}")
    if not args.no_render:
        render_all(kin, q)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
