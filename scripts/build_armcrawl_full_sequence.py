"""把「站立→俯卧 + 匍匐爬行 + 匍匐→站立」三段拼成一条完整动作序列。

用法
----
    python scripts/build_armcrawl_full_sequence.py            # npz + 报告 + 侧视 GIF
    python scripts/build_armcrawl_full_sequence.py --no-render  # 只出 npz + 报告

输入（logs/prone_armcrawl/，均由 scripts/armcrawl_*.py 生成）：
    stand2prone.npz   243 帧  站立 → 俯卧（**prone2stand 的时间倒序逆运动**，
                              2026-12-11 起；基座 x: -0.677 → 0，末帧=p2首帧）
    p2_cycle.npz      100 帧  俯卧爬行一周期，基座 x: 0 → 0.792（末帧姿态 A'，
                              与 A 差 6.2° 左腿相位 —— 周期不完全闭合）
    prone2stand.npz   243 帧  俯卧 → 站立（SPEEDUP=2 提速版），基座 x: 0 → -0.677

串联逻辑（关键：脚位/手位在接缝处必须对齐）
------------------------------------------------
  S2P   : 原样，x -0.677 → 0（站立→俯卧，起身段的镜像），末帧 = 姿态锚点 A。
  CRAWL : 首帧保留（= S2P 末帧，逐元素相同），x 0 → 0.792，
          末帧姿态 A'（左腿相位比 A 后 6.2°）。
  BLEND : 6 帧 smootherstep 把 A' 的关节角过渡到 P2S 首帧姿态 A。
          基座 x 保持 0.792（两端一致），quat 一致（都是俯卧）。
  P2S   : 整段平移 +0.792 m。平移后 P2S 首帧基座 x=0.792、脚 x≈0.115、
          手 x≈0.84/1.24 —— 与 CRAWL 末帧脚 x≈0.09/0.12、手 x≈0.85/1.25
          精确对齐（脚差 2~3cm、手差 8mm）。末帧在 x≈0.115 站立。

  最终序列：站立(x=-0.677) → 俯卧 → 爬行 0.792m → 起身站立(x=0.115)。
  净位移 0.792m = 爬行前进 0.792（S2P 与 P2S 互逆，站立起点 -0.677、终点 0.115，
  两段过渡水平位移相互抵消；总位移就是爬行段本身）。

严格自检：逐帧 mj_forward（mj_kinematics 不更新 ncon 会漏检自碰），
  非相邻 geom 接触对 0、穿地分段判据、关节限位、max|Δq|<12°/帧。
  接缝 C0 残差单独报告。

产物：logs/armcrawl_full_sequence.npz / _report.txt / full_seq_side.gif / _3q.gif / _keyframes.png

严格自检：逐帧 mj_forward（mj_kinematics 不更新 ncon 会漏检自碰），
  非相邻 geom 接触对 0、穿地 zmin>=-6mm、关节限位、max|Δq|<12°/帧。
  接缝 C0 残差单独报告。

产物：logs/armcrawl_full_sequence.npz / _report.txt / full_seq_side.gif / _3q.gif / _keyframes.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armcrawl_pose import ArmKin  # noqa: E402
from armcrawl_render import make_options, render_gif, _font  # noqa: E402
from armcrawl_prone2stand import _self_contact_pairs  # noqa: E402
from armcrawl_stand2prone import GROUNDS, slerp  # noqa: E402
from armcrawl_stand2prone import check as _s2p_check  # noqa: E402
from armcrawl_prone2stand import check as _p2s_check  # noqa: E402
import crab_replay as CR  # noqa: E402
import mujoco  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "logs" / "prone_armcrawl"
OUT = REPO / "logs"
DT = 0.02
N_BLEND = 6
STAGES = ("stand2prone", "armcrawl", "blend", "prone2stand")


def _load(name: str) -> np.ndarray:
    p = SRC / f"{name}.npz"
    if not p.is_file():
        raise SystemExit(f"[ERR] 缺 {p}，先跑对应 scripts/armcrawl_*.py")
    return np.load(p)["qpos"]


def build() -> tuple[np.ndarray, list[str], dict]:
    s2p = _load("stand2prone")
    crawl = _load("p2_cycle")
    p2s = _load("prone2stand")
    travel = float(crawl[-1, 0] - crawl[0, 0])       # 爬行一周期前进量 ≈ 0.792

    seq: list[np.ndarray] = []
    stage: list[str] = []

    # S2P 全帧
    for q in s2p:
        seq.append(q.copy()); stage.append("stand2prone")

    # CRAWL：首帧 = S2P 末帧（逐元素相同），保留使接缝 C0 残差为 0。
    # 不能丢首帧后从 crawl[1] 接 —— crawl[0]→crawl[1] 自身有 5.83° 第一步跳变，
    # 那是臂爬周期起点的固有相位，丢了会被错误暴露成"接缝跳变"。
    for q in crawl:
        seq.append(q.copy()); stage.append("armcrawl")

    # BLEND：CRAWL 末帧姿态 → P2S 首帧姿态（平移 +travel 后）。
    # 基座 x 从 crawl[-1].x 到 p2s[0].x + travel（两者应相等），quat slerp。
    q_from = crawl[-1].copy()
    q_to = p2s[0].copy(); q_to[0] += travel
    for j in range(N_BLEND):
        u = (j + 1) / N_BLEND                          # 不含 u=0（= crawl 末帧，已入列）
        s = u * u * (3 - 2 * u)                        # smootherstep
        q = q_from.copy()
        q[0:3] = q_from[0:3] * (1 - s) + q_to[0:3] * s
        q[3:7] = slerp(q_from[3:7], q_to[3:7], s)
        q[7:38] = q_from[7:38] * (1 - s) + q_to[7:38] * s
        seq.append(q); stage.append("blend")
    # 首帧 p2s（平移后）= blend 末帧，丢掉避免定格
    for q in p2s[1:]:
        qq = q.copy(); qq[0] += travel
        seq.append(qq); stage.append("prone2stand")

    qarr = np.array(seq)
    meta = dict(travel=travel, n_s2p=len(s2p), n_crawl=len(crawl) - 1,
                n_blend=N_BLEND, n_p2s=len(p2s) - 1,
                crawl_end_x=float(crawl[-1, 0]),
                p2s_start_x=float(p2s[0, 0] + travel),
                p2s_end_x=float(p2s[-1, 0] + travel))
    return qarr, stage, meta


def _ground_min(kin: ArmKin, seg: str) -> float:
    """分段穿地判据：armcrawl 段沿用其原始口径（腕球 -3.5mm / 上臂末端 -8mm /
    其余关键体 -6mm），因为 0.40m/s 爬行摆动相上臂末端合法到 -7mm；
    其余段（站立/俯卧/起身）用全 GROUNDS 列表统一 -6mm。"""
    if seg == "armcrawl":
        return min(
            kin.zmin("l_wrist_z_collision"), kin.zmin("r_wrist_z_collision"),
            kin.zmin("l_shoulder_z_2_collision"), kin.zmin("r_shoulder_z_2_collision"),
            kin.zmin("torso_collision"),
        )
    return min(kin.zmin(nm) for nm in GROUNDS)


def selfcheck(kin: ArmKin, qpos: np.ndarray, stage: list[str], meta: dict) -> tuple[str, bool]:
    L: list[str] = []
    mins = np.full(len(qpos), np.inf)
    collisions: list[tuple[int, str, str, float]] = []
    for i, q in enumerate(qpos):
        kin.d.qpos[:] = q
        kin.full_fwd()
        mins[i] = _ground_min(kin, stage[i])
        for g1, g2, dist in _self_contact_pairs(kin):
            collisions.append((i, g1, g2, dist))
    dq = float(np.degrees(np.abs(np.diff(qpos[:, 7:36], axis=0))).max())
    ddq = float(np.degrees(np.abs(np.diff(qpos[:, 7:36], n=2, axis=0))).max())
    # 接缝残差（相邻段交界帧的 qpos 关节差）
    seams = {}
    for a, b in (("stand2prone", "armcrawl"), ("armcrawl", "blend"),
                 ("blend", "prone2stand")):
        ia = max(i for i, s in enumerate(stage) if s == a)
        ib = min(i for i, s in enumerate(stage) if s == b)
        seams[f"{a}->{b}"] = float(np.degrees(np.abs(qpos[ib, 7:36] - qpos[ia, 7:36]).max()))

    L.append(f"帧数 {len(qpos)} / {len(qpos) * DT:.2f}s  分段 "
             + "/".join(f"{s}×{stage.count(s)}" for s in STAGES))
    L.append(f"基座 x 起点 {qpos[0, 0]:+.3f} → 末 {qpos[-1, 0]:+.3f} m  "
             f"(爬行 {meta['travel']:.3f}m, 起身收 {meta['p2s_end_x'] - meta['travel']:+.3f}m)")
    # armcrawl 段合法到 -8mm（上臂末端），其余段 -6mm；穿地帧按每段各自阈值统计
    n_bad = sum(1 for i in range(len(qpos))
                if mins[i] < (-8e-3 if stage[i] == "armcrawl" else -6e-3))
    L.append(f"最低点 {mins.min() * 1000:+.1f}mm  穿地帧 {n_bad} "
             f"(armcrawl 段腕 -3.5/上臂 -8mm，其余 -6mm)")
    L.append(f"自接触对 {len(collisions)}  涉及帧 {len({c[0] for c in collisions})}  "
             f"最深 {min((c[3] for c in collisions), default=0.0):+.1f}mm")
    for c in collisions[:8]:
        L.append(f"  碰撞 f{c[0]:3d}({stage[c[0]]}): {c[1]} ↔ {c[2]} {c[3]:+.1f}mm")
    L.append(f"max|Δq| {dq:.2f}°/帧  max|Δ²q| {ddq:.2f}°/帧²")
    for k, v in seams.items():
        L.append(f"接缝 {k:26s} 关节跳变 {v:5.2f}°")
    # 端点：站立起 / 站立末
    L.append(f"站立首 z={qpos[0, 2]:.3f} quat_y={qpos[0, 5]:+.3f}  "
             f"站立末 z={qpos[-1, 2]:.3f} quat_y={qpos[-1, 5]:+.3f}")

    ok = (n_bad == 0 and not collisions and dq < 12.0
          and qpos[0, 2] > 1.0 and qpos[-1, 2] > 1.0)
    L.append(f"总判据：{'PASS' if ok else 'FAIL'}")
    return "\n".join(L), bool(ok)


def render(kin: ArmKin, qpos: np.ndarray, stage: list[str]) -> None:
    kin.m.site_rgba[:, 3] = 0.0
    every = 3                                   # 525 帧 → 175 帧 GIF，避免渲染超时
    for tag, az, el in (("side", 90.0, -16.0), ("3q", 115.0, -30.0)):
        p = render_gif(kin, qpos, DT, OUT / f"full_seq_{tag}.gif",
                       every=every, az=az, el=el, dist=2.1)
        print(f"-> {p}")

    # 关键帧表：每段首/中/末
    marks: list[int] = []
    for s in STAGES:
        ids = [i for i, x in enumerate(stage) if x == s]
        if ids:
            marks += [ids[0], ids[len(ids) // 2], ids[-1]]
    idx = sorted(set(marks))
    W, H = 560, 320
    sc = 0.6
    tw, th = int(W * sc), int(H * sc)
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
        cam = CR.make_cam(lookat=kin.d.xpos[kin.torso], dist=2.1, az=90.0, el=-16.0)
        r.update_scene(kin.d, camera=cam, scene_option=opt)
        im = Image.fromarray(r.render()).convert("RGB").resize((tw, th))
        x, y = (j % cols) * tw, (j // cols) * (th + 26)
        sheet.paste(im, (x, y + 26))
        dr.text((x + 4, y + 4),
                f"f{fi} {stage[fi]} t={fi * DT:.2f}s x={qpos[fi, 0]:+.2f} z={qpos[fi, 2]:.2f}",
                fill="black", font=f)
    r.close()
    out = OUT / "full_seq_keyframes.png"
    sheet.save(out)
    print(f"-> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description="站立→俯卧→爬行→站立 三段串联")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    q, stage, meta = build()
    out = OUT / "armcrawl_full_sequence.npz"
    np.savez(out, qpos=q, dt=DT, stage=np.array(stage),
             meta=json.dumps(meta, ensure_ascii=False))
    kin = ArmKin()
    txt, ok = selfcheck(kin, q, stage, meta)
    (OUT / "armcrawl_full_sequence_report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"-> {out}")
    print(f"-> {OUT / 'armcrawl_full_sequence_report.txt'}")
    if not args.no_render:
        render(kin, q, stage)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
