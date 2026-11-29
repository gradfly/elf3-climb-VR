"""bake_showcase.py —— 把五段参考动作串成一条连贯表演回放。

    python web/tools/bake_showcase.py

顺序（用户要求的 5 个动作，全部 50 Hz / 36 维网页 qpos）：

    1 蹲下爬行  assets/motion_crawl.bin            649 帧  站立→蹲下→撑地→趴姿→4 个爬行循环
    2 起立      prone_standup_traj.npz **倒放**    249 帧  趴姿→收腿→手撑→蹲→站
    3 高跳      assets/motion_longjump_hi.bin      311 帧  自驱摆臂 + 蹬腿
    4 走正步    assets/motion_goose_walk.bin       340 帧  前进 3.152 m 后收步立正
    5 敬礼      assets/motion_salute.bin           225 帧  抬手→保持→礼毕

段间插入 20 / 30 / 10 / 50 帧 smootherstep 过渡，末尾 25 帧立正定格。
（每段的首帧与前一段过渡末帧重复，拼接时丢掉，帧数因此是 649/249/311/340/225。）

为什么「起立」要倒放
--------------------
仓库里没有「趴姿 → 站姿」的现成轨迹：`prone_standup_traj.npz` 名字叫 standup，
内容其实是 **站立 → 蹲下 → 双手撑地 → 双脚后伸 → 趴姿**（爬行序列的入场段）。
逐帧 IK 生成的准静态轨迹倒放就是一条合法的起身轨迹，落地/自碰撞特性逐帧不变，
不需要额外造动作。``squat_extreme_up_traj.npz`` 是「深蹲 → 站」，首帧与趴姿差
1.93 rad，接不上爬行末帧，所以不用。

拼接的两处关键点
----------------
* **整段刚体对齐**：每段按「首帧位姿 = 上一段末帧位姿」做一次刚体变换
  （位置 p -> pA + R·(p-p0)，四元数 q -> (qA⊗q0⁻¹)⊗q）。这样爬行走到的 1.1 m、
  高跳落点的 8.8 cm、正步的 3.15 m 会逐段累加，不会倒着滑回原点；高跳落地时
  带 -4.8° 的 yaw，正步段也跟着转过去，行进方向与朝向保持一致。
* **过渡段只插值关节、基座沿用前段末帧**（与 build_parade_sequence.py 同一套做法）。
  过渡两端要么同为趴姿（爬行→起立）、要么同为站姿（其余三处），基座高度不变，
  所以插值不会把机器人压进地面或凭空抬起来。

与其余 bake_*.py 一样是纯运动学回放：网页端只做 mj_kinematics + 插值，不跑
mj_step、没有 onnxruntime，所以不会摔倒。改完 assets 记得跑
``node web/tools/make-manifest.mjs``（本脚本只产 motion_*.bin/.json，不进清单）。

    python web/tools/bake_showcase.py --blend-goose 75 --hold 50
    python web/tools/bake_showcase.py --name showcase2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # web/tools
WEB = HERE.parent
ASSETS = WEB / "assets"
REPO = WEB.parent
WEB_XML = ASSETS / "elf3.xml"
DEFAULT_SRC = (REPO / "sim" / "vendor" / "bxi_controller_ros2" / "src"
               / "bxi_example_py_elf3" / "data" / "mujoco_simulation")

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from bake_climb import save                                    # noqa: E402
from bake_squat import build_qpos_remap, foot_min_z, visual_geoms  # noqa: E402


def repo_rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO)).replace("\\", "/")
    except ValueError:
        return str(p.resolve()).replace("\\", "/")


def smootherstep(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * x * (x * (x * 6 - 15) + 10)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(w,x,y,z) ⊗ (w,x,y,z)。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """列向量形式的世界旋转矩阵 R（v' = R v）。"""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def normalize_quat(frames: np.ndarray) -> float:
    """整段四元数归一化 + 统一 w>=0（避免 slerp 走长弧），返回最大修正量。"""
    q = frames[:, 3:7]
    n = np.linalg.norm(q, axis=1)
    frames[:, 3:7] = q / n[:, None]
    flip = frames[:, 3] < 0
    frames[flip, 3:7] *= -1.0
    return float(np.abs(n - 1.0).max())


def load_motion(name: str) -> tuple[np.ndarray, dict]:
    """读 assets/motion_<name>.bin（float32 行优先，36 维）。"""
    jp, bp = ASSETS / f"motion_{name}.json", ASSETS / f"motion_{name}.bin"
    if not (jp.is_file() and bp.is_file()):
        raise SystemExit(f"[错误] 找不到 motion_{name}.bin/.json，先跑对应的 bake_*.py")
    meta = json.loads(jp.read_text(encoding="utf-8"))
    arr = np.fromfile(bp, dtype="<f4")
    need = int(meta["nframes"]) * int(meta["nq"])
    if arr.size != need:
        raise SystemExit(f"[错误] motion_{name}.bin 有 {arr.size} 个 float，期望 {need}")
    if abs(float(meta["fps"]) - 50.0) > 1e-6:
        raise SystemExit(f"[错误] motion_{name} fps={meta['fps']}，本脚本按 50 Hz 拼接")
    return arr.reshape(int(meta["nframes"]), int(meta["nq"])).astype(np.float64), meta


def load_standup_reversed(model) -> tuple[np.ndarray, Path]:
    """源 npz 38 维 → 网页 36 维，并倒放成「趴姿 → 站姿」。"""
    src = DEFAULT_SRC / "prone_standup_traj.npz"
    if not src.is_file():
        raise SystemExit(f"[错误] 找不到 {src}（先跑 launch/prone_crawl.py）")
    with np.load(src, allow_pickle=True) as z:
        names = [str(s) for s in z["joint_names"]]
        q38 = np.asarray(z["qpos"], dtype=np.float64).copy()
        dt = float(z["dt"])
    if abs(dt - 0.02) > 1e-9 or q38.shape[1] != 38:
        raise SystemExit(f"[错误] prone_standup_traj.npz 格式异常：{q38.shape}, dt={dt}")
    ix = build_qpos_remap(model, names)
    q36 = q38[:, ix].copy()
    normalize_quat(q36)
    # 末帧（趴姿）变成首帧：倒放后就是收腿 → 手撑 → 蹲 → 站
    return q36[::-1].copy(), src


def align_segment(seg: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """把整段按首帧位姿刚体对齐到 anchor（上一段末帧），关节角原样保留。"""
    p0, q0 = seg[0, 0:3], seg[0, 3:7]
    pa, qa = anchor[0:3], anchor[3:7]
    dq = quat_mul(qa, quat_conj(q0))
    # 位置的刚体变换只取 yaw：高跳落地帧带 1e-3 rad 级的横滚/俯仰残差，
    # 若原样带进 3.15 m 的正步位移，段末会被抬/压 6 mm，脚底就不贴地了。
    # 姿态四元数仍用完整 dq（首帧姿态严格等于 anchor），只是位移不跟着倾斜。
    dq_yaw = np.array([dq[0], 0.0, 0.0, dq[3]], dtype=np.float64)
    dq_yaw /= np.linalg.norm(dq_yaw)
    rot = quat_to_rot(dq_yaw)
    out = seg.copy()
    out[:, 0:3] = pa + (seg[:, 0:3] - p0) @ rot.T
    out[:, 3:7] = np.stack([quat_mul(dq, q) for q in seg[:, 3:7]])
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def blend_frames(anchor: np.ndarray, first: np.ndarray, n: int) -> np.ndarray:
    """anchor 末帧 → 后段首帧的关节 smootherstep 过渡；基座沿分 anchor（两端同姿态）。"""
    out = np.repeat(anchor[None, :], n, axis=0)
    for k in range(1, n + 1):
        s = smootherstep(k / n)
        out[k - 1, 7:] = anchor[7:] * (1 - s) + first[7:] * s
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="showcase", help="motion 名（默认 showcase）")
    ap.add_argument("--blend-crawl", type=int, default=20,
                    help="爬行 → 起立 过渡帧数（默认 20 = 0.4 s）")
    ap.add_argument("--blend-standup", type=int, default=30,
                    help="起立 → 高跳 过渡帧数（默认 30 = 0.6 s）")
    ap.add_argument("--blend-jump", type=int, default=10,
                    help="高跳 → 正步 过渡帧数（默认 10 = 0.2 s）")
    ap.add_argument("--blend-goose", type=int, default=50,
                    help="正步 → 敬礼 过渡帧数（默认 50 = 1.0 s，与 parade_seq 一致）")
    ap.add_argument("--hold", type=int, default=25,
                    help="末尾立正定格帧数（默认 25 = 0.5 s）")
    ap.add_argument("--foot-tol", type=float, default=0.12,
                    help="全程允许的视觉最低点（米；趴姿手 mesh 有已知 -9 cm 遗留）")
    ap.add_argument("--ground-tol", type=float, default=0.02,
                    help="站姿贴地段允许的视觉最低点偏差（米）")
    args = ap.parse_args()
    for k in ("blend_crawl", "blend_standup", "blend_jump", "blend_goose", "hold"):
        if getattr(args, k) < 1:
            raise SystemExit(f"[错误] --{k.replace('_', '-')} 必须 >= 1")

    import mujoco  # noqa: E402
    model = mujoco.MjModel.from_xml_path(str(WEB_XML))
    data = mujoco.MjData(model)
    geom_ids = visual_geoms(model)
    if not geom_ids:
        raise SystemExit("[错误] 网页模型里找不到 group 2 的视觉 MESH")
    if model.nq != 36:
        raise SystemExit(f"[错误] 网页模型 nq={model.nq}，脚本按 36 维拼接")

    t0 = time.time()
    crawl, _ = load_motion("crawl")
    standup, standup_src = load_standup_reversed(model)
    jump, _ = load_motion("longjump_hi")
    goose, _ = load_motion("goose_walk")
    salute, _ = load_motion("salute")
    for nm, arr in (("crawl", crawl), ("jump", jump), ("goose", goose),
                    ("salute", salute)):
        normalize_quat(arr)

    segs = [
        ("crawl", "蹲下爬行", crawl, args.blend_crawl, "prone"),
        ("standup", "起立（趴姿 → 站姿）", standup, args.blend_standup, "mixed"),
        ("longjump", "高跳", jump, args.blend_jump, "air"),
        ("goose", "走正步", goose, args.blend_goose, "ground"),
        ("salute", "敬礼", salute, 0, "ground"),
    ]

    chunks: list[np.ndarray] = []
    parts: list[dict] = []
    total = 0

    def add(action: str, label: str, arr: np.ndarray, contact: str):
        nonlocal total
        chunks.append(arr)
        parts.append(dict(action=action, label=label, frames=int(len(arr)),
                          start_frame=total, end_frame=total + len(arr) - 1,
                          duration_s=round(len(arr) / 50.0, 3), contact=contact))
        total += len(arr)

    add(segs[0][0], segs[0][1], segs[0][2], segs[0][4])
    anchor = segs[0][2][-1].copy()
    seams: dict[str, float] = {}
    for i in range(1, len(segs)):
        action, label, seg, _, contact = segs[i]
        # 过渡帧数属于「前一段 → 本段」这条接缝，存在前一段的配置里
        nblend = segs[i - 1][3]
        aligned = align_segment(seg, anchor)
        # 对齐后首帧基座必须严格等于前段末帧，否则过渡末帧会和后段首帧错开
        gap = float(np.abs(aligned[0, 0:7] - anchor[0:7]).max())
        if gap > 1e-9:
            raise SystemExit(f"[错误] {action} 对齐后基座仍有 {gap:.3e} 偏差")
        seam = float(np.abs(anchor[7:] - aligned[0, 7:]).max())
        seams[f"{segs[i-1][0]}_to_{action}"] = round(seam, 6)
        bl = blend_frames(anchor, aligned[0], nblend)
        add("blend", f"{segs[i-1][1]} → {label} 过渡", bl,
            "prone" if i == 1 else "ground")
        body = aligned[1:]          # 首帧与过渡末帧重复，丢掉
        add(action, label, body, contact)
        anchor = body[-1].copy()

    hold = np.repeat(anchor[None, :], args.hold, axis=0)
    add("hold", "立正定格", hold, "ground")

    frames = np.concatenate(chunks, axis=0)
    n = len(frames)
    dt = 0.02
    fps = 1.0 / dt

    print(f"网页模型：{WEB_XML}（nq={model.nq}）")
    print(f"起立源　：{repo_rel(standup_src)}（38→36 重映射 + 倒放）")
    print("\n=== 分段 ===")
    for p in parts:
        print(f"  {p['label']:28s} {p['frames']:4d} 帧  "
              f"f{p['start_frame']:4d}~{p['end_frame']:4d}  {p['duration_s']:5.2f} s")
    print(f"  合计 {n} 帧 = {n * dt:.2f} s")
    print("=== 接缝（过渡前的最大关节差），过渡段把它摊到多帧 ===")
    for k, v in seams.items():
        print(f"  {k:24s} {v:.4f} rad")

    # ---------------- 自检 ----------------
    errs = []
    qn = np.linalg.norm(frames[:, 3:7], axis=1)
    if float(np.abs(qn - 1.0).max()) > 1e-6:
        errs.append(f"四元数未归一化（最大偏差 {np.abs(qn - 1).max():.2e}）")
    diff_j = np.abs(np.diff(frames[:, 7:], axis=0))
    jump_max = float(diff_j.max())
    # 0.5495 rad 是 motion_longjump_hi.bin 自带（f102 起跳瞬间），不是拼接引入的：
    # 拼接质量另由下面「过渡段内部」的严格判据保证。
    if jump_max > 0.60:
        errs.append(f"单帧关节跳变 {jump_max:.3f} rad > 0.60（源数据上限 0.5495）")
    blend_jump = max(
        float(diff_j[p["start_frame"]:p["end_frame"]].max())
        for p in parts if p["action"] == "blend")
    if blend_jump > 0.10:
        errs.append(f"过渡段内部单帧跳变 {blend_jump:.3f} rad > 0.10（接缝不够平滑）")
    dx = np.diff(frames[:, 0])
    back_k = int(dx.argmin())
    back = float(dx[back_k])
    travel_x = float(frames[-1, 0] - frames[0, 0])
    back_part = next(p["label"] for p in parts
                     if p["start_frame"] <= back_k <= p["end_frame"])
    print(f"\n=== 数值 ===\n  单帧最大关节跳变 {jump_max:.4f} rad（高跳源数据自带），"
          f"过渡段内部最大 {blend_jump:.4f} rad，"
          f"\n  X 向推进 {travel_x:.4f} m，单帧最大回退 {-back * 1000:.2f} mm "
          f"@ f{back_k}（{back_part}）")

    print("\n=== 逐帧视觉落地自检 ===")
    lows = np.asarray([foot_min_z(model, data, row, geom_ids) for row in frames])
    lo, hi = float(lows.min()), float(lows.max())
    print(f"  全程最低 {lo * 100:+.2f} cm @ f{int(lows.argmin())}，"
          f"最高 {hi * 100:+.2f} cm")
    for p in parts:
        a, b = p["start_frame"], p["end_frame"] + 1
        seg_lo, seg_hi = float(lows[a:b].min()), float(lows[a:b].max())
        print(f"  {p['label']:28s} {seg_lo * 100:+7.2f} ~ {seg_hi * 100:+7.2f} cm")
        if p["contact"] == "ground" and (seg_lo < -args.ground_tol
                                         or seg_hi > args.ground_tol):
            errs.append(f"{p['label']} 脚底没贴地（{seg_lo * 100:+.2f}~"
                        f"{seg_hi * 100:+.2f} cm）")
    if lo < -args.foot_tol:
        errs.append(f"全程最低点 {lo * 100:+.2f} cm < -{args.foot_tol * 100:.0f} cm")
    if errs:
        raise SystemExit("[错误] " + "\n       ".join(errs))

    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                   for j in range(1, model.njnt)]
    actions = [p["action"] for p in parts if p["action"] not in ("blend", "hold")]
    seq = dict(
        parts=parts,
        seams=seams,
        blend_frames=dict(crawl=args.blend_crawl, standup=args.blend_standup,
                          jump=args.blend_jump, goose=args.blend_goose),
        hold_frames=args.hold,
        actions=actions,
        total_travel_x_m=round(travel_x, 4),
        source_npz=[repo_rel(standup_src)],
        note=("每段按首帧位姿刚体对齐到上一段末帧（位置随朝向旋转，位移逐段累加）；"
              "过渡段只插值关节、基座沿用前段末帧，两端同为趴姿或同为站姿。"
              "起立段由 prone_standup_traj.npz 倒放得到。"),
    )
    stats = dict(
        frames=n, durationS=round(n / fps, 3), fps=fps,
        footMinZCm=round(lo * 100, 2), footMaxZCm=round(hi * 100, 2),
        maxJointJumpRad=round(jump_max, 4),
        blendMaxJumpRad=round(blend_jump, 4),
        seamMaxDiffRad=max(seams.values()),
        travelX=round(travel_x, 4),
        maxBackStepMm=round(-back * 1000, 3),
        crawlFrames=int(parts[0]["frames"]),
        standupFrames=int(next(p["frames"] for p in parts if p["action"] == "standup")),
        longjumpFrames=int(next(p["frames"] for p in parts if p["action"] == "longjump")),
        gooseFrames=int(next(p["frames"] for p in parts if p["action"] == "goose")),
        saluteFrames=int(next(p["frames"] for p in parts if p["action"] == "salute")),
        blendFrames=sum(p["frames"] for p in parts if p["action"] == "blend"),
        holdFrames=args.hold,
    )
    meta = dict(
        fps=fps, dt=dt, model="elf3.xml",
        scene="平地（回放时自动隐藏两套台阶）", policy=None,
        camera="showcase", jointNames=joint_names,
        kind="showcase", name=args.name,
        label="参考动作 · 连贯表演（爬行 → 起立 → 高跳 → 正步 → 敬礼）",
        loop=False, freezeAtEnd=True, action="showcase_sequence",
        source=("web/tools/bake_showcase.py 把已有 motion_*.bin 五段按刚体位姿对齐后串联；"
                "起立段来自 prone_standup_traj.npz 倒放；纯运动学装配"
                "（无策略网络、不跑 mj_step）"),
        refNpz=repo_rel(standup_src),
        stats=stats,
        sequence=seq,
    )
    print("\n=== 写出 ===")
    save(args.name, np.ascontiguousarray(frames, dtype=np.float32), meta)

    print("\n=== 回归 ===")
    got = json.loads((ASSETS / f"motion_{args.name}.json").read_text(encoding="utf-8"))
    nbytes = (ASSETS / got["bin"]).stat().st_size
    arr = np.fromfile(ASSETS / got["bin"], dtype="<f4").reshape(-1, got["nq"])
    ok = (got["nq"] == model.nq and got["nframes"] == n
          and got["kind"] == "showcase" and got["loop"] is False
          and len(got["sequence"]["parts"]) == len(parts)
          and nbytes == got["nq"] * got["nframes"] * 4
          and np.allclose(arr, frames, atol=2e-6)
          and np.array_equal(got["jointNames"], joint_names))
    print(f"  [{'OK' if ok else 'FAIL'}] {n} 帧 × {got['nq']} = "
          f"{nbytes / 1024:.1f} KB，5 段 + 4 过渡 + 定格，"
          f"bin 与内存逐元素一致")
    print(f"\n耗时 {time.time() - t0:.1f} s")
    print(f"浏览器打开：http://localhost:8080/?motion={args.name}&scene=single")
    print("改完 assets 记得跑：node web/tools/make-manifest.mjs")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
