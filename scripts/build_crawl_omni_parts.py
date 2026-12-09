"""把 OmniRetarget 重定向出来的一整条 crawl 轨迹切成三段 npz。

输入（OmniRetarget → holosoma 的 robot_retarget.py 产物，复制到仓库）：
    logs/export/crawl_omni_source.npz
      必须含 qpos[T, 36]（= 7 浮基 [w,x,y,z,x,y,z] + 29 关节）、
      joint_names[29]、dt（50 Hz 转换后应为 0.02）。
      若来自 convert_data_format_mj.py（无 qpos 键），本脚本会用
      body_pos_w/body_quat_w/joint_pos 拼出等价的 36 维 qpos。

输出（三段，基座 x 连续，可依次回放）：
    logs/export/crawl_omni_stand2crawl.npz   站立 -> 趴姿
    logs/export/crawl_omni_crawl.npz         趴姿向前爬行
    logs/export/crawl_omni_crawl2stand.npz   趴姿 -> 站立
  每段 qpos[T, 38]（末尾补 head_z/head_y 两列 0，与 build_*_ref.py 一致），
  末尾追加 freeze_s 秒冻结帧（重复末帧）。

分段依据：基座高度 z（站立 > z_stand，爬行 < z_crawl）。阈值不是硬编码的
0.85/0.30 —— LAFAN1 crawl 的趴姿高度由重定向实测决定，所以默认用
「首帧 z」与「z 的最低 10% 分位」自动定标，也允许命令行覆盖。

用法：
    python scripts/build_crawl_omni_parts.py
    python scripts/build_crawl_omni_parts.py --z-stand 0.85 --z-crawl 0.35
    python scripts/build_crawl_omni_parts.py --freeze-s 1.0 --no-gif
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO / "logs/export/crawl_omni_source.npz"
DEFAULT_OUT = REPO / "logs/export"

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


def _load_source(path: Path) -> tuple[np.ndarray, float, list[str]]:
    """读 qpos[T,36] / dt / joint_names；兼容 conversion 输出的拼装。"""
    if not path.is_file():
        raise SystemExit(f"[ERR] 找不到 {path}\n"
                         "      先跑 OmniRetarget robot_retarget.py 并把结果复制过来")
    with np.load(path, allow_pickle=True) as d:
        keys = list(d)
        if "qpos" in d:
            qpos = np.asarray(d["qpos"], dtype=np.float64)
        elif "joint_pos" in d and "body_pos_w" in d:
            # convert_data_format_mj.py 的输出：base 用 torso body 的位姿，
            # 关节取前 29 列（顺序需与 JOINT_NAMES 一致，调用方需核对日志）。
            base_pos = np.asarray(d["body_pos_w"], dtype=np.float64)
            base_quat = np.asarray(d["body_quat_w"], dtype=np.float64)
            jp = np.asarray(d["joint_pos"], dtype=np.float64)
            names = [str(s) for s in d.get("body_names", [])]
            if "torso_link" in names:
                bi = names.index("torso_link")
            else:
                bi = 1  # body 0 通常是 world
            base6 = np.concatenate([base_quat[:, bi, :], base_pos[:, bi, :]], axis=-1)
            qpos = np.concatenate([base6, jp[:, :29]], axis=-1)
            print(f"[warn] 源无 qpos 键，已从 body_pos_w/body_quat_w/joint_pos 拼装；"
                  f"body 索引={bi}（核对 joint_names 顺序！）")
        else:
            raise SystemExit(f"[ERR] {path} 既无 qpos 也无 joint_pos+body_pos_w：{keys}")
        dt = float(d["dt"]) if "dt" in d else (1.0 / float(d["fps"]) if "fps" in d else 0.02)
        names = ([str(s) for s in d["joint_names"]] if "joint_names" in d
                 else ([str(s) for s in d["dof_name_list"]] if "dof_name_list" in d else []))

    if qpos.shape[1] < 36:
        raise SystemExit(f"[ERR] qpos 列数 {qpos.shape[1]} < 36")
    if names and list(names) != JOINT_NAMES:
        print(f"[warn] joint_names 与 JOINT_NAMES 不一致，按位置取 [7:36]：\n{names}")
    return qpos, dt, names


def _freeze(qpos: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return qpos
    return np.concatenate([qpos, np.tile(qpos[-1:], (n, 1))], axis=0)


def _align_x(q: np.ndarray, target: float) -> None:
    """把一段的首帧 x 平移到 target（原地修改）。"""
    q[:, 0] += target - float(q[0, 0])


def _write_one(action: str, qpos36: np.ndarray, dt: float, names: list[str],
               out_dir: Path, freeze_s: float, desc: str,
               source: str) -> Path:
    n_freeze = int(round(freeze_s / dt))
    q = _freeze(qpos36, n_freeze)
    # 补 head_z/head_y 两列 0 -> 38 维，与 build_*_ref.py 的 qpos[:,7:36] 取法一致
    if q.shape[1] == 36:
        q = np.concatenate([q, np.zeros((len(q), 2), dtype=np.float64)], axis=-1)
    n = len(q)
    meta = dict(
        source_action=source,
        description=desc,
        frames_before_freeze=n - n_freeze,
        freeze_frames=n_freeze,
        freeze_duration_s=round(n_freeze * dt, 4),
        frames_total=n,
        duration_s=round((n - 1) * dt, 4),
        dt=dt, hz=round(1.0 / dt, 3),
        z_start=round(float(q[0, 2]), 4),
        z_end=round(float(q[-1, 2]), 4),
        travel_x_m=round(float(q[-1, 0] - q[0, 0]), 4),
        qpos_layout="0:3 xyz | 3:7 quat | 7:36 29 joints | 36:38 passive",
        builder="omniretarget",
    )
    out = out_dir / f"crawl_omni_{action}.npz"
    np.savez_compressed(
        out, action=action, qpos=q, time=np.arange(n, dtype=np.float64) * dt,
        dt=dt, joint_names=np.asarray(names or JOINT_NAMES),
        meta=json.dumps(meta, ensure_ascii=False),
    )
    print(f"[OK] {out.name}: {n} 帧 / {meta['duration_s']:.2f} s  "
          f"z {meta['z_start']:.3f}→{meta['z_end']:.3f}  "
          f"x {q[0,0]:+.3f}→{q[-1,0]:+.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="把 OmniRetarget crawl 轨迹切成三段")
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--freeze-s", type=float, default=1.0)
    ap.add_argument("--z-stand", type=float, default=None,
                    help="站立判定高度；默认取首帧 z 的 0.9 倍")
    ap.add_argument("--z-crawl", type=float, default=None,
                    help="爬行判定高度；默认取 z 的 10%% 分位 + 0.05")
    ap.add_argument("--no-gif", action="store_true", help="保留参数（当前不产 GIF）")
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    q, dt, names = _load_source(src)
    if q.shape[0] < 30:
        raise SystemExit(f"[ERR] 轨迹太短：{q.shape[0]} 帧")

    z = q[:, 2]
    z_stand = args.z_stand if args.z_stand is not None else float(z[0] * 0.9)
    z_crawl = args.z_crawl if args.z_crawl is not None else float(np.percentile(z, 10) + 0.05)
    if z_crawl >= z_stand:
        raise SystemExit(f"[ERR] z_crawl({z_crawl:.3f}) >= z_stand({z_stand:.3f})，"
                         "用 --z-stand/--z-crawl 显式指定")
    print(f"分段阈值：z_stand={z_stand:.3f}  z_crawl={z_crawl:.3f}  "
          f"(z 全程 {z.min():.3f}~{z.max():.3f})")

    crawl_idx = np.where(z < z_crawl)[0]
    if len(crawl_idx) == 0:
        raise SystemExit("[ERR] 没有找到 crawl 段（z 从未低于阈值）；"
                         "检查重定向质量或调 --z-crawl")
    i0, i1 = int(crawl_idx[0]), int(crawl_idx[-1])
    if i0 < 4 or i1 > len(q) - 5:
        print("[warn] 爬行段几乎贴着轨迹两端；若 LAFAN 序列本身不含起卧，"
              "crawl2stand 会用关节插值合成（见下）")

    # 第一段：站立 -> 趴姿（含 crawl 开始前几帧）
    seg1 = q[: i0 + 1].copy()
    if len(seg1) < 5:
        raise SystemExit("[ERR] stand2crawl 段不足 5 帧")

    # 第二段：趴姿爬行
    seg2 = q[i0 : i1 + 1].copy()
    _align_x(seg2, float(seg1[-1, 0]))

    # 第三段：趴姿 -> 站立
    if i1 + 1 < len(q) - 2:
        seg3 = q[i1:].copy()
    else:
        # 序列不含起立：用末帧趴姿 -> 首帧站姿做 60 帧关节插值
        n_interp = 60
        stand0 = q[0].copy()
        start = q[i1].copy()
        seg3 = np.linspace(0.0, 1.0, n_interp)[:, None]
        blended = start[None, :] * (1 - seg3) + stand0[None, :] * seg3
        # base 位姿保持趴姿起点 + 只把 z 抬回站立，避免瞬移
        blended[:, :3] = start[:3]
        blended[:, 3:7] = start[3:7]
        blended[:, 2] = np.linspace(float(start[2]), float(stand0[2]), n_interp)
        seg3 = blended
        print("[info] 源序列无独立起立段，crawl2stand 由 60 帧关节插值合成")
    # 2026-12-10 修复：起立段必须**原地**完成。源 OmniRetarget 的 y 会从
    # crawl 末帧（实测 -4.996）插值回全局 0，而 _align_x 只管 x 不管 y，
    # 导致 crawl2stand 参考相对位移 ≈5 m，出生即被 traj_xy_far(1.0) 判死。
    # 把 y 钉在 crawl 末帧 → 起立段只有 z 抬升 + x 微移，无假水平漂移。
    # 注意：seg1/seg2 一行未改，stand2crawl 段数据逐字节不变（保住 checkpoint）。
    seg3[:, 1] = float(seg2[-1, 1])
    _align_x(seg3, float(seg2[-1, 0]))

    _write_one("stand2crawl", seg1, dt, names, out_dir, args.freeze_s,
               "站立 -> 趴姿（OmniRetarget）", src.name)
    _write_one("crawl", seg2, dt, names, out_dir, args.freeze_s,
               "趴姿向前爬行（OmniRetarget）", src.name)
    _write_one("crawl2stand", seg3, dt, names, out_dir, args.freeze_s,
               "趴姿 -> 站立（OmniRetarget）", src.name)

    # 段间 x 连续性自检：第二段首帧 x 应等于第一段末帧 x（冻结尾重复末帧）
    d12 = float(seg2[0, 0] - seg1[-1, 0])
    d23 = float(seg3[0, 0] - seg2[-1, 0])
    print(f"段间 x 差：1→2 = {d12:.6f}，2→3 = {d23:.6f}（必须为 0.000000）")
    if abs(d12) > 1e-6 or abs(d23) > 1e-6:
        raise SystemExit("[ERR] 段间 x 不连续")


if __name__ == "__main__":
    main()
