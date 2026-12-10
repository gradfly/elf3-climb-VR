#!/usr/bin/env python3
"""在训练机 mjlab 环境里连续回放 Elf3-Crawl-Omni 三段策略，导出 mp4（可选 GIF）。

为什么不用本机 verify_crawl_omni_sim.py
---------------------------------------
本机 `elf3_play.build_model` 的模型/执行器与训练机 mjlab 环境有差异，
同一个 ONNX 在本机闭环会前扑摔倒，而训练机 play 回放姿态正常（2026-12-10
实测：训练机 stand2crawl 第100帧正常微蹲，本机第34步 xy 前冲 0.477 m）。
因此**连续动作验证以训练机 mjlab 环境为准**，本脚本照抄已在服务器跑通的
`export_squat_video.py`（ManagerBasedRlEnv + rgb_array + 流式 FrameSink），
并把「单段」改成「三段连续、段间不 reset、逐段切换 checkpoint/policy」。

用法（训练机、仓库根目录）
-------------------------
    MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/python \
        scripts/export_crawl_video.py --out ~/crawl_omni_all.mp4

    # 只跑一段 / 改时长 / 改机位
    MUJOCO_GL=egl .venv/bin/python scripts/export_crawl_video.py \
        --only crawl --steps 1040 --every 2 --out ~/crawl.mp4
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

# mode -> (任务 ID, 实验目录, 默认步数=参考帧数)
# 三段帧数来自参考表：stand2crawl 289 / crawl 1039 / crawl2stand 266
MODES = {
    "stand2crawl": ("Elf3-Crawl-Omni-Stand2Crawl-Play", "elf3_crawl_omni_stand2crawl", 290),
    "crawl":       ("Elf3-Crawl-Omni-Crawl-Play",       "elf3_crawl_omni_crawl",       1040),
    "crawl2stand": ("Elf3-Crawl-Omni-Crawl2Stand-Play", "elf3_crawl_omni_crawl2stand", 270),
}
SEQ = ("stand2crawl", "crawl", "crawl2stand")


def _ckpt_for(exp: str, run_hint: str | None) -> str:
    """找实验目录下指定 run（或最新 run）里迭代数最大的完好 ckpt。"""
    root = Path("logs") / "rsl_rl" / exp
    if not root.is_dir():
        raise FileNotFoundError(f"没有实验目录 {root}")
    runs = ([root / run_hint] if run_hint else
            sorted((p for p in root.iterdir() if p.is_dir()),
                   key=lambda p: p.stat().st_mtime, reverse=True))
    for r in runs:
        pts = []
        for p in r.glob("model_*.pt"):
            m = re.search(r"model_(\d+)\.pt$", p.name)
            if m and p.stat().st_size > 4096:
                pts.append((int(m.group(1)), p))
        if pts:
            return str(max(pts, key=lambda t: t[0])[1])
    raise FileNotFoundError(f"{root}/{run_hint or ''} 下没有完好 ckpt")


def _unwrap(env):
    seen = 0
    while hasattr(env, "unwrapped") and seen < 5:
        inner = env.unwrapped
        if inner is env:
            break
        env = inner
        seen += 1
    return env


def _bind_camera(base, env_i, dist, elev, azim):
    try:
        import mujoco
    except ImportError:
        return None, True
    r = getattr(base, "_offline_renderer", None)
    cam = getattr(r, "_cam", None) if r is not None else None
    if cam is None:
        print("[warn] 拿不到离屏相机，用默认机位")
        return None, True
    cam.distance, cam.elevation, cam.azimuth = float(dist), float(elev), float(azim)
    try:
        body_id = int(base.scene["robot"].indexing.root_body_id)
        cam.type = int(mujoco.mjtCamera.mjCAMERA_TRACKING.value)
        cam.fixedcamid = -1
        cam.trackbodyid = body_id
        return cam, True
    except Exception as e:
        print(f"[warn] 跟踪相机设不上（{e!r}），退化为默认机位")
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE.value)
        cam.trackbodyid = -1
        return cam, False


def _root_xyz(base, env_i):
    try:
        pos = base.scene["robot"].data.root_pos_w
        return np.asarray(pos[env_i].detach().cpu().tolist(), dtype=float)
    except Exception:
        return None


class FrameSink:
    """流式写 mp4；照抄 export_squat_video.py。"""

    def __init__(self, out: Path, fps: float):
        self.out, self.fps, self.n = out, fps, 0
        self._writer = None
        self._buf = []
        try:
            import imageio_ffmpeg
            self._writer = imageio_ffmpeg.write_frames(
                str(out), (1280, 720), fps=int(round(fps)),
                codec="libx264", quality=6, output_params=["-crf", "20"])
            self._writer.send(None)
            print("[info] mp4 writer = imageio_ffmpeg")
        except Exception as e:
            print(f"[warn] imageio_ffmpeg 不可用（{e!r}），试 cv2")
            try:
                import cv2
                self._writer = cv2.VideoWriter(
                    str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
                print("[info] mp4 writer = opencv")
            except Exception as e2:
                print(f"[warn] cv2 也不可用（{e2!r}），攒帧后一次写")
                self._writer = None

    def add(self, frame):
        arr = np.asarray(frame)
        if self._writer is not None:
            if hasattr(self._writer, "send"):
                self._writer.send(arr)
            else:
                self._writer.write(arr[:, :, ::-1] if arr.ndim == 3 else arr)
        else:
            self._buf.append(arr)
        self.n += 1

    def close(self) -> bool:
        try:
            if hasattr(self._writer, "send"):
                self._writer.close()
            elif self._writer is not None:
                self._writer.release()
            elif self._buf:
                import mediapy
                mediapy.write_video(str(self.out), self._buf, fps=self.fps)
            return self.out.exists() and self.out.stat().st_size > 0
        except Exception as e:
            print(f"[warn] FrameSink.close 失败：{e!r}")
            return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=SEQ, default=None, help="只跑一段（默认三段连续）")
    ap.add_argument("--steps", type=int, default=None, help="每段步数覆盖（默认参考帧数）")
    ap.add_argument("--runs", nargs=3, default=[None, None, None], metavar=("S2C", "CRAWL", "C2S"),
                    help="三段各自的 run 目录名（默认各取最新 run）")
    ap.add_argument("--out", default="crawl_omni_all.mp4")
    ap.add_argument("--every", type=int, default=2, help="每 N 步取一帧")
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--record-env", type=int, default=0)
    ap.add_argument("--dist", type=float, default=3.0)
    ap.add_argument("--elev", type=float, default=-45.0)
    ap.add_argument("--azim", type=float, default=200.0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    seq = [args.only] if args.only else list(SEQ)
    every = max(1, int(args.every))
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    # 三段共用同一任务族 env（Play），段间只切 policy 不 reset
    task0, exp0, _ = MODES[seq[0]]
    try:
        env_cfg = load_env_cfg(task0, play=True)
        agent_cfg = load_rl_cfg(task0)
    except KeyError:
        from mjlab.tasks.registry import list_tasks
        have = sorted(t for t in list_tasks() if "Crawl-Omni" in t)
        print(f"[ERR] 任务 {task0!r} 没注册。当前相关任务：{have or '（无）'}")
        print("      先跑：bash train/install_task.sh")
        return 2
    env_cfg.scene.num_envs = args.num_envs
    try:
        env_cfg.viewer.width, env_cfg.viewer.height = args.width, args.height
    except Exception:
        pass
    try:
        env_cfg.observations["actor"].enable_corruption = False
    except Exception:
        pass

    # 每段 policy + ckpt
    policies = {}
    for i, mode in enumerate(seq):
        task, exp, def_steps = MODES[mode]
        run_hint = args.runs[SEQ.index(mode)] if not args.only else args.runs[SEQ.index(mode)]
        ckpt = _ckpt_for(exp, run_hint)
        runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
        runner = runner_cls  # 稍后用 env 构造（所有段同 env）
        policies[mode] = (task, exp, ckpt, int(args.steps if args.steps is not None else def_steps))
        print(f"[info] {mode}: task={task} ckpt={ckpt} steps={policies[mode][3]}")

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode="rgb_array")
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    base = _unwrap(env)
    dt = float(getattr(base, "step_dt", 0.02) or 0.02)
    fps = args.fps if args.fps is not None else (1.0 / dt) / every
    print(f"[info] device={device} env={args.num_envs} dt={dt:.4f} fps={fps:.2f} out={out}")

    # 逐段构造 policy（共享同一个 env）
    policy_by_mode = {}
    for mode, (task, exp, ckpt, _n) in policies.items():
        runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
        r = runner_cls(env, asdict(agent_cfg), device=device)
        try:
            r.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
        except Exception as e:
            print(f"[warn] {mode} load(load_cfg=) 失败（{e!r}），退回标准签名")
            r.load(str(ckpt), map_location=device)
        policy_by_mode[mode] = r.get_inference_policy(device=device)

    cam, tracks = _bind_camera(base, args.record_env, args.dist, args.elev, args.azim)
    sink = FrameSink(out, fps)

    out_reset = env.reset()
    obs = out_reset[0] if isinstance(out_reset, tuple) else out_reset
    t0 = time.time()
    step_i = 0
    render_err = 0
    try:
        for mode in seq:
            pol = policy_by_mode[mode]
            n_steps = policies[mode][3]
            print(f"[info] === 段 {mode}: {n_steps} 步 ===", flush=True)
            for k in range(n_steps):
                with torch.no_grad():
                    actions = pol(obs)
                step_out = env.step(actions)
                obs = step_out[0]

                if step_i % every == 0:
                    if cam is not None and not tracks:
                        xyz = _root_xyz(base, args.record_env)
                        if xyz is not None:
                            try:
                                cam.lookat[:] = xyz.tolist()
                            except Exception:
                                pass
                    try:
                        fr = base.render()
                        if fr is not None:
                            sink.add(fr[args.record_env] if getattr(fr, "ndim", 0) == 4 else fr)
                    except Exception as e:
                        render_err += 1
                        if render_err <= 2:
                            print(f"[warn] 第 {step_i} 步渲染失败：{e!r}")
                        if render_err >= 10:
                            print("[ERR] 连续渲染失败，提前停止")
                            break
                step_i += 1
                if (k + 1) % 200 == 0 or k + 1 == n_steps:
                    el = time.time() - t0
                    print(f"[info] {mode} {k+1}/{n_steps}，累计 {sink.n} 帧，"
                          f"耗时 {el:.1f}s", flush=True)
    finally:
        ok = sink.close()
        try:
            env.close()
        except Exception:
            pass

    if not ok or sink.n == 0:
        print("[ERR] 一帧都没录到。检查 MUJOCO_GL=egl / render_mode / 显存")
        return 3
    print(f"[OK] mp4 已导出：{out}  ({sink.n} 帧 @ {fps:.1f} fps，"
          f"{sink.n/fps:.1f}s，{out.stat().st_size/1e6:.1f}MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
