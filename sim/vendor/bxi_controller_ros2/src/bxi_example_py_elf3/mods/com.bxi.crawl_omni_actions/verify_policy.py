"""本地自检：不依赖 ROS2 / colcon，直接验证三份爬行 ONNX 的适配层。

用法（在 FW 目录下）：
    python mods/com.bxi.crawl_omni_actions/verify_policy.py

检查：
  1. 三份 ONNX 能被 CrawlOmniResidualPolicy 加载
     （metadata 8 键 + joint_names 31 + observation_names 10 项 134 维 + shape 对拍）
  2. obs 分块严格按 metadata observation_names 顺序（含 traj_xy_err:2），无 history
  3. 残差后处理 q_target = q_ref + scale*clip(a) 与直接 ORT 推理逐帧一致
  4. 帧计数推进到 T-1、finished 正确（三段都是有限时长，无 hold 锁帧）
  5. last_action 回填的是截幅前 raw（不是 clip 后）
  6. 参考表三段都有 q/z/xy/up，且 xy 长度 = q 帧数（爬行进度跟踪必需）

这是数值自检（合成观测），闭环动力学验证见 launch/verify_crawl_omni_sim.py。
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

_FW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_FW))


def _load_mod():
    def ensure(name):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m
        return sys.modules[name]

    for n in ("com", "com.bxi"):
        ensure(n)
    pkg = ensure("com.bxi.crawl_omni_actions")
    pkg.__path__ = [str(Path(__file__).resolve().parent)]
    spec = importlib.util.spec_from_file_location(
        "com.bxi.crawl_omni_actions.crawl_omni_residual_policy",
        str(Path(__file__).resolve().parent / "crawl_omni_residual_policy.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    sp = _load_mod()
    from bxi_example_py_elf3.framework.inference.api import InferenceFrame
    from bxi_example_py_elf3.framework.joints import JointStateView
    from bxi_example_py_elf3.policies.joints import ELF3_POLICY_JOINTS
    import onnxruntime as ort

    here = Path(__file__).resolve().parent
    assets = here / "assets"
    ref_path = assets / "crawl_omni_ref_v1.npz"
    layout = ELF3_POLICY_JOINTS  # JointLayout
    dof = layout.dof_num

    failures = []
    missing = [str(assets / f"crawl_omni_{m}.onnx") for m in sp.MODES
               if not (assets / f"crawl_omni_{m}.onnx").exists()]
    if not ref_path.exists():
        missing.append(str(ref_path))
    if missing:
        print("[FAIL] 缺少文件（请先训练导出 + 烘焙参考表）：")
        for p in missing:
            print("  -", p)
        return 2

    # 参考表结构检查（三段 q/z/xy/up 齐全、长度一致）
    ref = np.load(ref_path, allow_pickle=False)
    for m in sp.MODES:
        for term in ("q", "z", "xy", "up"):
            key = f"{m}/{term}"
            if key not in ref:
                failures.append(f"参考表缺键 {key}")
                continue
            arr = np.asarray(ref[key])
            if term == "q":
                if arr.ndim != 2 or arr.shape[1] != dof:
                    failures.append(f"{key}: 形状 {arr.shape} != [T,{dof}]")
                frames = arr.shape[0]
            elif arr.shape[0] != frames:
                failures.append(f"{key}: 帧数 {arr.shape[0]} != q 帧数 {frames}")
        if f"{m}/xy" in ref and np.asarray(ref[f"{m}/xy"]).shape[1] != 2:
            failures.append(f"{m}/xy: 第二维应为 2")

    for mode in sp.MODES:
        onnx_path = assets / f"crawl_omni_{mode}.onnx"
        policy = sp.CrawlOmniResidualPolicy(str(onnx_path), str(ref_path), mode=mode)
        print(f"\n=== {mode}: obs_dim={policy._obs_dim}, frames={policy.frames} ===")
        print(f"  obs terms: {'+'.join(policy._terms)}")
        if policy._obs_dim != 134:
            failures.append(f"{mode}: obs_dim {policy._obs_dim} != 134")
        if policy._terms != sp._OBS_TERMS:
            failures.append(f"{mode}: observation_names 顺序不对")
        if policy._obs_offsets.get("traj_xy_err") != (130, 2):
            failures.append(f"{mode}: traj_xy_err 偏移应为 (130,2)，"
                            f"实际 {policy._obs_offsets.get('traj_xy_err')}")
        if policy._scale.shape != (dof,):
            failures.append(f"{mode}: action_scale 形状 {policy._scale.shape}")

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        expect_frames = int(np.asarray(ref[f"{mode}/q"]).shape[0])
        if policy.frames != expect_frames:
            failures.append(f"{mode}: ONNX 策略帧数 {policy.frames} != 参考表 {expect_frames}")

        # 合成观测：趴姿附近的合理关节角，逐帧推 6 步并与直接 ORT 后处理对拍
        for k in range(6):
            q = np.zeros(dof, dtype=np.float32)
            q[0] = -0.6                    # 腰前倾（趴姿）
            q[3] = -1.1                    # 髋
            q[6] = 1.9                     # 膝
            q[15] = -1.2                   # 肩撑地
            dq = np.zeros(dof, dtype=np.float32)
            frame = InferenceFrame(
                joints=JointStateView(layout, q, dq, 0),
                quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                angular_velocity=np.zeros(3, dtype=np.float32),
                command=np.zeros(3, dtype=np.float32),
            )
            ref_idx = policy.frame
            out = policy.step(frame, 0.02, advance=True)
            if out.joints.position.shape != (dof,):
                failures.append(f"{mode}: 输出形状 {out.joints.position.shape}")
                break
            # step 内先算 q_target 再 advance，用推进前帧号的 q_ref 复算
            raw = np.asarray(sess.run(None, {"obs": policy._obs})[0]).reshape(-1)
            a = np.clip(raw, -policy._clip_rad / policy._scale,
                        policy._clip_rad / policy._scale)
            expected = policy._q_ref[ref_idx] + policy._scale * a
            err = float(np.max(np.abs(out.joints.position - expected)))
            if err > 1e-3:
                failures.append(f"{mode} k={k}: q_target 偏差 {err:.2e}")
            if not np.allclose(policy._previous_action, raw, atol=1e-6):
                failures.append(f"{mode} k={k}: previous_action != 截幅前 raw")

        # 推进到末帧，检查 finished / 帧号封顶
        for _ in range(expect_frames + 5):
            policy.step(frame, 0.02, advance=True)
        if not policy.finished():
            failures.append(f"{mode}: 推进 {expect_frames}+5 步仍未 finished")
        if policy.frame != expect_frames - 1:
            failures.append(f"{mode}: frame {policy.frame} != {expect_frames - 1}")
        print(f"  末帧 frame={policy.frame}, finished={policy.finished()}, "
              f"ref xy 首/末={np.round(policy._xy_ref[0],3)}/"
              f"{np.round(policy._xy_ref[-1],3)}")

    if failures:
        print("\n[FAIL] 问题:")
        for f in failures:
            print("  -", f)
        return 1
    print("\n[OK] 三份爬行 ONNX 适配层数值自检全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
