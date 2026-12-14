"""本地自检：不依赖 ROS2 / colcon，验证 5 份匍匐 ONNX 的适配层与 Mod 配置。

用法（在包目录下）：
    python mods/com.bxi.armcrawl_actions/verify_policy.py

检查：
  1. 5 份 ONNX 可加载，metadata 驱动 obs 维度（134/136）与分块偏移正确
  2. 逐帧 q_target = q_ref + scale*clip(raw) 与直接 ORT 推理对拍 <1e-3；
     previous_action 回填截幅前 raw
  3. 帧数 243/486/100，末帧封顶与 finished 正确；loop_reset 回首帧
  4. 参考表 md5 / 键完整 / 三条 turn 首帧一致；clip_rad 与权威字典一致
  5. 坏 p2s ONNX 拦截（必须是 model_7999.pt 导出版）
  6. mod.yaml 事件 pair 冲突检查 + 组合键配置解析 + 摇杆节奏量化
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import yaml

_FW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_FW))

_EXPECTED_MD5 = "f1ee6d0f6733e8c76d5c206b52a8d938"
# model_7999.pt 导出版；坏版（08-01-49，末帧 z≈0.09 摔倒）md5=2eb0cc30...
_EXPECTED_P2S_ONNX_MD5 = "0f70cc09aeaa4be337f6843e6e70e887"
_EXPECTED_FRAMES = {
    "stand2prone": 243,
    "prone2stand": 486,
    "armcrawl_straight": 100,
    "armcrawl_left": 100,
    "armcrawl_right": 100,
}
_EXPECTED_DIM = {"stand2prone": 134, "prone2stand": 134}
_EXPECTED_CLIP = {
    "stand2prone": (0.30, 0.15, 0.30),
    "prone2stand": (0.40, 0.20, 0.40),
    "armcrawl_straight": (0.40, 0.20, 0.45),
    "armcrawl_left": (0.40, 0.20, 0.45),
    "armcrawl_right": (0.40, 0.20, 0.45),
}


def _load_mod():
    def ensure(name):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m
        return sys.modules[name]

    for n in ("com", "com.bxi"):
        ensure(n)
    pkg = ensure("com.bxi.armcrawl_actions")
    pkg.__path__ = [str(Path(__file__).resolve().parent)]
    spec = importlib.util.spec_from_file_location(
        "com.bxi.armcrawl_actions.armcrawl_residual_policy",
        str(Path(__file__).resolve().parent / "armcrawl_residual_policy.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub_ament():
    if "ament_index_python" in sys.modules:
        return
    stub = types.ModuleType("ament_index_python")
    pkg = types.ModuleType("ament_index_python.packages")
    pkg.PackageNotFoundError = RuntimeError
    pkg.get_package_prefix = lambda _name: ""
    sys.modules["ament_index_python"] = stub
    sys.modules["ament_index_python.packages"] = pkg


def main() -> int:
    sp = _load_mod()
    from bxi_example_py_elf3.framework.inference.api import InferenceFrame
    from bxi_example_py_elf3.framework.joints import JointStateView
    from bxi_example_py_elf3.policies.joints import ELF3_POLICY_JOINTS
    import onnxruntime as ort

    here = Path(__file__).resolve().parent
    assets = here / "assets"
    ref_path = assets / "armcrawl_ref_v1.npz"
    layout = ELF3_POLICY_JOINTS
    dof = layout.dof_num
    failures: list[str] = []

    # ---------------------------------------------------------------- 文件
    onnx_files = {
        "stand2prone": "armcrawl_stand2prone.onnx",
        "prone2stand": "armcrawl_prone2stand.onnx",
        "armcrawl_straight": "armcrawl_turn_straight.onnx",
        "armcrawl_left": "armcrawl_turn_left.onnx",
        "armcrawl_right": "armcrawl_turn_right.onnx",
    }
    missing = [str(assets / f) for f in onnx_files.values() if not (assets / f).exists()]
    if not ref_path.exists():
        missing.append(str(ref_path))
    if missing:
        print("[FAIL] 缺少资源：", *missing, sep="\n  - ")
        return 2
    md5 = hashlib.md5(ref_path.read_bytes()).hexdigest()
    if md5 != _EXPECTED_MD5:
        failures.append(f"参考表 md5 {md5} != {_EXPECTED_MD5}")

    ref = np.load(ref_path, allow_pickle=False)
    for mode, file_name in onnx_files.items():
        for term in ("q", "z", "xy", "heading"):
            key = f"{mode}/{term}"
            if key not in ref:
                failures.append(f"参考表缺键 {key}")

    # 三条 turn 首帧应完全一致（策略切换不跳变的前提）
    firsts = [np.asarray(ref[f"{m}/q"][0], dtype=np.float32)
              for m in ("armcrawl_straight", "armcrawl_left", "armcrawl_right")]
    first_gap = max(float(np.max(np.abs(a - b))) for a in firsts for b in firsts)
    if first_gap > 1e-4:
        failures.append(f"三条 turn 的 q_ref[0] 不一致，max diff={first_gap:.2e}")
    for m in ("armcrawl_straight", "armcrawl_left", "armcrawl_right"):
        q = np.asarray(ref[f"{m}/q"], dtype=np.float32)
        cycle_gap = float(np.max(np.abs(q[0] - q[-1])))
        print(f"  {m}: q_ref[0] vs [-1] max diff = {cycle_gap:.4f} rad")
    print(f"  参考表 md5={md5}, turn q_ref[0] max diff={first_gap:.2e}")

    # ---------------------------------------------------------------- 策略
    policies = {}
    for mode, file_name in onnx_files.items():
        onnx_path = assets / file_name
        policy = sp.ArmcrawlResidualPolicy(
            str(onnx_path), str(ref_path), mode=mode
        )
        policies[mode] = policy
        exp_dim = _EXPECTED_DIM.get(mode, 136)
        print(f"\n=== {mode}: obs_dim={policy._obs_dim}, frames={policy.frames}, "
              f"terms={'+'.join(policy._terms)} ===")
        if policy._obs_dim != exp_dim:
            failures.append(f"{mode}: obs_dim {policy._obs_dim} != {exp_dim}")
        if policy.frames != _EXPECTED_FRAMES[mode]:
            failures.append(
                f"{mode}: frames {policy.frames} != {_EXPECTED_FRAMES[mode]}"
            )
        if policy._obs_offsets.get("traj_xy_err") != (130, 2):
            failures.append(f"{mode}: traj_xy_err 偏移错误")
        if mode.startswith("armcrawl_"):
            if policy._obs_offsets.get("heading_err") != (134, 2):
                failures.append(f"{mode}: heading_err 偏移应为 (134,2)")
            h = np.asarray(ref[f"{mode}/heading"], dtype=np.float32)
            print(f"  ref heading 0→末: {h[0]:+.4f} → {h[-1]:+.4f} rad")

        leg, waist, arm = _EXPECTED_CLIP[mode]
        expected_clip = np.full(dof, arm, dtype=np.float32)
        expected_clip[0:3] = waist
        expected_clip[3:15] = leg
        if not np.allclose(policy._clip_rad, expected_clip, atol=1e-6):
            failures.append(f"{mode}: clip_rad 与权威字典不一致")
        if policy._scale.shape != (dof,):
            failures.append(f"{mode}: action_scale 形状错误")

        if mode == "prone2stand":
            # metadata.run_path 在导出脚本里一律是 "local"，只能按文件 md5 拦截坏版。
            actual = hashlib.md5(onnx_path.read_bytes()).hexdigest()
            if actual != _EXPECTED_P2S_ONNX_MD5:
                failures.append(
                    f"prone2stand ONNX md5={actual} != {_EXPECTED_P2S_ONNX_MD5} "
                    "(可能误用 08-01-49 坏版，末帧 z≈0.09)"
                )

        # 合成观测逐帧对拍（含 heading_err）
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        q = np.zeros(dof, dtype=np.float32)
        q[0] = -0.6
        q[3] = -1.1
        q[6] = 1.9
        q[15] = -1.2
        dq = np.zeros(dof, dtype=np.float32)
        frame = InferenceFrame(
            joints=JointStateView(layout, q, dq, 0),
            quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            angular_velocity=np.zeros(3, dtype=np.float32),
            command=np.zeros(3, dtype=np.float32),
        )
        for k in range(6):
            ref_idx = policy.frame
            out = policy.step(frame, 0.02, advance=True)
            raw = np.asarray(sess.run(None, {"obs": policy._obs})[0]).reshape(-1)
            a = np.clip(raw, -policy._clip_rad / policy._scale,
                        policy._clip_rad / policy._scale)
            expected = policy._q_ref[ref_idx] + policy._scale * a
            err = float(np.max(np.abs(out.joints.position - expected)))
            if err > 1e-3:
                failures.append(f"{mode} k={k}: q_target 偏差 {err:.2e}")
            if not np.allclose(policy._previous_action, raw, atol=1e-6):
                failures.append(f"{mode} k={k}: previous_action 不是截幅前 raw")
        # 推进到末帧 / finished / loop_reset
        for _ in range(policy.frames + 5):
            policy.step(frame, 0.02, advance=True)
        if not policy.finished() or policy.frame != policy.frames - 1:
            failures.append(f"{mode}: 末帧 finished/frame 不正确")
        policy.loop_reset()
        if policy.frame != 0:
            failures.append(f"{mode}: loop_reset 未回首帧")

    # 100 帧循环边界的目标连续性：用参考姿态（不是合成零姿态）检查 blend
    from bxi_example_py_elf3.framework.inference.api import InferenceFrame as _IF
    from bxi_example_py_elf3.framework.joints import JointStateView as _JSV

    for mode in ("armcrawl_straight", "armcrawl_left", "armcrawl_right"):
        pol = policies[mode]
        pol.reset_to_start()
        f = _IF(
            joints=_JSV(layout, np.zeros(dof, dtype=np.float32),
                        np.zeros(dof, dtype=np.float32), 0),
            quat_wxyz=np.asarray(ref[f"{mode}/quat"][0], dtype=np.float32),
            angular_velocity=np.zeros(3, dtype=np.float32),
            command=np.zeros(3, dtype=np.float32),
        )
        for _ in range(pol.frames + 5):
            f.joints.position[:] = pol.q_ref()
            f.joints.velocity[:] = 0.0
            f.quat_wxyz[:] = np.asarray(ref[f"{mode}/quat"][pol.frame], dtype=np.float32)
            pol.step(f, 0.02, advance=True)
        old_target = pol._target.copy()
        pol.loop_reset()
        f.joints.position[:] = pol.q_ref()
        f.quat_wxyz[:] = np.asarray(ref[f"{mode}/quat"][0], dtype=np.float32)
        pol.step(f, 0.02, advance=True)
        jump = float(np.max(np.abs(pol._target - old_target)))
        print(f"  {mode}: 循环边界 max|Δq_target| = {jump:.4f} rad")
        if jump > 0.10:
            failures.append(f"{mode}: 循环边界目标跳变 {jump:.4f} rad > 0.10")

    # 航向公式：俯卧四元数下不能用直立 yaw（会恒给 180°）
    y = sp.body_yaw(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64))
    if abs(y) > 1e-6:
        failures.append(f"body_yaw 俯卧公式自检失败: {y}")

    # ---------------------------------------------------------------- Mod 配置
    mod_cfg = yaml.safe_load((here / "mod.yaml").read_text(encoding="utf-8"))
    if mod_cfg.get("id") != "com.bxi.armcrawl_actions":
        failures.append("mod.yaml id 错误")
    events = mod_cfg.get("events", {})
    toggle = events.get("armcrawl_toggle", {})
    if not isinstance(toggle, dict) or "require_held" not in toggle:
        failures.append("armcrawl_toggle 缺少 require_held")
    else:
        print(f"\n  combo: x={toggle.get('slot')}={toggle.get('value')}, "
              f"TR={toggle['require_held'].get('slot')}="
              f"{toggle['require_held'].get('value')}, "
              f"debounce={toggle.get('debounce_cycles')}")
    if mod_cfg.get("enable") is not False:
        print("  [提示] mod.yaml enable=true：上机前必须完成按键标定")

    _stub_ament()
    from bxi_example_py_elf3.framework.runtime.mod_loader import _validate_remote_inputs

    states = {}
    for state_name in mod_cfg.get("states", {}):
        states[f"com.bxi.armcrawl_actions/{state_name}"] = {
            "transitions": {"on_event": {}}
        }
    states["com.bxi.basic_actions/normal"] = {"transitions": {"on_event": {}}}
    def _canonical(event: str) -> str:
        return event if "/" in event else f"com.bxi.armcrawl_actions/{event}"

    for rule in mod_cfg.get("routes", []):
        src = rule["from"]
        if "/" not in src:
            src = f"com.bxi.armcrawl_actions/{src}"
        states.setdefault(src, {"transitions": {"on_event": {}}})[
            "transitions"
        ]["on_event"][_canonical(rule["event"])] = {"to": rule["to"]}
    for rule in mod_cfg.get("actions", []):
        src = rule["from"]
        if "/" not in src:
            src = f"com.bxi.armcrawl_actions/{src}"
        states.setdefault(src, {"transitions": {"on_event": {}}})[
            "transitions"
        ]["on_event"][_canonical(rule["event"])] = {"action": rule["action"]}
    # 外部急停事件由厂家 Mod 声明，这里只补 stub 的 slot 绑定
    all_events = {
        f"com.bxi.armcrawl_actions/{k}": v for k, v in events.items()
    }
    all_events["com.bxi.basic_actions/zero_torque"] = {"slot": "btn_2", "value": 1}
    try:
        _validate_remote_inputs(states, all_events)
        print("  mod.yaml 事件 pair 冲突检查: PASS")
    except ValueError as exc:
        failures.append(f"mod.yaml 事件冲突: {exc}")

    # 摇杆节奏量化
    spec = importlib.util.spec_from_file_location(
        "com.bxi.armcrawl_actions.state", str(here / "state.py")
    )
    state_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = state_mod
    spec.loader.exec_module(state_mod)
    strides = [(v, state_mod.stride_from_stick(v)) for v in (0.0, 0.04, 0.1, 0.5, 1.0)]
    print("  摇杆节奏:", strides)
    if strides[0][1] != 0 or strides[-1][1] != 1:
        failures.append("stride_from_stick 死区/满杆映射错误")

    if failures:
        print("\n[FAIL] 问题:")
        for f in failures:
            print("  -", f)
        return 1
    print("\n[OK] 5 份匍匐 ONNX 适配层 + Mod 配置自检全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
