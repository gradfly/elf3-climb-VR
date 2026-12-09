"""OmniRetarget 爬行三段 ONNX 的适配层（obs 拼装 + 残差后处理 + 参考帧计数）。

三份 ONNX（crawl_omni_stand2crawl / crawl_omni_crawl / crawl_omni_crawl2stand）：
  - INPUT  obs [1, 134] —— 比 squat 的 132 维多 traj_xy_err(2)
  - OUTPUT actions [1, 29] —— **残差**，不是关节目标
  - 12 键 metadata；归一化已烘焙进图，部署侧不能再归一化
  - joint_names 31 个（末两个被动头关节），action 29 维

obs 分块（严格按 metadata 的 observation_names 顺序，逐项查 _TERM_SIZES 算偏移）：
  0:3   base_lin_vel       真机无 odom → 填 0
  3:6   base_ang_vel       IMU 角速度
  6:9   projected_gravity  IMU 四元数反投影
  9:40  joint_pos          29 关节 + 头关节 0(2)（相对 default 的偏差）
  40:71 joint_vel          29 关节速度 + 头关节 0(2)
  71:100 actions           上一步**截幅前 raw** 输出
  100:129 traj_joint_err   q_meas - q_ref[frame]
  129:130 traj_height_err  真机无基座高度 → 填 0（勿填 -z_ref，会 OOD）
  130:132 traj_xy_err      真机无 odom → 填 0（训练噪声 ±0.01 同量级）
  132:134 traj_progress    [sin(pi*p), cos(pi*p)]

动作后处理：q_target = q_ref[frame] + scale * clip(a, -clip_rad/scale, +clip_rad/scale)
clip_rad = 腰 0.20 / 腿 0.40 / 臂 0.45 rad（趴姿靠手撑起，臂余量必须放大）。

真机硬缺口：无 odom（base_lin_vel / traj_xy_err）、无基座高度（traj_height_err）、
无头关节编码器。这三路填 0 是训练噪声内的近似；若实机长回合漂移 > 0.5 m，
需补 odom 或重新训练（不要直接改这里）。
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from bxi_example_py_elf3.framework.inference.api import InferenceFrame, PolicyOutput
from bxi_example_py_elf3.framework.inference.contract import PolicyJointContract
from bxi_example_py_elf3.framework.inference.model import ModelSpec
from bxi_example_py_elf3.framework.inference.policy import JointPolicy
from bxi_example_py_elf3.framework.inference.runtime import (
    InferenceRuntime,
    default_runtime,
)
from bxi_example_py_elf3.framework.joints import JointParameterSet
from bxi_example_py_elf3.framework.mod_api.geometry import get_gravity_orientation
from bxi_example_py_elf3.policies.joints import ELF3_POLICY_JOINTS

DT = 0.02

# 每个观测项的维数（与训练侧 crawl_omni_env_cfg._build_observations 一一对应）
_TERM_SIZES = {
    "base_lin_vel": 3, "base_ang_vel": 3, "projected_gravity": 3,
    "joint_pos": 31, "joint_vel": 31, "actions": 29,
    "traj_joint_err": 29, "traj_height_err": 1, "traj_xy_err": 2,
    "traj_progress": 2,
}
# 期望的 10 项 134 维观测顺序（严格按训练侧字典构造序）
_OBS_TERMS = (
    "base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
    "actions", "traj_joint_err", "traj_height_err", "traj_xy_err", "traj_progress",
)

# 残差限幅（rad）：腰 3 / 腿 12 / 臂 14，顺序与 ELF3_POLICY_JOINTS 一致
_CLIP_WAIST = 0.20
_CLIP_LEG = 0.40
_CLIP_ARM = 0.45

MODES = ("stand2crawl", "crawl", "crawl2stand")


def _csv_floats(value: str) -> np.ndarray:
    return np.fromstring(value, sep=",", dtype=np.float32)


def _make_clip_rad(dof: int) -> np.ndarray:
    clip = np.full(dof, _CLIP_ARM, dtype=np.float32)
    clip[0:3] = _CLIP_WAIST
    clip[3:15] = _CLIP_LEG
    clip[15:dof] = _CLIP_ARM
    return clip


class CrawlOmniResidualPolicy(JointPolicy):
    """一份爬行 ONNX + 一条参考时间轴 = 一个可回放的残差策略。"""

    joint_contract = PolicyJointContract(
        observation=ELF3_POLICY_JOINTS,
        action=ELF3_POLICY_JOINTS,
    )

    def __init__(
        self,
        onnx_path: str,
        ref_table_path: str,
        *,
        mode: Literal["stand2crawl", "crawl", "crawl2stand"],
        gain_scale: float = 1.0,
        runtime: InferenceRuntime | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.gain_scale = float(gain_scale)

        spec = ModelSpec.portable_onnx(
            onnx_path, input_names=("obs",), output_names=("actions",)
        )
        self._runtime = runtime or default_runtime()
        self._backend = self._runtime.open_backend(spec, backend=backend)
        metadata = dict(self._backend.metadata)

        self._validate_metadata(metadata)

        self._parameters = JointParameterSet.from_arrays(
            self.joint_contract.action,
            default_position=_csv_floats(metadata["default_joint_pos"])[:29],
            kp=_csv_floats(metadata["joint_stiffness"]),
            kd=_csv_floats(metadata["joint_damping"]),
            action_scale=_csv_floats(metadata["action_scale"]),
        )
        self._head_default = _csv_floats(metadata["default_joint_pos"])[29:31]
        if self._head_default.shape != (2,):
            raise ValueError("default_joint_pos metadata must carry 31 values")

        self._scale = self._parameters.action_scale
        self._clip_rad = _make_clip_rad(self.joint_contract.action.dof_num)

        # 参考表：三段各有自己的 key（与 export_onnx.py CRAWL_OMNI_MODES 一致）
        ref = np.load(ref_table_path, allow_pickle=False)
        if f"{mode}/q" not in ref:
            raise ValueError(f"crawl-omni reference table has no key {mode}/q")
        self._q_ref = np.asarray(ref[f"{mode}/q"], dtype=np.float32)
        self._z_ref = np.asarray(ref[f"{mode}/z"], dtype=np.float32)
        self._xy_ref = np.asarray(ref[f"{mode}/xy"], dtype=np.float32)
        self._up_ref = np.asarray(ref[f"{mode}/up"], dtype=np.float32)
        self._frames = int(self._q_ref.shape[0])
        if (self._frames < 2 or self._z_ref.shape[0] != self._frames
                or self._xy_ref.shape[0] != self._frames
                or self._up_ref.shape[0] != self._frames):
            raise ValueError("bad crawl-omni reference table shape")
        self._last_frame = self._frames - 1

        self._obs = np.zeros((1, self._obs_dim), dtype=np.float32)
        self._inputs = {"obs": self._obs}
        self._previous_action = np.zeros(
            self.joint_contract.action.dof_num, dtype=np.float32
        )
        self._action_checkpoint = np.empty_like(self._previous_action)
        self._frame = 0.0
        self._target = self._target_buffer.position

        self._backend.warmup(self._inputs, self._runtime.options.warmup_runs)
        self.reset_to_start()

    # ------------------------------------------------------------------ metadata
    def _validate_metadata(self, metadata: dict[str, str]) -> None:
        required = (
            "joint_names", "default_joint_pos", "joint_stiffness", "joint_damping",
            "action_scale", "observation_names", "observation_terms_scale",
            "observation_terms_history_length",
        )
        missing = [key for key in required if key not in metadata]
        if missing:
            raise ValueError(f"crawl-omni ONNX metadata missing keys: {missing}")

        names = tuple(n.strip() for n in metadata["joint_names"].split(","))
        if names[:29] != self.joint_contract.observation.names:
            raise ValueError("crawl-omni ONNX joint_names[:29] does not match ELF3_POLICY_JOINTS")
        if len(names) != 31:
            raise ValueError(f"expected 31 joint_names in metadata, got {len(names)}")

        terms = tuple(t.strip() for t in metadata["observation_names"].split(","))
        if terms != _OBS_TERMS:
            raise ValueError(
                f"observation_names mismatch for crawl-omni (expected 134-dim {_OBS_TERMS}): {terms}"
            )
        self._terms = terms
        offsets: dict[str, tuple[int, int]] = {}
        off = 0
        for t in terms:
            size = _TERM_SIZES.get(t)
            if size is None:
                raise ValueError(f"unknown observation term {t!r} in metadata")
            offsets[t] = (off, size)
            off += size
        self._obs_offsets = offsets
        self._obs_dim = off

        hist = _csv_floats(metadata["observation_terms_history_length"])
        if np.any(hist != 0.0):
            raise ValueError("crawl-omni ONNX unexpectedly uses observation history")
        scale = _csv_floats(metadata["observation_terms_scale"])
        if scale.shape != (len(terms),) or np.any(scale != 1.0):
            raise ValueError("unexpected observation_terms_scale")

        shape = self._backend.input_shape("obs")
        if len(shape) != 2 or shape[1] != self._obs_dim:
            raise ValueError(
                f"obs input shape {shape} != metadata-derived dim {self._obs_dim} (terms: {terms})"
            )

    # ------------------------------------------------------------------ 参考接口
    @property
    def frame(self) -> int:
        return int(round(self._frame))

    @property
    def frames(self) -> int:
        return self._frames

    def up_ref(self, idx: int | None = None) -> np.ndarray:
        i = self.frame if idx is None else idx
        return self._up_ref[min(int(i), self._last_frame)]

    def xy_ref(self, idx: int | None = None) -> np.ndarray:
        i = self.frame if idx is None else idx
        return self._xy_ref[min(int(i), self._last_frame)]

    def z_ref(self, idx: int | None = None) -> float:
        i = self.frame if idx is None else idx
        return float(self._z_ref[min(int(i), self._last_frame)])

    def reset_to_start(self) -> None:
        self._frame = 0.0
        self._previous_action.fill(0.0)
        np.copyto(self._target, self._q_ref[0])
        self.publish_output(
            self._target,
            self._parameters.kp * self.gain_scale,
            self._parameters.kd * self.gain_scale,
            completed=self.finished(),
        )

    def reset(self, frame: InferenceFrame | None = None) -> None:
        """兼容 preheat_model(model.reset(inference_frame)) 的调用约定。"""
        self.reset_to_start()

    def _advance(self, dt: float) -> None:
        self._frame = min(self._frame + dt / DT, self._last_frame)

    def finished(self, trim: int = 0) -> bool:
        return self._frame >= (self._last_frame - trim)

    # ------------------------------------------------------------------ obs
    def _build_obs(self, frame: InferenceFrame, joints, q_ref) -> np.ndarray:
        """按 metadata 声明的观测项逐块拼装（偏移由 _obs_offsets 决定）。"""
        obs = self._obs[0]
        for name in self._terms:
            start, size = self._obs_offsets[name]
            if name == "base_lin_vel":                # 真机无 odom
                obs[start:start + size] = 0.0
            elif name == "base_ang_vel":
                obs[start:start + size] = frame.angular_velocity
            elif name == "projected_gravity":
                obs[start:start + size] = get_gravity_orientation(frame.quat_wxyz)
            elif name == "joint_pos":
                obs[start:start + 29] = joints.position - self._parameters.default_position
                obs[start + 29:start + 31] = 0.0
            elif name == "joint_vel":
                obs[start:start + 29] = joints.velocity
                obs[start + 29:start + 31] = 0.0
            elif name == "actions":                   # 截幅前 raw
                obs[start:start + size] = self._previous_action
            elif name == "traj_joint_err":
                obs[start:start + size] = joints.position - q_ref
            elif name == "traj_height_err":           # 真机无基座高度 → 填 0
                obs[start] = 0.0
            elif name == "traj_xy_err":               # 真机无 odom → 填 0
                obs[start:start + size] = 0.0
            elif name == "traj_progress":
                p = self._frame / self._last_frame if self._last_frame > 0 else 0.0
                obs[start] = np.sin(np.pi * p)
                obs[start + 1] = np.cos(np.pi * p)
            else:                                     # pragma: no cover
                raise ValueError(f"unhandled observation term {name!r}")
        return self._obs

    # ------------------------------------------------------------------ step
    def step(
        self,
        frame: InferenceFrame,
        dt: float,
        *,
        advance: bool = True,
    ) -> PolicyOutput:
        if not advance:
            np.copyto(self._action_checkpoint, self._previous_action)
            frame_checkpoint = self._frame

        joints = self.bind_joints(frame)
        q_ref = self._q_ref[self.frame]
        self._build_obs(frame, joints, q_ref)

        outputs = self._backend.run(self._inputs)
        raw = np.asarray(outputs["actions"]).reshape(-1)
        if raw.shape != (self.joint_contract.action.dof_num,):
            raise ValueError(f"unexpected actions shape: {raw.shape}")

        a = np.clip(raw, -self._clip_rad / self._scale, self._clip_rad / self._scale)
        np.add(q_ref, self._scale * a, out=self._target)

        if advance:
            np.copyto(self._previous_action, raw)  # 截幅前 raw
            self._advance(dt)
        else:
            np.copyto(self._previous_action, self._action_checkpoint)
            self._frame = frame_checkpoint

        self.publish_output(
            self._target,
            self._parameters.kp * self.gain_scale,
            self._parameters.kd * self.gain_scale,
            completed=self.finished(),
        )
        return self.output

    def decode_into(self, outputs) -> None:
        return None

    def close(self) -> None:
        self._backend.close()


__all__ = ["CrawlOmniResidualPolicy", "DT", "MODES"]
