"""自训匍匐爬行 5 份 ONNX 的适配层（134/136 维 obs + 残差后处理 + 参考帧计数）。

- stand2prone / prone2stand：obs[1,134] → actions[1,29]，243 / 486 帧。
- armcrawl_straight / left / right：obs[1,136] → actions[1,29]，100 帧循环；
  末 2 维 heading_err 由 IMU 航向与参考表 heading 算得。
- 动作是**残差**：q_target = q_ref[frame] + scale * clip(a, ±clip_rad/scale)；
  图内已烘焙归一化，部署侧不能再归一化。
- 真机缺口 base_lin_vel / traj_height_err / traj_xy_err 一律填 0；
  traj_height_err 绝不能填 -z_ref（训练噪声 ±0.005，会落进终止区）。
- actions 观测块回填**截幅前 raw**。

clip_rad 权威来源是仓库 `scripts/verify_armcrawl_onnx.py` 的 CLIP 字典，
本文件 _CLIP 逐项对应，自检脚本会对拍。
"""
from __future__ import annotations

from typing import Literal

import numpy as np

from bxi_example_py_elf3.framework.inference.api import InferenceFrame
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

# (腿, 腰, 臂) —— 与 scripts/verify_armcrawl_onnx.py:CLIP 一致
_CLIP = {
    "armcrawl": (0.40, 0.20, 0.45),
    "stand2prone": (0.30, 0.15, 0.30),
    "prone2stand": (0.40, 0.20, 0.40),
    "armcrawl_straight": (0.40, 0.20, 0.45),
    "armcrawl_left": (0.40, 0.20, 0.45),
    "armcrawl_right": (0.40, 0.20, 0.45),
}
MODES = tuple(_CLIP)
TURN_MODES = ("armcrawl_straight", "armcrawl_left", "armcrawl_right")

_TERM_SIZES = {
    "base_lin_vel": 3, "base_ang_vel": 3, "projected_gravity": 3,
    "joint_pos": 31, "joint_vel": 31, "actions": 29,
    "traj_joint_err": 29, "traj_height_err": 1, "traj_xy_err": 2,
    "traj_progress": 2, "heading_err": 2,
}
_OBS_TERMS_134 = (
    "base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
    "actions", "traj_joint_err", "traj_height_err", "traj_xy_err", "traj_progress",
)
_OBS_TERMS_136 = _OBS_TERMS_134 + ("heading_err",)


def _csv_floats(value: str) -> np.ndarray:
    return np.fromstring(value, sep=",", dtype=np.float32)


def body_yaw(quat: np.ndarray) -> float:
    """俯卧机体 +Z 轴的水平投影航向 [rad]。

    与 train/mjlab_tasks/crab/armcrawl_mdp.py 及 verify_armcrawl_onnx.py 一致。
    禁止用直立姿态的 yaw 公式（俯卧四元数下恒给 180°）。
    """
    w, x, y, z = quat
    return float(np.arctan2(2.0 * (y * z - w * x), 2.0 * (x * z + w * y)))


def _wrap_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _make_clip_rad(mode: str, dof: int) -> np.ndarray:
    leg, waist, arm = _CLIP[mode]
    clip = np.full(dof, arm, dtype=np.float32)
    clip[0:3] = waist
    clip[3:15] = leg
    clip[15:dof] = arm
    return clip


class ArmcrawlResidualPolicy(JointPolicy):
    """一份匍匐 ONNX + 一条参考时间轴 = 一个可回放的残差策略。"""

    joint_contract = PolicyJointContract(
        observation=ELF3_POLICY_JOINTS,
        action=ELF3_POLICY_JOINTS,
    )

    def __init__(
        self,
        onnx_path: str,
        ref_table_path: str,
        *,
        mode: Literal[
            "stand2prone", "prone2stand", "armcrawl_straight",
            "armcrawl_left", "armcrawl_right",
        ],
        gain_scale: float = 1.0,
        use_imu_heading: bool = True,
        runtime: InferenceRuntime | None = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.is_turn = mode in TURN_MODES
        self.gain_scale = float(gain_scale)
        self.use_imu_heading = bool(use_imu_heading)
        self._heading_degraded_logged = False

        spec = ModelSpec.portable_onnx(
            onnx_path, input_names=("obs",), output_names=("actions",)
        )
        self._runtime = runtime or default_runtime()
        self._backend = self._runtime.open_backend(spec, backend=backend)
        metadata = dict(self._backend.metadata)
        self._validate_metadata(metadata)
        self._run_path = metadata.get("run_path", "")

        # 默认姿态取参考表首帧：export_onnx.py 已把 metadata default_joint_pos[:29]
        # 改成 q_ref[0]（差 <5e-4），以参考表为准最稳。
        ref = np.load(ref_table_path, allow_pickle=False)
        q_key = f"{mode}/q"
        if q_key not in ref:
            raise ValueError(f"armcrawl reference table has no key {q_key}")
        self._q_ref = np.asarray(ref[q_key], dtype=np.float32)
        self._z_ref = np.asarray(ref[f"{mode}/z"], dtype=np.float32)
        self._xy_ref = np.asarray(ref[f"{mode}/xy"], dtype=np.float32)
        if self.is_turn:
            if f"{mode}/heading" not in ref:
                raise ValueError(f"turn reference table has no key {mode}/heading")
            self._heading_ref = np.asarray(ref[f"{mode}/heading"], dtype=np.float32)
        else:
            self._heading_ref = None
        self._frames = int(self._q_ref.shape[0])
        if (self._frames < 2 or self._z_ref.shape[0] != self._frames
                or self._xy_ref.shape[0] != self._frames
                or (self._heading_ref is not None
                    and self._heading_ref.shape[0] != self._frames)):
            raise ValueError("bad armcrawl reference table shape")
        self._last_frame = self._frames - 1

        meta_default = _csv_floats(metadata["default_joint_pos"])
        if meta_default.shape[0] < 29:
            raise ValueError("default_joint_pos metadata must carry >=29 values")
        if float(np.max(np.abs(meta_default[:29] - self._q_ref[0]))) > 5e-3:
            raise ValueError(
                "metadata default_joint_pos[:29] differs from reference q_ref[0] "
                "by >5e-3 — wrong ONNX/reference pairing"
            )
        self._parameters = JointParameterSet.from_arrays(
            self.joint_contract.action,
            default_position=self._q_ref[0],
            kp=_csv_floats(metadata["joint_stiffness"]),
            kd=_csv_floats(metadata["joint_damping"]),
            action_scale=_csv_floats(metadata["action_scale"]),
        )
        self._scale = self._parameters.action_scale
        self._clip_rad = _make_clip_rad(mode, self.joint_contract.action.dof_num)

        self._obs = np.zeros((1, self._obs_dim), dtype=np.float32)
        self._inputs = {"obs": self._obs}
        self._previous_action = np.zeros(
            self.joint_contract.action.dof_num, dtype=np.float32
        )
        self._action_checkpoint = np.empty_like(self._previous_action)
        self._frame = 0.0
        self._target = self._target_buffer.position
        # 100 帧循环的 q_ref[0] 与 q_ref[-1] 差约 0.108 rad；换周期/换策略时
        # 用 10 帧线性混合消除单帧跳变（首帧保留 10/11 旧目标）。
        self._blend_from = np.zeros(self.joint_contract.action.dof_num, dtype=np.float32)
        self._blend_left = 0
        self._blend_total = 10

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
            raise ValueError(f"armcrawl ONNX metadata missing keys: {missing}")

        names = tuple(n.strip() for n in metadata["joint_names"].split(","))
        if len(names) != 31 or names[:29] != self.joint_contract.observation.names:
            raise ValueError("armcrawl ONNX joint_names must be 31 (29 policy + 2 head)")

        terms = tuple(t.strip() for t in metadata["observation_names"].split(","))
        expected = _OBS_TERMS_136 if self.is_turn else _OBS_TERMS_134
        if terms != expected:
            raise ValueError(
                f"observation_names mismatch for {self.mode}: {terms} "
                f"(expected {expected})"
            )
        self._terms = terms
        offsets: dict[str, tuple[int, int]] = {}
        off = 0
        for t in terms:
            size = _TERM_SIZES.get(t)
            if size is None:
                raise ValueError(f"unknown observation term {t!r}")
            offsets[t] = (off, size)
            off += size
        self._obs_offsets = offsets
        self._obs_dim = off

        hist = _csv_floats(metadata["observation_terms_history_length"])
        if np.any(hist != 0.0):
            raise ValueError("armcrawl ONNX unexpectedly uses observation history")
        scale = _csv_floats(metadata["observation_terms_scale"])
        if scale.shape != (len(terms),) or np.any(scale != 1.0):
            raise ValueError("unexpected observation_terms_scale")
        shape = self._backend.input_shape("obs")
        if len(shape) != 2 or shape[1] != self._obs_dim:
            raise ValueError(
                f"obs shape {shape} != metadata-derived dim {self._obs_dim}"
            )

    # ------------------------------------------------------------------ 时间轴
    @property
    def frame(self) -> int:
        return int(round(self._frame))

    @property
    def frames(self) -> int:
        return self._frames

    @property
    def run_path(self) -> str:
        return self._run_path

    def q_ref(self, idx: int | None = None) -> np.ndarray:
        i = self.frame if idx is None else idx
        return self._q_ref[min(int(i), self._last_frame)]

    def z_ref(self, idx: int | None = None) -> float:
        i = self.frame if idx is None else idx
        return float(self._z_ref[min(int(i), self._last_frame)])

    def xy_ref(self, idx: int | None = None) -> np.ndarray:
        i = self.frame if idx is None else idx
        return self._xy_ref[min(int(i), self._last_frame)]

    def heading_ref(self, idx: int | None = None) -> float:
        if self._heading_ref is None:
            return 0.0
        i = self.frame if idx is None else idx
        return float(self._heading_ref[min(int(i), self._last_frame)])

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

    def loop_reset(self) -> None:
        """100 帧循环/换策略时回到首帧（10 帧混合），调用方需在帧边界调用。"""
        np.copyto(self._blend_from, self._target)
        self._blend_left = self._blend_total
        self._frame = 0.0
        self._previous_action.fill(0.0)
        self.publish_output(
            self._target,
            self._parameters.kp * self.gain_scale,
            self._parameters.kd * self.gain_scale,
            completed=False,
        )

    def _advance(self, dt: float) -> None:
        self._frame = min(self._frame + dt / DT, self._last_frame)

    def finished(self, trim: int = 0) -> bool:
        return self._frame >= (self._last_frame - trim)

    # ------------------------------------------------------------------ obs
    def _heading_error(self, frame: InferenceFrame) -> float:
        if not self.use_imu_heading:
            return 0.0
        quat = np.asarray(frame.quat_wxyz, dtype=np.float64)
        if quat.shape != (4,) or not np.all(np.isfinite(quat)):
            if not self._heading_degraded_logged:
                self._heading_degraded_logged = True
            return 0.0
        if float(np.dot(quat, quat)) < 1e-6:
            return 0.0
        return _wrap_pi(body_yaw(quat) - self.heading_ref())

    def _build_obs(self, frame: InferenceFrame, joints, q_ref) -> np.ndarray:
        obs = self._obs[0]
        for name in self._terms:
            start, size = self._obs_offsets[name]
            if name == "base_lin_vel":
                obs[start:start + size] = 0.0            # 真机无 odom
            elif name == "base_ang_vel":
                obs[start:start + size] = frame.angular_velocity
            elif name == "projected_gravity":
                obs[start:start + size] = get_gravity_orientation(frame.quat_wxyz)
            elif name == "joint_pos":
                obs[start:start + 29] = joints.position - self._parameters.default_position
                obs[start + 29:start + size] = 0.0        # 2 个被动头关节
            elif name == "joint_vel":
                obs[start:start + 29] = joints.velocity
                obs[start + 29:start + size] = 0.0
            elif name == "actions":
                obs[start:start + size] = self._previous_action  # 截幅前 raw
            elif name == "traj_joint_err":
                obs[start:start + size] = joints.position - q_ref
            elif name == "traj_height_err":
                obs[start] = 0.0                          # 勿填 -z_ref
            elif name == "traj_xy_err":
                obs[start:start + size] = 0.0            # 真机无 odom
            elif name == "traj_progress":
                p = self._frame / self._last_frame if self._last_frame > 0 else 0.0
                obs[start] = np.sin(np.pi * p)
                obs[start + 1] = np.cos(np.pi * p)
            elif name == "heading_err":
                err = self._heading_error(frame)
                obs[start] = np.sin(err)
                obs[start + 1] = np.cos(err)
            else:                                         # pragma: no cover
                raise ValueError(f"unhandled observation term {name!r}")
        return self._obs

    # ------------------------------------------------------------------ step
    def step(
        self,
        frame: InferenceFrame,
        dt: float,
        *,
        advance: bool = True,
    ):
        if not advance:
            np.copyto(self._action_checkpoint, self._previous_action)
            frame_checkpoint = self._frame
        q_ref = self.q_ref()
        self._build_obs(frame, self.bind_joints(frame), q_ref)

        outputs = self._backend.run(self._inputs)
        raw = np.asarray(outputs["actions"]).reshape(-1)
        if raw.shape != (self.joint_contract.action.dof_num,):
            raise ValueError(f"unexpected action shape {raw.shape}")

        a = np.clip(raw, -self._clip_rad / self._scale, self._clip_rad / self._scale)
        np.add(q_ref, self._scale * a, out=self._target)
        if self._blend_left > 0:
            w = self._blend_left / (self._blend_total + 1)
            self._target *= (1.0 - w)
            self._target += w * self._blend_from
            self._blend_left -= 1

        if advance:
            np.copyto(self._previous_action, raw)         # 截幅前 raw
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


__all__ = [
    "ArmcrawlResidualPolicy", "DT", "MODES", "TURN_MODES",
    "_CLIP", "body_yaw",
]
