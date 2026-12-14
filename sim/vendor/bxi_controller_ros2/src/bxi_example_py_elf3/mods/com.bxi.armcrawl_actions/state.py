"""自训匍匐爬行三态：stand2prone / crawl / prone2stand。

- normal --(TR+x)--> stand2prone --(finished)--> crawl --(TR+x)--> prone2stand
  --(finished)--> normal。段间完成切换是代码驱动，不写 route。
- crawl 态：右摇杆 vel_des.x 控制 100 帧周期的推进节奏（不改 50Hz、不改帧步长）；
  LB/RB 边沿事件切换 straight/left/right 三份 ONNX，在周期边界生效。
- 安全：超时/非有限/关节偏离 → zero_torque(force=True)；btn_2 由 route 打断；
  IMU 失联由 daemon force 切 imu_protection。摔倒不 reset，冻结帧 + 下电。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from bxi_example_py_elf3.framework.mod_api import MotionReplayState, ResourceHandle

from .armcrawl_residual_policy import ArmcrawlResidualPolicy

if TYPE_CHECKING:
    from bxi_example_py_elf3.framework.mod_api import RobotControlContext

ZERO_TORQUE = "com.bxi.basic_actions/zero_torque"
NORMAL = "com.bxi.basic_actions/normal"

_TRIGGER = {
    "stand2prone": "armcrawl_stand2prone_finished",
    "prone2stand": "armcrawl_prone2stand_finished",
}
_NEXT = {
    "stand2prone": "com.bxi.armcrawl_actions/armcrawl_crawl",
    "prone2stand": NORMAL,
}

# ---------------------------------------------------------------------------
# 可调参数（mod.yaml 顶层白名单不允许自定义字段，因此放这里）
# ---------------------------------------------------------------------------
V_DEAD = 0.05       # 右摇杆死区：|v| <= 死区 → 停帧保持姿态
N_MIN = 1           # 满杆：每 20 ms 推进 1 帧
N_MAX = 20          # 刚过死区：每 20 个 tick 推进 1 帧
TURN_PRIORITY = "rb"  # LB/RB 同时按住时的优先级

_DRIFT_LIMIT = 0.5
_DRIFT_GRACE_S = 0.5


def stride_from_stick(v: float) -> int:
    """把 [-1,1] 的右摇杆值量化成「推进 1 帧需要几个 20ms tick」。"""
    v = abs(float(v))
    if v <= V_DEAD:
        return 0  # 0 = 停帧
    n = N_MAX + (N_MIN - N_MAX) * (v - V_DEAD) / (1.0 - V_DEAD)
    return int(np.clip(round(n), N_MIN, N_MAX))


class _ArmcrawlTransitionState(MotionReplayState[ArmcrawlResidualPolicy]):
    """stand2prone / prone2stand：一次性回放 + 看门狗 + 完成自动切换。"""

    _DRIFT_LIMIT = _DRIFT_LIMIT
    _DRIFT_GRACE_S = _DRIFT_GRACE_S

    def __init__(
        self, name: str, state_id: int,
        policy: ResourceHandle[ArmcrawlResidualPolicy],
        mode: str,
    ) -> None:
        super().__init__(
            name, state_id, policy,
            finish_state=_NEXT[mode],
            finish_trigger=_TRIGGER[mode],
            end_frame_trim=0,
        )
        self._mode = mode
        self._elapsed = 0.0

    def on_enter(self, ctx: "RobotControlContext") -> None:
        super().on_enter(ctx)
        self._elapsed = 0.0

    def on_update(self, ctx: "RobotControlContext", dt: float) -> None:
        self._elapsed += dt
        if (self._elapsed > self.policy.frames * 0.02 + 2.0
                and not self.policy.finished()):
            ctx.request_state(
                ZERO_TORQUE, trigger=f"armcrawl_{self._mode}_stuck", force=True
            )
            return
        target = self.policy.output.joints.position
        if not np.all(np.isfinite(target)):
            ctx.request_state(
                ZERO_TORQUE, trigger=f"armcrawl_{self._mode}_bad_output", force=True
            )
            return
        if self._elapsed > self._DRIFT_GRACE_S:
            q_meas = ctx.inference_frame.joints.position
            if float(np.max(np.abs(q_meas - target))) > self._DRIFT_LIMIT:
                ctx.request_state(
                    ZERO_TORQUE, trigger=f"armcrawl_{self._mode}_drift", force=True
                )
                return
        super().on_update(ctx, dt)


class ArmcrawlStand2ProneState(_ArmcrawlTransitionState):
    def __init__(self, name: str, state_id: int,
                 policy: ResourceHandle[ArmcrawlResidualPolicy]) -> None:
        super().__init__(name, state_id, policy, "stand2prone")


class ArmcrawlProne2StandState(_ArmcrawlTransitionState):
    def __init__(self, name: str, state_id: int,
                 policy: ResourceHandle[ArmcrawlResidualPolicy]) -> None:
        super().__init__(name, state_id, policy, "prone2stand")


class ArmcrawlCrawlState(MotionReplayState[ArmcrawlResidualPolicy]):
    """持续爬行态：节奏调速 + 转向模式切换。"""

    _DRIFT_LIMIT = _DRIFT_LIMIT
    _DRIFT_GRACE_S = _DRIFT_GRACE_S

    def __init__(
        self,
        name: str,
        state_id: int,
        handles: dict[str, ResourceHandle[ArmcrawlResidualPolicy]],
    ) -> None:
        super().__init__(
            name, state_id, handles["straight"],
            finish_state="com.bxi.armcrawl_actions/armcrawl_prone2stand",
            finish_trigger="armcrawl_crawl_exit",
        )
        # 三个 ONNX 都要在进态前 READY，切换时不能触发资源加载阻塞控制周期。
        self._required_resources = tuple(handles.values())
        self._handles = handles
        self._turn_mode = "straight"
        self._pending_turn = None
        self._lb = False
        self._rb = False
        self._tick = 0
        self._elapsed = 0.0

    # -------------------------------------------------------------- 转向边沿
    def _resolve_turn(self) -> str:
        if self._lb and self._rb:
            return "left" if TURN_PRIORITY == "lb" else "right"
        if self._lb:
            return "left"
        if self._rb:
            return "right"
        return "straight"

    def on_action(self, ctx: "RobotControlContext", action_name: str) -> bool:
        if action_name == "turn_left_on":
            self._lb = True
        elif action_name == "turn_left_off":
            self._lb = False
        elif action_name == "turn_right_on":
            self._rb = True
        elif action_name == "turn_right_off":
            self._rb = False
        else:
            return False
        self._pending_turn = self._resolve_turn()
        return True

    def on_enter(self, ctx: "RobotControlContext") -> None:
        super().on_enter(ctx)
        self._tick = 0
        self._elapsed = 0.0
        self._lb = False
        self._rb = False
        self._turn_mode = "straight"
        self._pending_turn = None
        self._policy_handle = self._handles["straight"]

    # -------------------------------------------------------------- 主循环
    def on_update(self, ctx: "RobotControlContext", dt: float) -> None:
        self._elapsed += dt
        target = self.policy.output.joints.position
        if not np.all(np.isfinite(target)):
            ctx.request_state(ZERO_TORQUE, trigger="armcrawl_crawl_bad_output", force=True)
            return
        if self._elapsed > self._DRIFT_GRACE_S:
            q_meas = ctx.inference_frame.joints.position
            if float(np.max(np.abs(q_meas - target))) > self._DRIFT_LIMIT:
                ctx.request_state(ZERO_TORQUE, trigger="armcrawl_crawl_drift", force=True)
                return

        raw_v = float(getattr(ctx, "current_raw_cmd_vel", [0.0, 0.0, 0.0])[0])
        n = stride_from_stick(raw_v)
        self._tick += 1
        advance = n == 0 or self._tick >= n
        if advance:
            self._tick = 0

        # 不调用 super().on_update()：turn 策略是 100 帧循环，末帧不自动切态。
        self._apply_frame(
            ctx, self.sample_running_frame(ctx, dt, advance=advance)
        )

        if advance and self.policy.finished():
            mode = self._pending_turn or self._turn_mode
            self._policy_handle = self._handles[mode]
            self._turn_mode = mode
            self._pending_turn = None
            self.policy.loop_reset()
            self._apply_frame(ctx, self.get_entry_frame(ctx))


__all__ = [
    "ArmcrawlStand2ProneState",
    "ArmcrawlCrawlState",
    "ArmcrawlProne2StandState",
    "stride_from_stick",
]
