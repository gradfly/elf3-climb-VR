"""OmniRetarget 爬行三态：stand2crawl / crawl / crawl2stand。

三态都是 MotionReplayState：policy.finished() 时自动 request_state 到下一态，
末态 crawl2stand 完成后切回 com.bxi.basic_actions/normal（走路，不是 normal_run）。
三段之间的切换是代码驱动（finish_state），不写进 mod.yaml 的 routes。

安全：
- 每段看门狗：超过 (帧数×0.02 + 2 s) 未完成、输出非有限、或进段 0.5 s 后
  实际关节偏离目标 >0.5 rad → zero_torque(force=True)；
- btn_2 零力矩可从任一态强制打断（mod.yaml routes）；
- IMU 失联由 daemon force=True 直接切，绕过 routes。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from bxi_example_py_elf3.framework.mod_api import (
    MotionReplayState,
    ResourceHandle,
)

from .crawl_omni_residual_policy import CrawlOmniResidualPolicy

if TYPE_CHECKING:
    from bxi_example_py_elf3.framework.mod_api import RobotControlContext

ZERO_TORQUE = "com.bxi.basic_actions/zero_torque"
NORMAL = "com.bxi.basic_actions/normal"

_TRIGGER = {
    "stand2crawl": "crawl_omni_stand2crawl_finished",
    "crawl": "crawl_omni_crawl_finished",
    "crawl2stand": "crawl_omni_crawl2stand_finished",
}
_NEXT = {
    "stand2crawl": "com.bxi.crawl_omni_actions/crawl_omni_crawl",
    "crawl": "com.bxi.crawl_omni_actions/crawl_omni_crawl2stand",
    "crawl2stand": NORMAL,
}


class _CrawlOmniState(MotionReplayState[CrawlOmniResidualPolicy]):
    """三段共用的基类：超时 / 输出非有限 / 关节偏离看门狗 + 自动流转。"""

    # 实际关节偏离下发目标超过此值（被推倒 / 打滑 / 执行器掉电）→ 零力矩。
    # 0.5 rad 与 squat hold 的 _DRIFT_LIMIT 同量级；爬行腿关节行程大，
    # 正常跟踪误差 <0.2 rad，0.5 只抓真正的失控。
    _DRIFT_LIMIT = 0.5
    # 进段头 0.5 s 不做偏离检查：soft_switch 从上一段末态/走路姿态过渡到
    # q_ref[0] 需要时间，首帧 q_meas 与新目标差可能 >0.5 rad（尤其站->趴）。
    _DRIFT_GRACE_S = 0.5

    def __init__(
        self, name: str, state_id: int,
        policy: ResourceHandle[CrawlOmniResidualPolicy],
        mode: str,
    ) -> None:
        super().__init__(
            name,
            state_id,
            policy,
            finish_state=_NEXT[mode],
            finish_trigger=_TRIGGER[mode],
            # 1 s 冻结尾已烘焙进参考表，不需要 end_frame_trim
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
            ctx.request_state(ZERO_TORQUE, trigger=f"crawl_omni_{self._mode}_stuck", force=True)
            return
        policy = self.policy
        target = policy.output.joints.position
        if not np.all(np.isfinite(target)):
            ctx.request_state(ZERO_TORQUE, trigger=f"crawl_omni_{self._mode}_bad_output",
                              force=True)
            return
        if self._elapsed > self._DRIFT_GRACE_S:
            q_meas = ctx.inference_frame.joints.position
            if float(np.max(np.abs(q_meas - target))) > self._DRIFT_LIMIT:
                ctx.request_state(ZERO_TORQUE, trigger=f"crawl_omni_{self._mode}_drift",
                                  force=True)
                return
        super().on_update(ctx, dt)


class CrawlOmniStand2CrawlState(_CrawlOmniState):
    """站立 -> 趴姿，完成后自动切 crawl。"""

    def __init__(self, name: str, state_id: int,
                 policy: ResourceHandle[CrawlOmniResidualPolicy]) -> None:
        super().__init__(name, state_id, policy, "stand2crawl")


class CrawlOmniCrawlState(_CrawlOmniState):
    """趴姿向前爬行，完成后自动切 crawl2stand。"""

    def __init__(self, name: str, state_id: int,
                 policy: ResourceHandle[CrawlOmniResidualPolicy]) -> None:
        super().__init__(name, state_id, policy, "crawl")


class CrawlOmniCrawl2StandState(_CrawlOmniState):
    """趴姿 -> 站立，完成后切回走路 normal。"""

    def __init__(self, name: str, state_id: int,
                 policy: ResourceHandle[CrawlOmniResidualPolicy]) -> None:
        super().__init__(name, state_id, policy, "crawl2stand")


__all__ = [
    "CrawlOmniStand2CrawlState",
    "CrawlOmniCrawlState",
    "CrawlOmniCrawl2StandState",
]
