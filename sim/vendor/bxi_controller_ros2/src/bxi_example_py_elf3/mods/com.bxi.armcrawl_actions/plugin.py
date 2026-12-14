"""com.bxi.armcrawl_actions —— 自训匍匐爬行 Mod 入口。

5 份 ONNX 各一个 Policy 资源，按需加载；state_factories 三个键必须与
mod.yaml 的 states 完全一致。每个 ONNX 与参考表都必须显式 context.asset()
登记，否则 setup.py 安装时不会带上资源。
"""
from __future__ import annotations

from bxi_example_py_elf3.framework.mod_api import (
    ModDefinition,
    ModLoadContext,
    ResourceKey,
    ResourceLoadContext,
)

from .armcrawl_residual_policy import ArmcrawlResidualPolicy
from .state import (
    ArmcrawlCrawlState,
    ArmcrawlProne2StandState,
    ArmcrawlStand2ProneState,
)

# 无绝对航向时把 heading_err 填 [0,1]：转向退化为开环 xy/腿跟踪。
USE_IMU_HEADING = True

_POLICIES = {
    "stand2prone": ResourceKey[ArmcrawlResidualPolicy](
        "com.bxi.armcrawl_actions/stand2prone_policy"
    ),
    "prone2stand": ResourceKey[ArmcrawlResidualPolicy](
        "com.bxi.armcrawl_actions/prone2stand_policy"
    ),
    "armcrawl_straight": ResourceKey[ArmcrawlResidualPolicy](
        "com.bxi.armcrawl_actions/turn_straight_policy"
    ),
    "armcrawl_left": ResourceKey[ArmcrawlResidualPolicy](
        "com.bxi.armcrawl_actions/turn_left_policy"
    ),
    "armcrawl_right": ResourceKey[ArmcrawlResidualPolicy](
        "com.bxi.armcrawl_actions/turn_right_policy"
    ),
}

_ONNX_FILES = {
    "stand2prone": "armcrawl_stand2prone.onnx",
    "prone2stand": "armcrawl_prone2stand.onnx",
    "armcrawl_straight": "armcrawl_turn_straight.onnx",
    "armcrawl_left": "armcrawl_turn_left.onnx",
    "armcrawl_right": "armcrawl_turn_right.onnx",
}


def _make_loader(mode: str):
    def _load(context: ResourceLoadContext) -> ArmcrawlResidualPolicy:
        return ArmcrawlResidualPolicy(
            str(context.asset(f"assets/{_ONNX_FILES[mode]}")),
            str(context.asset("assets/armcrawl_ref_v1.npz")),
            mode=mode,
            gain_scale=1.0,  # 真机首跑勿用 0.3：策略在训练增益下学
            use_imu_heading=USE_IMU_HEADING,
        )

    return _load


def create_mod(context: ModLoadContext) -> ModDefinition:
    for mode, key in _POLICIES.items():
        context.register_resource(key, _make_loader(mode), policy="on_demand")

    def _turn_handles():
        return {
            "straight": context.resource(_POLICIES["armcrawl_straight"]),
            "left": context.resource(_POLICIES["armcrawl_left"]),
            "right": context.resource(_POLICIES["armcrawl_right"]),
        }

    return ModDefinition(
        state_factories={
            "armcrawl_stand2prone": lambda state: ArmcrawlStand2ProneState(
                state.name, state.state_id,
                context.resource(_POLICIES["stand2prone"]),
            ),
            "armcrawl_crawl": lambda state: ArmcrawlCrawlState(
                state.name, state.state_id, _turn_handles(),
            ),
            "armcrawl_prone2stand": lambda state: ArmcrawlProne2StandState(
                state.name, state.state_id,
                context.resource(_POLICIES["prone2stand"]),
            ),
        }
    )
