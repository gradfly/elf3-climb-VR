"""com.bxi.crawl_omni_actions —— OmniRetarget 爬行三段的 Mod 入口。

三段 ONNX 各一个 Policy 资源，按需加载；state_factories 三个键必须与
mod.yaml 的 states 完全一致。
"""

from __future__ import annotations

from bxi_example_py_elf3.framework.mod_api import (
    ModDefinition,
    ModLoadContext,
    ResourceKey,
    ResourceLoadContext,
)

from .crawl_omni_residual_policy import CrawlOmniResidualPolicy
from .state import (
    CrawlOmniCrawl2StandState,
    CrawlOmniCrawlState,
    CrawlOmniStand2CrawlState,
)

POLICY_S2C = ResourceKey[CrawlOmniResidualPolicy]("com.bxi.crawl_omni_actions/stand2crawl_policy")
POLICY_CRAWL = ResourceKey[CrawlOmniResidualPolicy]("com.bxi.crawl_omni_actions/crawl_policy")
POLICY_C2S = ResourceKey[CrawlOmniResidualPolicy]("com.bxi.crawl_omni_actions/crawl2stand_policy")


def _make_loader(mode: str):
    def _load(context: ResourceLoadContext) -> CrawlOmniResidualPolicy:
        return CrawlOmniResidualPolicy(
            str(context.asset(f"assets/crawl_omni_{mode}.onnx")),
            str(context.asset("assets/crawl_omni_ref_v1.npz")),
            mode=mode,
            # 真机首跑 gain_scale=1.0（勿 0.3：策略在训练增益下学，降增益=分布外+支撑更软）
        )

    return _load


def create_mod(context: ModLoadContext) -> ModDefinition:
    for mode, key in (
        ("stand2crawl", POLICY_S2C),
        ("crawl", POLICY_CRAWL),
        ("crawl2stand", POLICY_C2S),
    ):
        context.register_resource(key, _make_loader(mode), policy="on_demand")

    return ModDefinition(
        state_factories={
            "crawl_omni_stand2crawl": lambda state: CrawlOmniStand2CrawlState(
                state.name, state.state_id, context.resource(POLICY_S2C)
            ),
            "crawl_omni_crawl": lambda state: CrawlOmniCrawlState(
                state.name, state.state_id, context.resource(POLICY_CRAWL)
            ),
            "crawl_omni_crawl2stand": lambda state: CrawlOmniCrawl2StandState(
                state.name, state.state_id, context.resource(POLICY_C2S)
            ),
        }
    )
