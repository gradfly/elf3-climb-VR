"""屏蔽 mujoco-warp 求解器/线性搜索迭代上限的逐世界刷屏警告。

背景：mujoco-warp >= 3.12 把溢出告警改成按位掩码 `m.opt.warn_overflow`，
`ls_iterations` / `iterations` 到达上限时每个 world 每步都会打印两行，1024 env
的训练日志立刻被淹没。mjlab(main) 的 SimulationCfg 目前没有暴露这个字段，
所以在任务包导入时给 `SimulationCfg.apply_wp_opt()` 打一个小补丁：只在 warp
Option 建好后清掉 ITERATIONS / LS_ITERATIONS 两个"到上限"的位，真正的资源
溢出（NEFC / NJMAX_NNZ / BROADPHASE / NARROWPHASE / CCD 等）照常报警。

调试时想看原始警告：`ELF3_WARN_OVERFLOW=1 bash scripts/run_squat_train.sh ...`
想连真实资源溢出也一起静音：`ELF3_WARN_OVERFLOW=all ...`
"""
from __future__ import annotations

import os


def install() -> None:
    """幂等安装补丁；mjlab 版本不兼容时静默跳过，不影响训练。"""
    mode = os.environ.get("ELF3_WARN_OVERFLOW", "0").strip().lower()
    if mode == "1":
        return

    try:
        from mjlab.sim import SimulationCfg
    except Exception:  # noqa: BLE001 - 老版本 mjlab 布局不同，没必要为此崩训练
        return

    if getattr(SimulationCfg, "_elf3_warn_overflow_patched", False):
        return

    original = SimulationCfg.apply_wp_opt

    def patched_apply_wp_opt(self, wp_opt):
        original(self, wp_opt)
        if not hasattr(wp_opt, "warn_overflow"):
            return
        if mode == "all":
            wp_opt.warn_overflow = 0
            return

        mask = 0
        overflow_type = None
        try:
            from mujoco_warp import OverflowType as overflow_type  # type: ignore[no-redef]
        except Exception:  # noqa: BLE001
            try:
                from mujoco_warp._src.types import OverflowType as overflow_type  # type: ignore[no-redef]
            except Exception:  # noqa: BLE001
                pass
        if overflow_type is not None:
            for name in ("ITERATIONS", "LS_ITERATIONS"):
                bit = getattr(overflow_type, name, None)
                if bit is not None:
                    mask |= int(bit)
        if mask:
            # 新版本是 IntFlag 位掩码；只清迭代上限位，保留真实 buffer overflow 告警
            wp_opt.warn_overflow = int(wp_opt.warn_overflow) & ~mask

    SimulationCfg.apply_wp_opt = patched_apply_wp_opt
    SimulationCfg._elf3_warn_overflow_patched = True
    print(
        "[elf3] 已屏蔽 mujoco-warp 迭代上限刷屏（ITERATIONS/LS_ITERATIONS）；"
        "真实资源溢出仍报警。ELF3_WARN_OVERFLOW=1 可恢复。"
    )
