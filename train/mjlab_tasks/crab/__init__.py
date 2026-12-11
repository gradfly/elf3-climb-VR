"""注册 elf3 螃蟹步爬楼梯任务。

放到 mjlab/tasks/crab/ 后，`mjlab.tasks.import_packages` 会自动导入本文件，
任务即出现在 `mjl list_envs` / `train` 的可选列表里。

任务 ID：
  - Elf3-Crab-Stairs           训练
  - Elf3-Crab-Stairs-Play      回放/评测
  - Elf3-Crab-Residual         残差（步态表 + 相位）
  - Elf3-Squat-Down / -Up      蹲下 / 起立（时间轴跟踪 + 残差）
  - Elf3-Squat-Hold            极限蹲保持（参考帧冻结，20 s 全程保持）
  - Elf3-Stand-Hold            站姿保持
  - Elf3-Crawl-Omni-{Stand2Crawl,Crawl,Crawl2Stand}
                               OmniRetarget 爬行三段（独立任务，参考表 crawl_omni_ref_v1.npz）
  - Elf3-Armcrawl / -Play      脚掌内侧支撑大幅爬行 0.40 m/s（参考表 armcrawl_ref_v1.npz）
"""
from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import crab_env_cfg
from .env_cfg_residual import crab_residual_env_cfg
from .rl_cfg import (
    elf3_armcrawl_ppo_runner_cfg,
    elf3_armcrawl_turn_ppo_runner_cfg,
    elf3_stand2prone_ppo_runner_cfg,
    elf3_prone2stand_ppo_runner_cfg,
    elf3_crab_ppo_runner_cfg,
    elf3_crawl_omni_ppo_runner_cfg,
    elf3_squat_ppo_runner_cfg,
)
from .squat_env_cfg import squat_env_cfg
from .warn_overflow import install as _install_warn_overflow

# mujoco-warp >= 3.12 的 solver/linesearch 迭代上限警告按 world 逐步打印，
# 1024 env 会把训练日志淹没；这里在 warp Option 建好后只屏蔽这两位。
_install_warn_overflow()

register_mjlab_task(
    task_id="Elf3-Crab-Stairs",
    env_cfg=crab_env_cfg(play=False),
    play_env_cfg=crab_env_cfg(play=True),
    rl_cfg=elf3_crab_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Elf3-Crab-Stairs-Play",
    env_cfg=crab_env_cfg(play=False),
    play_env_cfg=crab_env_cfg(play=True),
    rl_cfg=elf3_crab_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

# ---- 残差任务（按 docs/crab_rl_training.md 的思路）----
register_mjlab_task(
    task_id="Elf3-Crab-Residual",
    env_cfg=crab_residual_env_cfg(play=False),
    play_env_cfg=crab_residual_env_cfg(play=True),
    rl_cfg=elf3_crab_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Elf3-Crab-Residual-Play",
    env_cfg=crab_residual_env_cfg(play=False),
    play_env_cfg=crab_residual_env_cfg(play=True),
    rl_cfg=elf3_crab_ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

# ---- 蹲下 / 起立跟踪任务（参考轨迹 + 残差，见 squat_env_cfg.py）----
# 每个 which 只 build 一次 cfg，四个任务复用同一份对象；
# build 失败（例如参考表没进仓库）只跳过蹲起任务，不影响上面的爬楼任务。
try:
    for _which in ("down", "up"):
        _tag = _which.capitalize()
        _cfg_train = squat_env_cfg(which=_which, play=False)
        _cfg_play = squat_env_cfg(which=_which, play=True)
        _rl = elf3_squat_ppo_runner_cfg(_which)
        for _suffix in ("", "-Play"):
            register_mjlab_task(
                task_id=f"Elf3-Squat-{_tag}{_suffix}",
                env_cfg=_cfg_train,
                play_env_cfg=_cfg_play,
                rl_cfg=_rl,
                runner_cls=VelocityOnPolicyRunner,
            )
        print(f"[squat] 已注册 Elf3-Squat-{_tag} / Elf3-Squat-{_tag}-Play")
except Exception as _e:                                   # noqa: BLE001
    print(f"[squat][ERR] 蹲起任务注册失败，本次不注册 Elf3-Squat-*：{_e!r}")
    print("[squat][ERR] 最常见原因：train/assets/ref_tables/squat_ref_v1.npz 缺失，"
          "\n            补救：python train/assets/build_squat_ref.py")
    # 不抛：抛了会把上面的爬楼任务一起带崩，install_task.sh 的自检会明确指出来

# ---- 蹲姿 / 站姿「保持」独立任务（参考帧冻结，全程保持一个位形）----
# 与上面的蹲起任务共用同一张参考表，但回合里没有跟踪段 —— 单独训一个网络，
# 专门优化「长时间站住不动」。见 squat_hold_cfg.py。
try:
    from .squat_hold_cfg import squat_hold_env_cfg

    for _kind, _prefix in (("squat", "Squat-Hold"), ("stand", "Stand-Hold")):
        _hf_cfg = squat_hold_env_cfg(kind=_kind, play=False)
        _hf_play = squat_hold_env_cfg(kind=_kind, play=True)
        _hf_rl = elf3_squat_ppo_runner_cfg(f"hold_{_kind}")
        for _suffix in ("", "-Play"):
            register_mjlab_task(
                task_id=f"Elf3-{_prefix}{_suffix}",
                env_cfg=_hf_cfg,
                play_env_cfg=_hf_play,
                rl_cfg=_hf_rl,
                runner_cls=VelocityOnPolicyRunner,
            )
        print(f"[hold] 已注册 Elf3-{_prefix} / Elf3-{_prefix}-Play")
except Exception as _e:                                   # noqa: BLE001
    print(f"[hold][ERR] 保持任务注册失败，本次不注册 Elf3-*-Hold：{_e!r}")
    print("[hold][ERR] 同样依赖 train/assets/ref_tables/squat_ref_v1.npz")

# ---- OmniRetarget 爬行三段（独立任务，见 crawl_omni_env_cfg.py）----
# 参考表由 LAFAN1 crawl → OmniRetarget 重定向 → 烘焙得到：
#     python scripts/build_crawl_omni_parts.py
#     python train/assets/build_crawl_omni_ref.py
# 依赖缺失只跳过本组任务，不影响上面的爬楼 / 蹲起 / 保持任务。
try:
    from .crawl_omni_env_cfg import crawl_omni_env_cfg

    for _which, _tag in (
        ("stand2crawl", "Stand2Crawl"),
        ("crawl", "Crawl"),
        ("crawl2stand", "Crawl2Stand"),
    ):
        _co_cfg = crawl_omni_env_cfg(which=_which, play=False)
        _co_play = crawl_omni_env_cfg(which=_which, play=True)
        _co_rl = elf3_crawl_omni_ppo_runner_cfg(_which)
        for _suffix in ("", "-Play"):
            register_mjlab_task(
                task_id=f"Elf3-Crawl-Omni-{_tag}{_suffix}",
                env_cfg=_co_cfg,
                play_env_cfg=_co_play,
                rl_cfg=_co_rl,
                runner_cls=VelocityOnPolicyRunner,
            )
        print(f"[crawl-omni] 已注册 Elf3-Crawl-Omni-{_tag} / -Play")
except Exception as _e:                                   # noqa: BLE001
    print(f"[crawl-omni][ERR] 注册失败，本次不注册 Elf3-Crawl-Omni-*：{_e!r}")
    print("[crawl-omni][ERR] 最常见原因：train/assets/ref_tables/crawl_omni_ref_v1.npz 缺失，"
          "\n                   补救：先跑 OmniRetarget 得到 source npz，再 "
          "python scripts/build_crawl_omni_parts.py && "
          "python train/assets/build_crawl_omni_ref.py")

# ---- armcrawl（手工 IK 脚掌内侧支撑 + 大幅摆动，见 armcrawl_env_cfg.py）----
# 参考表由 scripts/armcrawl_cycle.py 生成 p2_cycle.npz 后烘焙：
#     python scripts/armcrawl_cycle.py
#     python train/assets/build_armcrawl_ref.py
# 缺表只跳过本组，不影响其它任务。
try:
    from .armcrawl_env_cfg import armcrawl_env_cfg

    _ac_cfg = armcrawl_env_cfg(play=False)
    _ac_play = armcrawl_env_cfg(play=True)
    _ac_rl = elf3_armcrawl_ppo_runner_cfg()
    for _suffix in ("", "-Play"):
        register_mjlab_task(
            task_id=f"Elf3-Armcrawl{_suffix}",
            env_cfg=_ac_cfg,
            play_env_cfg=_ac_play,
            rl_cfg=_ac_rl,
            runner_cls=VelocityOnPolicyRunner,
        )
    print("[armcrawl] 已注册 Elf3-Armcrawl / Elf3-Armcrawl-Play")
except Exception as _e:                                   # noqa: BLE001
    print(f"[armcrawl][ERR] 注册失败，本次不注册 Elf3-Armcrawl-*：{_e!r}")
    print("[armcrawl][ERR] 最常见原因：train/assets/ref_tables/armcrawl_ref_v1.npz 缺失，"
          "\n               补救：python scripts/armcrawl_cycle.py && "
          "python train/assets/build_armcrawl_ref.py")

# ---- 匍匐转向三任务（直行/左转/右转；heading 观测 + heading_track 奖励）----
# 参考由 scripts/armcrawl_turn.py 生成 turn_{mode}.npz 后烘焙进 armcrawl_ref_v1.npz：
#     python scripts/armcrawl_turn.py
#     python train/assets/build_armcrawl_ref.py
# 三者 obs 136 维（比直线多 2 维 heading_err sincos），checkpoint 互不通用。
try:
    for _mode, _tag in (("straight", "Straight"), ("left", "Left"), ("right", "Right")):
        _key = f"armcrawl_{_mode}"
        _tn_cfg = armcrawl_env_cfg(play=False, key=_key)
        _tn_play = armcrawl_env_cfg(play=True, key=_key)
        _tn_rl = elf3_armcrawl_turn_ppo_runner_cfg(_mode)
        for _suffix in ("", "-Play"):
            register_mjlab_task(
                task_id=f"Elf3-Armcrawl-{_tag}{_suffix}",
                env_cfg=_tn_cfg, play_env_cfg=_tn_play,
                rl_cfg=_tn_rl, runner_cls=VelocityOnPolicyRunner,
            )
        print(f"[armcrawl-turn] 已注册 Elf3-Armcrawl-{_tag} / -Play（{_key}）")
except Exception as _e:                                   # noqa: BLE001
    print(f"[armcrawl-turn][ERR] 注册失败，本次不注册 Elf3-Armcrawl-{{Straight,Left,Right}}：{_e!r}")
    print("[armcrawl-turn][ERR] 常见原因：参考表缺 armcrawl_{straight,left,right}/* 键组；"
          "\n                    重跑 python scripts/armcrawl_turn.py && "
          "python train/assets/build_armcrawl_ref.py")

# ---- stand2prone（站立→俯卧首帧过渡，与匍匐爬行严格区分）----
# 与主表共用 armcrawl_ref_v1.npz，但读 stand2prone/* 独立键组：
# 独立任务 ID / 独立实验名 / 出生姿态=站立 / 关掉 xy_track 与 traj_xy_far。
try:
    from .armcrawl_env_cfg import armcrawl_env_cfg as _s2p_cfg_fn
    from .rl_cfg import elf3_stand2prone_ppo_runner_cfg as _s2p_rl

    _s2p_cfg = _s2p_cfg_fn(play=False, key="stand2prone")
    _s2p_play = _s2p_cfg_fn(play=True, key="stand2prone")
    _s2p_rl = _s2p_rl()
    for _suffix in ("", "-Play"):
        register_mjlab_task(
            task_id=f"Elf3-Stand2Prone{_suffix}",
            env_cfg=_s2p_cfg,
            play_env_cfg=_s2p_play,
            rl_cfg=_s2p_rl,
            runner_cls=VelocityOnPolicyRunner,
        )
    print("[stand2prone] 已注册 Elf3-Stand2Prone / -Play（与 Elf3-Armcrawl 分开）")
except Exception as _e:                                   # noqa: BLE001
    print(f"[stand2prone][ERR] 注册失败，本次不注册 Elf3-Stand2Prone-*：{_e!r}")
    print("[stand2prone][ERR] 常见原因：参考表缺 stand2prone/* 键组；"
          "重跑 python train/assets/build_armcrawl_ref.py")

# ---- prone2stand（匍匐→预备→站立两阶段，独立任务）----
try:
    from .armcrawl_env_cfg import armcrawl_env_cfg as _p2s_cfg_fn
    from .rl_cfg import elf3_prone2stand_ppo_runner_cfg as _p2s_rl

    _p2s_cfg = _p2s_cfg_fn(play=False, key="prone2stand")
    _p2s_play = _p2s_cfg_fn(play=True, key="prone2stand")
    _p2s_rl = _p2s_rl()
    for _suffix in ("", "-Play"):
        register_mjlab_task(
            task_id=f"Elf3-Prone2Stand{_suffix}",
            env_cfg=_p2s_cfg, play_env_cfg=_p2s_play,
            rl_cfg=_p2s_rl, runner_cls=VelocityOnPolicyRunner,
        )
    print("[prone2stand] 已注册 Elf3-Prone2Stand / -Play（匍匐→预备→站立）")
except Exception as _e:                                   # noqa: BLE001
    print(f"[prone2stand][ERR] 注册失败：{_e!r}")
    print("[prone2stand][ERR] 常见原因：参考表缺 prone2stand/* 键组；"
          "重跑 python train/assets/build_armcrawl_ref.py")
