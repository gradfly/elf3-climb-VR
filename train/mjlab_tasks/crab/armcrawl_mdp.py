"""armcrawl（脚掌内侧支撑 + 大幅摆臂爬行）专用观测/奖励/终止项。

关节跟踪、高度跟踪、躯干朝向、存活等函数复用 `squat_mdp`；
水平位移/趴姿失败判据复用 `crawl_omni_mdp` —— 那一版已经修掉 4 个坐标 bug
（env_origins、参考 xy 首帧归零、KEYFRAME 深拷贝、合成段 y 固定），
不要再回到 codex 分支 prone_mdp.py 的旧写法。

本文件只新增 `armcrawl_probe`，把指标写到 Metrics/armcrawl_*，
方便训练日志里单独 grep，不与 Omni 爬行混淆。
"""
from __future__ import annotations

import torch

from .crawl_omni_mdp import (  # noqa: F401  供 env_cfg 直接引用
    base_xy_err, traj_xy_far, traj_z_far, xy_track,
)
from .mdp_extra import _root_pos
from .squat_mdp import _term, _zeros, traj_pitch_err, traj_ref_err


def armcrawl_probe(env, action_name: str = "joint_pos") -> torch.Tensor:
    """写 Metrics/armcrawl_*，权重 1e-9 不参与学习。"""
    dev = _root_pos(env).device
    log = getattr(env, "extras", None)
    log = log.get("log") if isinstance(log, dict) else None
    try:
        term = _term(env, action_name)
    except Exception:
        return _zeros(env)

    def _put(key, t):
        if log is not None:
            log[key] = torch.as_tensor(t, device=dev).float().mean()

    try:
        err = traj_ref_err(env, action_name)
        leg = err[:, term.leg_pos]
        _put("Metrics/armcrawl_progress", term.progress)
        _put("Metrics/armcrawl_frames", term.frame_index.float())
        _put("Metrics/armcrawl_z", _root_pos(env)[:, 2])
        _put("Metrics/armcrawl_z_ref", term.ref_base_z)
        _put("Metrics/armcrawl_xy_err", base_xy_err(env, action_name).norm(dim=-1))
        _put("Metrics/armcrawl_err_rms_all", (err * err).mean(-1).sqrt())
        _put("Metrics/armcrawl_err_rms_leg", (leg * leg).mean(-1).sqrt())
        _put("Metrics/armcrawl_pitch_deg",
             torch.rad2deg(traj_pitch_err(env, action_name).squeeze(-1)))
    except Exception:
        pass
    return _zeros(env)
