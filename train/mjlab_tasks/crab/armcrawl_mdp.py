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
from .mdp_extra import _root_pos, _root_quat
from .squat_mdp import _term, _zeros, traj_pitch_err, traj_ref_err


def body_yaw(env) -> torch.Tensor:
    """机体在匍匐姿态下的航向角 [B]（弧度）= 机体 +Z 轴（头顶/前进方向）在水平面的投影方向。

    ⚠️ 不能用 mdp_extra.yaw_drift 的 `atan2(2(wz+xy), 1-2(y²+z²))`：那是**直立**
    姿态绕世界 Z 的 yaw，俯卧四元数 [.707,0,.707,0] 时它恒给 180°（实测），
    会让 heading_track 全程拿错符号。
    正确公式：旋转矩阵 R(world<-body) 的第三列（机体 +Z 轴）= (2(xz+wy),
    2(yz-wx), 1-2(x²+y²))；其水平投影 atan2(R[1,2], R[0,2]) 即航向。
    俯卧直行时 +Z 轴指向世界 +X → yaw=0；绕世界 Z 转 θ 后 yaw=θ（已用 turn_*.npz
    验证，与 heading 字段误差 0.0000°）。
    """
    q = _root_quat(env)                      # (w,x,y,z)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (y * z - w * x), 2.0 * (x * z + w * y))


def heading_err(env, action_name: str = "joint_pos") -> torch.Tensor:
    """机体航向 - 参考航向 [B]（弧度，wrap 到 [-π,π]）。直行表无 heading → 0。"""
    t = _term(env, action_name)
    ref = getattr(t, "ref_heading", None)
    if ref is None:
        return torch.zeros(env.num_envs, device=env.device)
    diff = body_yaw(env) - ref
    return torch.atan2(torch.sin(diff), torch.cos(diff))


def heading_track(env, action_name: str = "joint_pos", sigma: float = 0.20) -> torch.Tensor:
    """航向跟踪 exp 核：exp(-err²/2σ²)。σ=0.20rad≈11°，差 11° 还有 0.61 梯度。"""
    e = heading_err(env, action_name)
    return torch.exp(-(e * e) / (2.0 * sigma * sigma))


def heading_err_sincos(env, action_name: str = "joint_pos") -> torch.Tensor:
    """观测项：航向误差的 [sin,cos] [B,2]，连续无 ±π 跳变。"""
    e = heading_err(env, action_name)
    return torch.stack((torch.sin(e), torch.cos(e)), dim=-1)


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
