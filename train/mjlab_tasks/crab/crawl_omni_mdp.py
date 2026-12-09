"""OmniRetarget 爬行（站姿⇄趴姿 + 爬行）专用的观测、奖励、终止项。

与 `squat_mdp.py` 的分工
------------------------
关节跟踪、高度跟踪、躯干朝向跟踪、存活这些函数与任务无关，直接复用
`squat_mdp`；这里只补**趴姿/爬行才有**的两件事：

* **水平位置跟踪**：爬行参考会沿世界系前进，`base_anchor`（钉在原点）
  等于惩罚正确行为，必须改成「和参考的 xy 比」；没有这一路，策略会
  「原地做爬行动作」而一步不走。
* **趴姿的失败判据**：蹲起用 `base_too_low`（z<0.28）和 `bad_orientation`
  （倾角>55°），但趴姿的 z 本来就低、躯干本来就躺平 —— 这两条会把正常
  回合每帧判死。改成「和参考的 z / xy 偏离过大」。

本文件是独立的 `Elf3-Crawl-Omni-*` 任务专用；`Elf3-Prone-*` / `Elf3-Squat-*`
继续用各自的 mdp，互不干扰。
"""
from __future__ import annotations

import torch

from .mdp_extra import _root_pos
from .squat_mdp import _term, _zeros, traj_pitch_err, traj_ref_err


# ---------------------------------------------------------------- 水平位置
def base_xy_err(env, action_name: str = "joint_pos") -> torch.Tensor:
    """基座水平位移 - 参考水平位移 [B,2]（米），两者都相对各自出生点。

    2026-12-10 实测坑（两处，缺一都会出生即被 traj_xy_far 全灭）：
      1) `_root_pos()` 是**世界坐标**，mjlab 的 `reset_root_state_uniform` 会
         把每个并行环境放到 `init_pos + env_origins[i]` 的网格上 → 先减
         env_origins，换成「离本环境出生点的位移」；
      2) 参考表 `<key>/xy` 是**整条轨迹的世界坐标**（烘焙脚本原样搬运），只有
         stand2crawl 起点恰好是 (0,0)；crawl 起点 (-0.085,-1.001)、crawl2stand
         起点 (0.594,-4.996)。必须再减参考自身首帧 xy[0]，换成「离参考起点
         的位移」。否则第 0 帧就得到 1 m / 5 m 固定偏差被判死。

    ref_base_xy / npz 里的 xy 仍是世界坐标（部署侧与 verify 脚本依赖它），
    「相对化」只发生在本函数内部，不影响导出契约与回放。
    """
    t = _term(env, action_name)
    xy = t.ref_base_xy
    if xy is None:
        return torch.zeros(env.num_envs, 2, device=env.device)
    xy0 = t.ref_base_xy0
    if xy0 is not None:
        xy = xy - xy0                      # 参考 xy 按自身首帧归零
    root_xy = _root_pos(env)[:, :2]
    origins = getattr(getattr(env, "scene", None), "env_origins", None)
    if origins is not None:
        root_xy = root_xy - origins[:, :2]
    return root_xy - xy


def xy_track(env, action_name: str = "joint_pos", sigma: float = 0.10) -> torch.Tensor:
    """水平位置跟踪 exp 核。σ=0.10 m：偏 10 cm 还有 0.61 的梯度。

    只靠关节跟踪时，策略可以「原地做爬行动作」—— 关节对得上但一步没走。
    这条是「真的走过去了」的唯一约束。
    """
    e = base_xy_err(env, action_name)
    mse = (e * e).mean(dim=-1)
    return torch.exp(-mse / (2.0 * sigma * sigma))


# ---------------------------------------------------------------- 终止
def traj_z_far(env, action_name: str = "joint_pos", max_err: float = 0.35) -> torch.Tensor:
    """基座高度偏离参考超过 max_err [B]。趴姿与站立的 z 差约 0.9 m。"""
    t = _term(env, action_name)
    e = _root_pos(env)[:, 2] - t.ref_base_z
    return e.abs() > float(max_err)


def traj_xy_far(env, action_name: str = "joint_pos", max_dist: float = 1.0) -> torch.Tensor:
    """水平位置偏离参考超过 max_dist [B]。"""
    e = base_xy_err(env, action_name)
    return (e * e).sum(dim=-1) > float(max_dist) ** 2


# ---------------------------------------------------------------- 探针
def crawl_omni_probe(env, action_name: str = "joint_pos") -> torch.Tensor:
    """把跟踪质量写进 Metrics/crawl_omni_*，不参与学习（权重 1e-9）。"""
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
        _put("Metrics/crawl_omni_progress", term.progress)
        _put("Metrics/crawl_omni_frames", term.frame_index.float())
        _put("Metrics/crawl_omni_z", _root_pos(env)[:, 2])
        _put("Metrics/crawl_omni_z_ref", term.ref_base_z)
        _put("Metrics/crawl_omni_xy_err", base_xy_err(env, action_name).norm(dim=-1))
        _put("Metrics/crawl_omni_err_rms_all", (err * err).mean(-1).sqrt())
        _put("Metrics/crawl_omni_err_rms_leg", (leg * leg).mean(-1).sqrt())
        _put("Metrics/crawl_omni_pitch_deg", torch.rad2deg(traj_pitch_err(env, action_name).squeeze(-1)))
    except Exception:
        pass
    return _zeros(env)
