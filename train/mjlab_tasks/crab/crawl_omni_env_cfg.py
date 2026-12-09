"""OmniRetarget 爬行三个动作的「参考轨迹 + 残差」跟踪环境（独立任务）。

    Elf3-Crawl-Omni-Stand2Crawl   站立 -> 趴姿（含 1 s 冻结尾）
    Elf3-Crawl-Omni-Crawl         趴姿向前爬行（含 1 s 冻结尾）
    Elf3-Crawl-Omni-Crawl2Stand   趴姿 -> 站立（含 1 s 冻结尾）

沿用 squat 那套：基线用 crab_env_cfg，覆盖地形/观测/动作/奖励/终止。
与 squat 的关键差异见 crawl_omni_mdp 的模块注释——趴姿不能沿用
「base_too_low / bad_orientation / base_anchor」这组原地站立的判据。

本任务是**完全独立**的一套：不改 Elf3-Prone-* / Elf3-Squat-* 的任何资产。

⚠️ 观测与动作语义和 Elf3-Squat-*、Elf3-Crab-*、Elf3-Prone-* 都不同，checkpoint 不能互相加载。
"""
from __future__ import annotations

import copy
import os

from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import mdp_extra as X
from . import crawl_omni_mdp as C
from . import squat_mdp as S
from .env_cfg import crab_env_cfg
from .robot_cfg import ACTION_SCALE_MAP, JOINT_NAMES, REPO
from .squat_env_cfg import _flat_terrain
from .traj_action import TrajTrackActionCfg
from .traj_ref import load_traj

# 参考表由 OmniRetarget 的 LAFAN1 crawl 重定向烘焙而来（三段）。
PRESET = "omniretarget"
REF_TABLE = str(REPO / "train/assets/ref_tables/crawl_omni_ref_v1.npz")

# 训练时是否在回合中推机器人（模拟踢/滑）
PUSH = os.environ.get("ELF3_CRAWL_OMNI_PUSH", "1") not in ("0", "false", "False")

# 任务名 -> (参考表 key, 中文说明)
TASKS = {
    "stand2crawl": ("stand2crawl", "站立 -> 趴姿（OmniRetarget）"),
    "crawl": ("crawl", "趴姿向前爬行"),
    "crawl2stand": ("crawl2stand", "趴姿 -> 站立（OmniRetarget）"),
}


def _build_observations(cfg, which: str) -> None:
    a = cfg.observations["actor"].terms
    actor = {
        "base_lin_vel": ObservationTermCfg(
            func=a["base_lin_vel"].func, params=a["base_lin_vel"].params,
            noise=Unoise(n_min=-0.3, n_max=0.3),
        ),
        "base_ang_vel": ObservationTermCfg(
            func=a["base_ang_vel"].func, params=a["base_ang_vel"].params,
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel, params={"biased": True},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
        # 参考轨迹四路信息：29 关节误差 / 高度误差 / 水平误差 / 进度
        "traj_joint_err": ObservationTermCfg(
            func=S.traj_ref_err, noise=Unoise(n_min=-0.02, n_max=0.02),
        ),
        "traj_height_err": ObservationTermCfg(
            func=S.traj_height_err, noise=Unoise(n_min=-0.005, n_max=0.005),
        ),
        # 爬行时「我相对该在的位置偏了多少」——没有这一路，策略只能靠积分
        # 速度盲推，长回合必然累积漂移。
        "traj_xy_err": ObservationTermCfg(
            func=C.base_xy_err, noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "traj_progress": ObservationTermCfg(func=S.traj_progress_sincos),
    }
    cfg.observations["actor"].terms = actor

    critic = dict(actor)
    critic["joint_pos"] = ObservationTermCfg(func=mdp.joint_pos_rel)   # 无偏版本
    critic["traj_joint_err"] = ObservationTermCfg(func=S.traj_ref_err)
    critic["traj_height_err"] = ObservationTermCfg(func=S.traj_height_err)
    critic["traj_xy_err"] = ObservationTermCfg(func=C.base_xy_err)
    critic["ref_joint_pos"] = ObservationTermCfg(func=S.traj_ref_joint_pos)
    critic["traj_pitch_err"] = ObservationTermCfg(func=S.traj_pitch_err)
    cfg.observations["critic"].terms = critic


def _build_rewards(cfg) -> None:
    r = cfg.rewards
    r.clear()

    # 主干：29 关节跟踪（σ 0.35 rad ≈ 20°，早期也有梯度）
    r["traj_track"] = RewardTermCfg(func=S.traj_track, weight=1.5,
                                    params={"sigma": 0.35})
    # 腿再给一份更紧的（σ 0.30）：撑地和爬行都由腿决定
    r["leg_track"] = RewardTermCfg(func=S.traj_track, weight=2.0,
                                   params={"sigma": 0.30, "legs_only": True})
    # 高度：趴下要真的趴下去，站起来要真的站直（σ 0.06 m）
    r["height_track"] = RewardTermCfg(func=S.height_track, weight=1.5,
                                      params={"sigma": 0.06})
    # 躯干朝向：趴/站切换的核心信号，σ 0.25 对应中等角度容差
    r["up_track"] = RewardTermCfg(func=S.up_track, weight=1.5,
                                  params={"sigma": 0.25})
    # 水平位置：爬行段参考前进 0.48 m，不罚「原地比划」
    r["xy_track"] = RewardTermCfg(func=C.xy_track, weight=1.0,
                                  params={"sigma": 0.10})

    r["joint_pos_limits"] = RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0)
    r["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.02)
    # 活着给分，抵消「早点结束少挨罚」的退化解
    r["alive"] = RewardTermCfg(func=S.alive, weight=0.5)
    # 终止一次性重罚
    r["is_terminated"] = RewardTermCfg(func=X.is_terminated, weight=-100.0, params={})
    # 探针：把跟踪质量写进 Metrics/*，权重接近 0
    r["crawl_omni_probe"] = RewardTermCfg(func=C.crawl_omni_probe, weight=1e-9, params={})


def _build_terminations(cfg) -> None:
    t = cfg.terminations
    t.clear()
    t["time_out"] = TerminationTermCfg(func=mdp.time_out, time_out=True)
    # 参考播完（末尾 1 s 冻结帧也在参考里，所以等于「动作做完再站住 1 s」）
    t["traj_finished"] = TerminationTermCfg(func=S.traj_finished, time_out=True)
    # 趴姿不能沿用 base_too_low(0.28 m)：正常趴姿只有 0.10 m，会每帧误杀。
    # 改成「高度偏离参考」和「水平偏离参考」。
    t["traj_z_far"] = TerminationTermCfg(
        func=C.traj_z_far, params={"max_err": 0.35},
    )
    t["traj_xy_far"] = TerminationTermCfg(
        func=C.traj_xy_far, params={"max_dist": 1.0},
    )


def _retune_events(cfg, which: str, play: bool) -> None:
    if "reset_base" in cfg.events:
        cfg.events["reset_base"].params["pose_range"] = {
            "x": (-0.01, 0.01),
            "y": (-0.01, 0.01),
            "z": (0.0, 0.002),
            "yaw": (-0.05, 0.05),
        }
    push = cfg.events.get("push_robot")
    if push is not None:
        # 回合 2.5~5.5 s，2~4 s 一次保证每回合至少挨一次
        push.interval_range_s = (2.0, 4.0)
        if isinstance(getattr(push, "params", None), dict):
            push.params["velocity_range"] = {
                "x": (-0.20, 0.20), "y": (-0.20, 0.20), "z": (-0.10, 0.10),
                "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1),
            }
    if play or not PUSH:
        cfg.events.pop("push_robot", None)


def _set_init_pose(cfg, which: str) -> None:
    """出生姿态 = 参考第 0 帧（站立段从站姿起，爬行段从趴姿起）。

    2026-12-09/10 实测坑：init_state.pos 的 xy 不能设成参考表的世界坐标——
    mjlab 的 reset_root_state_uniform 会在此基础上再叠 env_origins[i]（并行
    环境网格原点）。所以这里 xy 固定给 (0,0)，只保留 z0；与 squat 一致。
    参考表 xy 仍是世界坐标（烘焙脚本原样搬运，段间连续），由 base_xy_err
    按参考首帧归零后再与「root_xy - env_origins」比较；不要以为参考 xy
    已经平移到 (0,0)——只有 stand2crawl 段恰好是。
    """
    traj = load_traj(REF_TABLE, TASKS[which][0])
    q0 = traj.q[0].cpu().numpy()
    z0 = float(traj.z[0].cpu())
    ent = cfg.scene.entities["robot"]
    # ⚠️ 关键：robot_cfg.KEYFRAME 是模块级共享对象，get_elf3_robot_cfg() 直接
    # 引用它。三段任务注册时会依次调用本函数，若原地改 ent.init_state，
    # 后注册的 crawl2stand(z=0.221) 会覆盖 stand2crawl(z=1.034) 的出生高度，
    # 导致训练时 stand2crawl 实际从 0.221 出生、z_ref 却是 1.034 → 每帧
    # traj_z_far 全灭、训练学不到东西（2026-12-09 实测踩坑）。
    # 必须先深拷贝成每个任务自己的对象再改。
    ent.init_state = copy.deepcopy(ent.init_state)
    ent.init_state.pos = (0.0, 0.0, z0)
    ent.init_state.joint_pos = {n: float(v) for n, v in zip(JOINT_NAMES, q0)}
    print(f"[crawl-omni] {which}: 出生 (x=0.000, y=0.000, z={z0:.3f}) m "
          f"(xy 相对出生点，env_origins 承接网格布局)")


def crawl_omni_env_cfg(which: str = "crawl", play: bool = False):
    if which not in TASKS:
        raise ValueError(f"which 只能是 {sorted(TASKS)}，收到 {which!r}")

    cfg = crab_env_cfg(play=play)

    # ---- 地形：平地，初始等级 0 ----
    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=_flat_terrain(),
        max_init_terrain_level=0,
    )
    # 本任务不用地形射线/足底/躯干接触，全部去掉（省每帧射线开销）
    cfg.scene.sensors = ()

    # ---- 无速度指令 ----
    cfg.commands = {}

    # ---- 动作：参考轨迹 + 残差 ----
    # 手臂要负责把身体撑起来、撑住（趴<->站的核心），所以明显放宽；
    # 爬行时腿的修正量也大（膝盖贴地拖），腿给 0.40。
    cfg.actions["joint_pos"] = TrajTrackActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=ACTION_SCALE_MAP,
        offset=0.0,
        use_default_offset=False,
        clip=None,
        traj_path=REF_TABLE,
        traj_key=TASKS[which][0],
        leg_clip_rad=0.40,
        waist_clip_rad=0.20,
        arm_clip_rad=0.45,
    )

    _build_observations(cfg, which)
    _build_rewards(cfg)
    _build_terminations(cfg)
    _retune_events(cfg, which, play)
    _set_init_pose(cfg, which)

    # ---- 课程：无 ----
    cfg.curriculum = {}

    # ---- 回合长度：参考时长（已含 1 s 冻结尾）+ 0.5 s 余量 ----
    traj = load_traj(REF_TABLE, TASKS[which][0])
    cfg.episode_length_s = float(traj.duration + 0.5)
    print(f"[crawl-omni] {which}: 参考 {traj.duration:.2f} s（含冻结尾）"
          f" -> 回合 {cfg.episode_length_s:.2f} s")

    cfg.viewer = ViewerConfig(
        origin_type=ViewerConfig.OriginType.ASSET_BODY,
        entity_name="robot",
        body_name="torso_link",
        distance=2.4,
        elevation=-8.0,
        azimuth=190.0,
    )

    if play:
        cfg.episode_length_s = int(1e6)
        cfg.terminations.pop("traj_finished", None)
        cfg.terminations.pop("traj_z_far", None)
        cfg.terminations.pop("traj_xy_far", None)
        cfg.observations["actor"].enable_corruption = False
        print("[crawl-omni][play] 已移除 traj_finished / traj_z_far / traj_xy_far 终止")
    return cfg


def crawl_omni_task_meta(which: str) -> dict:
    traj = load_traj(REF_TABLE, TASKS[which][0])
    return dict(
        which=which,
        desc=TASKS[which][1],
        frames=traj.T,
        duration=traj.duration,
        z0=float(traj.z[0].cpu()),
        z_end=float(traj.z[-1].cpu()),
        preset=PRESET,
        meta=dict(traj.meta),
    )
