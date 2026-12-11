"""armcrawl 参考轨迹 + 残差跟踪环境（独立任务）。

任务 ID：
    Elf3-Armcrawl       训练
    Elf3-Armcrawl-Play  回放/评测

参考来自手工 IK 生成的 0.40 m/s 脚掌内侧支撑匍匐：
    python scripts/armcrawl_cycle.py
    python train/assets/build_armcrawl_ref.py
    -> train/assets/ref_tables/armcrawl_ref_v1.npz

结构沿用 crawl_omni_env_cfg（已修 4 个坐标 bug 的版本），但只有一个任务 key，
不需要三段状态机。趴姿终止沿用「偏离参考 z / xy」，不能用站姿的
base_too_low / bad_orientation。

⚠️ 观测与动作语义和 Squat / Crawl-Omni / Crab 都不同，checkpoint 不能互导。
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
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig

from . import armcrawl_mdp as A
from . import mdp_extra as X
from . import squat_mdp as S
from .env_cfg import crab_env_cfg
from .robot_cfg import ACTION_SCALE_MAP, JOINT_NAMES, REPO
from .squat_env_cfg import _flat_terrain
from .traj_action import TrajTrackActionCfg
from .traj_ref import load_traj

REF_TABLE = str(REPO / "train/assets/ref_tables/armcrawl_ref_v1.npz")
TASK_KEY = "armcrawl"
KEY_CRAWL = "armcrawl"
KEY_S2P = "stand2prone"
KEY_P2S = "prone2stand"
# 匍匐转向三任务（scripts/armcrawl_turn.py 生成的 turn_{mode}.npz）
KEY_TURN = ("armcrawl_straight", "armcrawl_left", "armcrawl_right")
ALL_KEYS = (KEY_CRAWL, KEY_S2P, KEY_P2S) + KEY_TURN
PUSH = os.environ.get("ELF3_ARMCRAWL_PUSH", "1") not in ("0", "false", "False")


def _build_observations(cfg, key: str = KEY_CRAWL) -> None:
    """actor 134 维；转向任务额外 +2 维 heading_err sincos = 136 维。"""
    a = cfg.observations["actor"].terms
    actor = {
        "base_lin_vel": ObservationTermCfg(
            func=a["base_lin_vel"].func, params=a["base_lin_vel"].params,
            noise=Unoise(n_min=-0.3, n_max=0.3)),
        "base_ang_vel": ObservationTermCfg(
            func=a["base_ang_vel"].func, params=a["base_ang_vel"].params,
            noise=Unoise(n_min=-0.2, n_max=0.2)),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel, params={"biased": True},
            noise=Unoise(n_min=-0.01, n_max=0.01)),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "traj_joint_err": ObservationTermCfg(
            func=S.traj_ref_err, noise=Unoise(n_min=-0.02, n_max=0.02)),
        "traj_height_err": ObservationTermCfg(
            func=S.traj_height_err, noise=Unoise(n_min=-0.005, n_max=0.005)),
        # 0.40 m/s 爬行必须知道「我相对参考位置偏了多少」，否则只会原地比划
        "traj_xy_err": ObservationTermCfg(
            func=A.base_xy_err, noise=Unoise(n_min=-0.01, n_max=0.01)),
        "traj_progress": ObservationTermCfg(func=S.traj_progress_sincos),
    }
    # 转向任务：+2 维「机体航向 vs 参考航向」的 sincos，让策略知道该往哪转。
    # 直行/过渡任务保持 134 维不变（部署侧 obs 拼装零改动）。
    if key in KEY_TURN:
        actor["heading_err"] = ObservationTermCfg(func=A.heading_err_sincos)
    cfg.observations["actor"].terms = actor

    critic = dict(actor)
    critic["joint_pos"] = ObservationTermCfg(func=mdp.joint_pos_rel)
    critic["traj_joint_err"] = ObservationTermCfg(func=S.traj_ref_err)
    critic["traj_height_err"] = ObservationTermCfg(func=S.traj_height_err)
    critic["traj_xy_err"] = ObservationTermCfg(func=A.base_xy_err)
    critic["ref_joint_pos"] = ObservationTermCfg(func=S.traj_ref_joint_pos)
    critic["traj_pitch_err"] = ObservationTermCfg(func=S.traj_pitch_err)
    cfg.observations["critic"].terms = critic


def _build_rewards(cfg, key: str = KEY_CRAWL) -> None:
    """三段差异化奖励（用户 2026-12-11「分别设计合适的训练策略」）。

    ⚠️ 三段都是**残差跟踪**（q_target = q_ref + clip(action)），观测 134 维、
    动作 29 维、图内已归一化；checkpoint 不能跨段混用。差异集中在：

    * **armcrawl（快速爬行）**：核心是「按参考节拍前进 0.40 m/s」，
      关节/腿/高度跟踪为主 + `xy_track`；臂 clip 0.45 允许大幅摆臂，
      z 失败容差 0.35、xy 冲过头 1.0m 终止。
    * **stand2prone（站立→俯卧）**：参考 x 恒 0、物理接触会把机体推 +0.5m，
      故**关 xy_track / xy_far**（惩罚位移=惩罚撑起身本身）；
      姿态跟踪为主，`up_track`/`height_track` 加宽 σ（下落过程姿态本就大幅变化），
      `action_rate_l2` 加大到 -0.04 让下落稳、不甩。
    * **prone2stand（匍匐→站立，SPEEDUP=2 提速版）**：起身最易失衡，
      z 跟踪 σ 收紧到 0.05（起身高度是关键），`up_track` 收紧 0.20；
      **非对称起身**（手交替后撤），故不启用 symmetry；
      `action_rate_l2=-0.05` 最大（防甩臂导致重心冲出四点支撑区），
      z 失败容差收紧到 0.25（及时终止摔姿、防学歪）。

    过渡两段均关 xy 跟踪；`armcrawl_probe` 只做日志、权重 1e-9 不学习。
    """
    r = cfg.rewards
    r.clear()
    if key == KEY_CRAWL or key in KEY_TURN:
        # 直行/左转/右转共用爬行奖励骨架；转向任务额外加 heading_track。
        is_turn = key in KEY_TURN
        r["traj_track"] = RewardTermCfg(func=S.traj_track, weight=1.5, params={"sigma": 0.35})
        r["leg_track"] = RewardTermCfg(func=S.traj_track, weight=2.0,
                                       params={"sigma": 0.30, "legs_only": True})
        r["height_track"] = RewardTermCfg(func=S.height_track, weight=1.5, params={"sigma": 0.06})
        r["up_track"] = RewardTermCfg(func=S.up_track, weight=1.5, params={"sigma": 0.25})
        # xy_track 跟随圆形弧参考（每个 env 已按自身出生点归零），转向照常开。
        r["xy_track"] = RewardTermCfg(func=A.xy_track, weight=1.0, params={"sigma": 0.12})
        if is_turn:
            # 核心新增：机体朝向必须跟参考弧线一致，否则只会平移打滑不转向。
            r["heading_track"] = RewardTermCfg(func=A.heading_track, weight=2.0,
                                               params={"sigma": 0.20})
        rate_penalty = -0.02
    elif key == KEY_S2P:
        r["traj_track"] = RewardTermCfg(func=S.traj_track, weight=2.0, params={"sigma": 0.40})
        r["leg_track"] = RewardTermCfg(func=S.traj_track, weight=1.0,
                                       params={"sigma": 0.35, "legs_only": True})
        r["height_track"] = RewardTermCfg(func=S.height_track, weight=2.0, params={"sigma": 0.09})
        r["up_track"] = RewardTermCfg(func=S.up_track, weight=2.0, params={"sigma": 0.32})
        rate_penalty = -0.04
    else:  # KEY_P2S
        r["traj_track"] = RewardTermCfg(func=S.traj_track, weight=2.0, params={"sigma": 0.35})
        r["leg_track"] = RewardTermCfg(func=S.traj_track, weight=1.5,
                                       params={"sigma": 0.30, "legs_only": True})
        r["height_track"] = RewardTermCfg(func=S.height_track, weight=2.5, params={"sigma": 0.05})
        r["up_track"] = RewardTermCfg(func=S.up_track, weight=2.0, params={"sigma": 0.20})
        # 2026-12-11 实测第一轮（400 iter 内 episode 卡在 ~21 帧、朝向误差 122°=
        # 策略把机体翻面）：-0.05 的动作变化率惩罚 + 0.25 的 z 容差让俯卧起步阶段
        # 稍一动就摔、摔了就被杀，学习信号只剩 0.4 s。放松到 -0.02 允许撑地发力。
        rate_penalty = -0.02
    r["joint_pos_limits"] = RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0)
    r["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=rate_penalty)
    # 起身段 alive 加倍：早期"多活一会儿"必须比"立刻摔死"更划算，否则策略学不到撑地。
    r["alive"] = RewardTermCfg(func=S.alive, weight=1.0 if key == KEY_P2S else 0.5)
    r["is_terminated"] = RewardTermCfg(func=X.is_terminated, weight=-100.0, params={})
    r["armcrawl_probe"] = RewardTermCfg(func=A.armcrawl_probe,
                                        weight=1e-9, params={})


def _build_terminations(cfg, key: str = KEY_CRAWL) -> None:
    t = cfg.terminations
    t.clear()
    t["time_out"] = TerminationTermCfg(func=mdp.time_out, time_out=True)
    t["traj_finished"] = TerminationTermCfg(func=S.traj_finished, time_out=True)
    # 2026-12-11 实测第一轮：p2s 用 0.25 时俯卧起步稍翻面就被杀（episode 卡 21 帧、
    # reward 400 iter 不涨），改为与其它段一致的 0.35，给撑地阶段留出学习窗口。
    # 摔倒/没站起来的惩罚改由 height_track(σ0.05,w2.5) 与 is_terminated 承担。
    z_tol = 0.35
    t["traj_z_far"] = TerminationTermCfg(func=A.traj_z_far,
                                          params={"max_err": z_tol})
    # 参考一周期 0.80 m，容差 1.0 m；完全不走原位比划不会被这条杀掉
    # （靠 xy_track 惩罚），但明显冲过头会终止。
    # 过渡段参考 x 固定，物理推挤造成的水平漂移不能当跑飞终止。
    if key == KEY_CRAWL or key in KEY_TURN:
        t["traj_xy_far"] = TerminationTermCfg(func=A.traj_xy_far,
                                               params={"max_dist": 1.0})


def _retune_events(cfg, play: bool) -> None:
    if "reset_base" in cfg.events:
        cfg.events["reset_base"].params["pose_range"] = {
            "x": (-0.01, 0.01), "y": (-0.01, 0.01),
            "z": (0.0, 0.002), "yaw": (-0.05, 0.05),
        }
    push = cfg.events.get("push_robot")
    if push is not None:
        push.interval_range_s = (2.0, 4.0)
        if isinstance(getattr(push, "params", None), dict):
            push.params["velocity_range"] = {
                "x": (-0.20, 0.20), "y": (-0.20, 0.20), "z": (-0.10, 0.10),
                "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1),
            }
    if play or not PUSH:
        cfg.events.pop("push_robot", None)


def _set_init_pose(cfg, key: str = KEY_CRAWL) -> None:
    """出生姿态 = 参考第 0 帧；xy 固定 0，z/q/**quat** 取参考。

    必先 deepcopy：robot_cfg.KEYFRAME 是模块级共享对象，多任务注册会互相覆盖。
    参考表 xy 是世界坐标（0 -> 0.8 m），相对化只在 armcrawl_mdp.base_xy_err 内做。

    ⚠️ **必须设 rot（基座四元数）**：2026-12-11 实测踩坑，漏设时
    `InitialStateCfg.rot` 保持默认单位四元数（站立朝向），prone2stand 出生就成了
    「俯卧关节 + 站立躯干朝向」的折叠态 —— reset 那一帧朝向误差就已经是 90°，
    0.2 s 内弹开翻面，前四轮训练全灭（episode 卡 21~24 帧、朝向误差 125°）。
    s2p 首帧本就是站立所以一直没暴露。
    """
    traj = load_traj(REF_TABLE, key)
    q0 = traj.q[0].cpu().numpy()
    z0 = float(traj.z[0].cpu())
    ent = cfg.scene.entities["robot"]
    ent.init_state = copy.deepcopy(ent.init_state)
    ent.init_state.pos = (0.0, 0.0, z0)
    ent.init_state.joint_pos = {n: float(v) for n, v in zip(JOINT_NAMES, q0)}
    rot_note = "默认朝向(参考表无 quat 键)"
    if traj.quat is not None:
        quat0 = [float(v) for v in traj.quat[0].cpu().numpy()]
        ent.init_state.rot = tuple(quat0)
        rot_note = "quat=" + ", ".join(f"{v:+.4f}" for v in quat0)
    print(f"[{key}] 出生 (x=0.000, y=0.000, z={z0:.3f}) m，{rot_note}，"
          f"参考 {traj.T} 帧 / {traj.duration:.2f} s")


def armcrawl_env_cfg(play: bool = False, key: str = KEY_CRAWL):
    if key not in ALL_KEYS:
        raise ValueError(f"未知参考键 {key}，只能是 {ALL_KEYS}")
    cfg = crab_env_cfg(play=play)

    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=_flat_terrain(),
        max_init_terrain_level=0,
    )
    cfg.scene.sensors = ()
    cfg.commands = {}

    # ⚠️ 碰撞体必须整份启用（2026-12-11 实测第二个根因）：
    # robot_cfg 的 FOOT_COLLISION 只匹配 `^[lr]_foot[1-7]_collision$`，而 CollisionCfg
    # 默认 disable_other_geoms=True —— 37 个碰撞 geom 里**手/肘/腕/膝/躯干/头的 23 个
    # contype/conaffinity 被清零**。站立/下蹲只靠脚所以没事，但俯卧撑起（p2s/s2p 末段/
    # 爬行）必须靠手和膝支撑，零残差诊断里机器人直接塌穿地面（z 0.30 → -0.038）。
    # 这里对 armcrawl 全部任务覆盖成「所有 *_collision geom 与地面碰撞、无自碰撞」，
    # 与足底原语义一致（contype=0/conaffinity=1/condim=3/priority=1/friction=0.6）。
    robot_ent = cfg.scene.entities["robot"]
    robot_ent.collisions = (
        CollisionCfg(
            geom_names_expr=(r".*_collision$",),
            contype=0,
            conaffinity=1,
            condim=3,
            priority=1,
            friction=(0.6,),
        ),
    )

    # 参考 + 残差 clip 按段差异化（用户 2026-12-11「分别设计训练策略」）：
    #   armcrawl   : 腿 0.40 / 腰 0.20 / 臂 0.45 —— 大幅摆臂摆腿提高爬行速度
    #   stand2prone: 腿 0.30 / 腰 0.15 / 臂 0.30 —— 受控下落，不需大残差
    #   prone2stand: 腿 0.40 / 腰 0.20 / 臂 0.40 —— 2026-12-11 第三轮：参考降回 1× 速
    #                (486 帧/9.72s) 后同步放大残差；原 0.30/0.15/0.25 在 2× 速参考下
    #                撑地力矩不够，策略只会把机体翻面（朝向误差稳定 125°）。
    clip = {
        KEY_CRAWL: (0.40, 0.20, 0.45),
        KEY_S2P: (0.30, 0.15, 0.30),
        KEY_P2S: (0.40, 0.20, 0.40),
        # 转向三任务是爬行的刚体旋转变体，关节角同直线 → 沿用爬行残差幅度。
        # 缺这三组会在 armcrawl_env_cfg(key="armcrawl_straight") 抛 KeyError 导致 turn 任务注册失败。
        **{k: (0.40, 0.20, 0.45) for k in KEY_TURN},
    }[key]
    cfg.actions["joint_pos"] = TrajTrackActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=ACTION_SCALE_MAP,
        offset=0.0,
        use_default_offset=False,
        clip=None,
        traj_path=REF_TABLE,
        traj_key=key,
        leg_clip_rad=clip[0],
        waist_clip_rad=clip[1],
        arm_clip_rad=clip[2],
    )

    _build_observations(cfg, key)
    _build_rewards(cfg, key)
    _build_terminations(cfg, key)
    _retune_events(cfg, play)
    _set_init_pose(cfg, key)

    cfg.curriculum = {}
    traj = load_traj(REF_TABLE, key)
    cfg.episode_length_s = float(traj.duration + 0.5)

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
        for k in ("traj_finished", "traj_z_far", "traj_xy_far"):
            cfg.terminations.pop(k, None)
        cfg.observations["actor"].enable_corruption = False
        print(f"[{key}][play] 已移除 traj_finished / traj_z_far / traj_xy_far 终止")
    return cfg


def armcrawl_task_meta(key: str = KEY_CRAWL) -> dict:
    traj = load_traj(REF_TABLE, key)
    if key in KEY_TURN:
        _turn_desc = {"armcrawl_straight": "直行", "armcrawl_left": "左转(R=2m,22.7°/周期)",
                      "armcrawl_right": "右转(R=2m,22.7°/周期)"}[key]
        desc = f"匍匐{_turn_desc}（heading 观测+奖励，obs 136维）"
    else:
        desc = ("脚掌内侧支撑大幅摆动爬行 0.40 m/s" if key == KEY_CRAWL
                else "站立→俯卧首帧过渡（prone2stand 逆运动，4.86s）"
                if key == KEY_S2P else
                "匍匐→站立两阶段过渡（2×提速，4.86s）")
    return dict(which=key, desc=desc,
                frames=traj.T, duration=traj.duration,
                z0=float(traj.z[0].cpu()), z_end=float(traj.z[-1].cpu()),
                meta=dict(traj.meta))
