"""PPO runner 配置（与 mjlab 自带 velocity 任务同构，改了个别超参）。"""
from __future__ import annotations

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def _logger_name(default: str = "wandb") -> str:
    """挑一个真能用的 logger。

    ⚠️ 2026-10-29 实跑报错：rsl_rl 的 `WandbLogWriter` 里写死了
    `wandb.Settings(start_method="thread")`，而服务器装的 wandb 已经把
    `start_method` 移除（Settings 变成 pydantic 模型、extra=forbid），于是
    `runner.learn()` 一进来就
        ValidationError: 1 validation error for Settings / start_method
        Extra inputs are not permitted
    修法不是改 rsl_rl（在 venv 里，改了会被覆盖），而是**当场探测**：
    wandb 能接受那次调用就继续用 wandb，否则退回 tensorboard。
    这样换机器/换版本都不会再卡同一个地方。
    """
    if default != "wandb":
        return default
    try:
        import wandb  # noqa: F401
        wandb.Settings(start_method="thread")   # 兼容性探针
        return "wandb"
    except Exception as e:
        print(f"[rl_cfg][warn] wandb 与本机 rsl_rl 不兼容（{type(e).__name__}: "
              f"{str(e).splitlines()[0][:80]}），logger 改用 tensorboard。"
              f" 想强制用 wandb：--agent.logger wandb")
        return "tensorboard"


def elf3_crab_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            # 0.005 -> 0.0015 -> **0.0002**（2026-10-31 第三次调）
            #
            # 前两次都是凭"std 涨得太快"的印象调的，这次算了一下量纲：
            # mjlab 的奖励是 **per-step × dt(0.02)**，所以每步任务奖励只有 ~0.03 量级
            # （实测 2000 轮末：Mean reward -3.37 / ep_len 88.69 = -0.038/步）。
            # 而熵奖励每步 = entropy_coef × H，29 维高斯 σ≈0.87 时 H≈37，
            # 0.0015 时就是 **0.056/步** —— 比任务奖励还大。
            #
            # 后果实测：2000 轮里 action std 0.86 -> 0.90、熵 36.16 -> 37.14 单调上升，
            # ep_len 7.4 s -> 4.4 s -> 1.77 s 单调下降，ref_tracking 0.98 -> 0.09。
            # 优化器在最大化随机性，不是在学走路。
            #
            # 0.0002 时熵项 ≈ 0.0074/步，约为任务奖励的 20%，只做防早熟，不主导。
            # 判据：续训 300 轮内 action std 应从 0.86 **降下来**（< 0.75）。
            #      若仍在涨，说明 0.87 这个初始 std 本身就是问题（init_std=1.0），
            #      下一步把 init_std 降到 0.6 重新开始，而不是继续压 coef。
            entropy_coef=0.0002,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="elf3_crab",
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=30_000,
    )
    # 用 setattr 而不是构造参数：服务器这份 mjlab 可能比 main 旧，
    # 万一没有 `logger` 字段也不会 TypeError。
    try:
        cfg.logger = _logger_name(default=getattr(cfg, "logger", "wandb"))
    except Exception:
        pass
    return cfg

def elf3_squat_ppo_runner_cfg(which: str = "squat") -> RslRlOnPolicyRunnerCfg:
    """蹲下/起立跟踪 + 蹲姿保持用的 PPO 配置。

    与爬楼版（elf3_crab_ppo_runner_cfg）的差别及理由：

    * `num_steps_per_env` 24 -> **32**：回合只有 2.5 s（125 步），
      24 步一个 iteration 只覆盖 19% 的回合，优势估计的方差偏大；
    * `init_std` 1.0 -> **0.8**：动作是「±0.35 rad 的残差」，输出尺度本来就小，
      σ=1 时约 9% 的维度一出生就顶死在限幅上；
    * `entropy_coef` 仍是 0.0002：本任务每步任务奖励约 0.10（比爬楼高 2.5 倍），
      熵项 0.0074/步 ≈ 7%，只做防早熟；
    * `max_iterations` 4000：单回合短、状态空间也只是「一条时间轴」，
      不需要爬楼那种上万轮。

    保持任务（`which` 以 `hold` 开头）另作两处调整：
    * `num_steps_per_env` 32 -> **64**：回合 20 s = 1000 步，32 步只覆盖 3%，
      而保持任务的优势几乎全部来自「被推之后的那几秒」，rollout 太短采不到完整恢复；
    * `max_iterations` 4000 -> **3000**：状态空间比跟踪更小（一个静态位形 + 扰动），
      但要覆盖的扰动分布更宽。
    """
    cfg = elf3_crab_ppo_runner_cfg()
    cfg.actor.distribution_cfg["init_std"] = 0.8
    cfg.save_interval = 100
    if which.startswith("hold"):
        cfg.num_steps_per_env = 64
        cfg.max_iterations = 3000
    else:
        cfg.num_steps_per_env = 32
        cfg.max_iterations = 4000
    # 每个实验分目录：logs/rsl_rl/elf3_squat_{down,up,hold_squat,hold_stand}/<时间戳>/
    # 共用一个 experiment_name 的话，找 checkpoint 和看曲线都分不开。
    cfg.experiment_name = f"elf3_squat_{which}"
    return cfg


def elf3_crawl_omni_ppo_runner_cfg(which: str = "crawl") -> RslRlOnPolicyRunnerCfg:
    """OmniRetarget 爬行三段跟踪任务（独立）用的 PPO 配置。

    与蹲起版的差别：
    * 三段各 5~6 s（约 250~300 步），rollout 32 -> **48** 步：
      覆盖约 1/6 回合，能采到接触切换（撑地/抬手）带来的奖励差；
    * `max_iterations` 4000 -> **6000**：多段 + 水平位置跟踪，收敛慢一些；
    * 其余（init_std 0.8、entropy 0.0002、lr 自适应）沿用蹲起版。

    `which` 只用于实验分目录名（stand2crawl / crawl / crawl2stand）。
    """
    cfg = elf3_crab_ppo_runner_cfg()
    cfg.actor.distribution_cfg["init_std"] = 0.8
    cfg.save_interval = 100
    cfg.num_steps_per_env = 48
    cfg.max_iterations = 6000
    cfg.experiment_name = f"elf3_crawl_omni_{which}"
    return cfg


def elf3_armcrawl_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """armcrawl（脚掌内侧支撑 + 0.40 m/s 大幅摆动）PPO 配置。

    单任务、单周期约 2 s（100 帧 @50 Hz，回合 2.5 s），结构最接近
    crawl-omni：48 步一个 iteration 覆盖约 1/5 回合，能采到接触切换；
    init_std=0.8 / entropy=0.0002 / lr 自适应沿用蹲起版。
    该任务明显比 Omni 爬行难（推进速度 2.5 倍），max_iterations 给 8000。
    """
    cfg = elf3_crab_ppo_runner_cfg()
    cfg.actor.distribution_cfg["init_std"] = 0.8
    cfg.save_interval = 100
    cfg.num_steps_per_env = 48
    cfg.max_iterations = 8000
    cfg.experiment_name = "elf3_armcrawl"
    return cfg


def elf3_armcrawl_turn_ppo_runner_cfg(mode: str = "straight") -> RslRlOnPolicyRunnerCfg:
    """匍匐转向（直行/左转/右转）PPO 配置。

    与直线 armcrawl 同结构，但多一路 heading_track 奖励与 +2 维 heading 观测；
    转向要学左右不对称的残差协调，采样难度更高 → iter 8000→10000、
    init_std 0.8→0.75（防开局乱甩破坏支撑）。三段可独立起实验目录。
    """
    cfg = elf3_armcrawl_ppo_runner_cfg()
    cfg.actor.distribution_cfg["init_std"] = 0.75
    cfg.max_iterations = 10000
    cfg.experiment_name = f"elf3_armcrawl_{mode}"
    return cfg


def elf3_stand2prone_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """站立→俯卧过渡 PPO（参考 stand2prone/*，174 帧/3.46s）。

    与爬行版（48 步 / 8000 iter）差别：
    * num_steps_per_env 48→**32**：回合 3.46s≈173 步，32 步覆盖 ~19%，
      足够采到「下落 → 手撑地」的接触切换；
    * max_iterations 4000：姿态跟踪状态空间小，无需爬行那么多轮；
    * init_std 0.8 / entropy 0.0002 沿用（避免开局大幅乱动破坏站立）。
    """
    cfg = elf3_armcrawl_ppo_runner_cfg()
    cfg.experiment_name = "elf3_stand2prone"
    cfg.num_steps_per_env = 32
    cfg.max_iterations = 4000
    cfg.save_interval = 100
    return cfg


def elf3_prone2stand_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """匍匐→站立 PPO（参考 prone2stand/*，2026-12-11 第三轮起为 1x 速 486 帧/9.72s）。

    与 stand2prone 的差别：
    * num_steps_per_env 32→**40**：回合 4.86s≈243 步，40 步覆盖 ~16%，
      起身全程是「手交替后撤 → 重心过脚 → 站起」的连续失衡/再平衡，
      rollout 太短采不到完整的手→脚支撑切换；
    * init_std 0.8→**0.25**（2026-12-11 第四轮实测调小）：前三轮 0.7 时
      **开局 0.5 s 内必翻面**（朝向误差稳定 124~126°、episode 卡 24 帧、
      traj_z_far 每轮杀），根因是出生姿态本身就是最不稳定的俯卧手撑姿，
      初始动作噪声 × 残差 clip(±0.4 rad) 直接把它推翻，策略连「保持俯卧」
      都学不到就死掉。s2p 从站立起步所以 0.8 无妨，p2s 必须小噪声起步。
    * max_iterations 4000→**6000**（命令行可覆盖）：非对称起身采样难度更高。
    """
    cfg = elf3_stand2prone_ppo_runner_cfg()
    cfg.actor.distribution_cfg["init_std"] = 0.25
    cfg.num_steps_per_env = 40
    cfg.max_iterations = 6000
    cfg.experiment_name = "elf3_prone2stand"
    return cfg
