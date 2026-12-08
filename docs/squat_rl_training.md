# 蹲下 / 起立 · 跟踪运动策略训练（mjlab）

给 `squat_extreme_down_traj.npz`（站 → 极限蹲，2.46 s）和
`squat_extreme_up_traj.npz`（极限蹲 → 站，2.02 s）各训一个跟踪策略。
两个任务共用一套代码，只差参考轨迹。

```
Elf3-Squat-Down        训练任务（下蹲）
Elf3-Squat-Down-Play   回放/评测
Elf3-Squat-Up          训练任务（起立）
Elf3-Squat-Up-Play     回放/评测
```

---

## 1. 思路：时间轴 + 残差，不是行为克隆

参考轨迹是开环 IK 解出来的，物理上并不完全可行（PD 跟踪误差、足底接触抖动都在
里面）。所以动作不是 `q_target = q_ref`，而是

```
q_target(t) = q_ref(t) + scale · clip(Δq, ±0.35 rad 腿 / ±0.15 腰 / ±0.25 臂)
```

策略只学「怎么在跟着参考动的同时别摔」。这也正是脚本版蹲姿能站住的前提：
极限蹲的静态裕度是 9.65 cm，但开环 PD 追下来躯干会掉 1.2 cm、保持段还有 1 mm 抖动，
残差就是吃掉这些差额的。

| | 值 | 说明 |
|---|---|---|
| 控制频率 | 50 Hz | `timestep 0.002 × decimation 10`，与轨迹 `dt=0.02` 一致 |
| 参考推进 | 1 帧 / env step | `TrajTrackActionCfg.advance`，所以不会「演快/演慢」 |
| 观测（actor） | 128 维 | 见下表 |
| 动作 | 29 维残差 | 与 crab 任务同一套 `ACTION_SCALE_MAP` |
| 回合长度 | 参考时长 + **保持 5 s** + 0.5 s | 参考播完后帧号 clamp 在末帧，必须原地站住 5 s；由 `time_out` 结束 |

actor 观测：`base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3) +
joint_pos(29) + joint_vel(29) + actions(29) + traj_joint_err(29) +
traj_height_err(1) + traj_progress_sincos(2)`。

奖励（每步 × dt = 0.02）：

| 项 | 权重 | 作用 |
|---|---|---|
| `traj_track` | +1.5 | 29 关节 exp 核，σ 0.35 rad |
| `leg_track` | +2.0 | 只算 12 腿，σ 0.30 rad（站不站得住由腿决定） |
| `height_track` | +2.0 | 基座高度 vs 参考，σ 5 cm（**蹲多深 = 任务目标本身**） |
| `up_track` | +1.0 | 躯干朝向 vs 参考，σ 0.25（极限蹲是 18.5° 前倾，**不能用 upright**） |
| `symmetry` | +1.0 | **左右镜像差额** exp 核，σ 0.08 rad；参考严格对称，这条杀掉不对称解 |
| `alive` | +0.5 | 抵消「早摔早结束少挨罚」 |
| `base_anchor` | −40 | 基座水平位移平方（参考全程 x=y=0）；偏 5 cm ≈ −0.1/步 |
| `yaw_anchor` | −5 | 基座偏航角平方；偏 10° ≈ −0.15/步 |
| `arm_leg_contact` | −0.6 | 手臂-腿接触（传感器 `arm_leg_contact`）；`ARM_GUARD=0` 可关 |
| `joint_pos_limits` | −1.0 | 关节限位 |
| `action_rate_l2` | −0.02 | 抖动 |
| `is_terminated` | −100 | 摔一次约 −2 分（单回合满分约 60） |
| `squat_probe` | 1e-9 | 只写 `Metrics/*`，不参与学习 |

终止：`time_out` / `fell_over`(55°) / `base_too_low`（down 0.28 m、up 0.30 m）/
`drifted`(水平 1.2 m) / `torso_contact`(20 N)，以及 `traj_finished`——**只在
`HOLD=0` 时保留**；有保持段时它必须去掉，否则回合在参考播完就结束，保持段白加。

> ⚠️ 观测与动作语义都和 `Elf3-Crab-*` 不同，**不能加载爬楼的 checkpoint**。

### 1.1 v2：不对称 / 手臂压腿 / 站久了会倒——三个病灶与对策

第一版 `Elf3-Squat-Down` 训 4000 轮（1.31 亿步）后回放看到的三个问题，根因不是一个：

| 现象 | 根因 | 对策 |
|---|---|---|
| 蹲下后身体不对称（骨盆扭转、单臂外撇） | 跟踪奖励按 29 维**平均**，左右互换的等价解拿一样的分；不对称还能借力 | 新增 `symmetry`（左右镜像差额 exp 核，σ 0.08 rad） |
| 手臂压在大腿上 | 接触在奖励里是**免费**的（除了躯干触地没有任何接触惩罚），策略就把手臂搁腿上省力 | 新增手臂-腿接触传感器 + `arm_leg_contact` 惩罚；臂残差限幅 0.25 → **0.12 rad** |
| 保持久了慢慢歪、最后倒 | **回合只有 2.46 s**，参考播完就结束；策略从没学过长时间站住，慢漂在奖励里还是中性的 | 回合加 **5 s 保持段**（参考 clamp 在末帧）；新增 `base_anchor` / `yaw_anchor` 压漂移 |

三条改动互相独立，缺一条都会复发：只加保持段 → 策略用不对称姿势硬撑；只加对称 →
没有长时间保持的经验，照样会漂。所以这一版要**从头训**（别 resume 旧的
`model_4000.pt`，它已经收敛到不对称解上了）。

新指标（都在 `Metrics/*`）：

| 指标 | 期望 | 含义 |
|---|---|---|
| `sym_err_rad` | < 0.05 | 左右关节差额 RMS；> 0.1 就是还在不对称 |
| `base_xy` | < 0.03 m | 基座水平漂移；涨到 0.1 以上说明在慢慢挪 |
| `base_yaw_deg` | < 3° | 身体扭转 |
| `arm_leg_touch` | ≈ 0 | 手臂-腿接触比例；恒为 0 且画面还压腿 → 传感器没生效（见下） |

`arm_leg_touch` 恒为 0 有两种可能：真的没碰，或者**传感器读不到**。后者会在启动时
打印 `[squat][warn] 读不到接触传感器 ...`；如果连环境都建不起来（本版 mjlab 不支持
自碰撞接触检测），用 `ARM_GUARD=0 bash scripts/run_squat_train.sh down` 关掉这一项再训，
其余改动照旧生效。

---

## 2. 服务器上执行（VNC 里逐条跑）

以下假设仓库在 `~/elf3`、venv 在 `~/elf3/.venv`（与 `train/README.md` 一致）。

**懒人版**（一条命令走完：自检注册 → zero 冒烟 → 5 轮小规模 → 正式训练）：

```bash
cd ~/elf3 && git pull
bash scripts/run_squat_train.sh smoke     # 先冒烟，别急着开 1024
bash scripts/run_squat_train.sh all       # 冒烟通过后顺序训 down、up
# 可调：NUM_ENVS=768 ITERS=8000 HOLD=8 bash scripts/run_squat_train.sh all
#   HOLD   = 参考播完后还要站住几秒（默认 5，0 = 回到「播完即结束」的旧行为）
#   ARM_GUARD = 0 关掉手臂-腿接触检测（本版 mjlab 不支持自碰撞传感器时用）
```

v2 的改动（保持段 / 对称 / 接触）与上一版**不兼容**，是**从头训**，不要 resume
旧的 `model_4000.pt`：它已经收敛到不对称解上，续训只会接着走。

下面是把脚本拆开的手工版，出问题时逐条排查用。

### 2.1 拉代码 + 装任务

```bash
cd ~/elf3
git pull
source .venv/bin/activate

# 参考表（仓库里已有 train/assets/ref_tables/squat_ref_v1.npz，可跳过；
# 想从脚本轨迹重新烘焙就跑这一条，需要 data/mujoco_simulation 下的两份 down/up npz）
python train/assets/build_squat_ref.py

# 装任务（软链接，pull 完自动生效；这里重跑是为了自检）
bash train/install_task.sh
```

期望结尾：

```
已注册: [... 'Elf3-Squat-Down', 'Elf3-Squat-Down-Play', 'Elf3-Squat-Up', 'Elf3-Squat-Up-Play']
8 个任务齐全 ✔
geom group 分布 {...}，group 0 为空 ✔
```

### 2.2 冒烟（先别开 1024）

```bash
cd ~/elf3
# ① 零动作：参考轨迹单独能不能撑住（残差=0，纯开环）
MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/play Elf3-Squat-Down-Play --agent zero

# ② 小规模训练 5 轮：验奖励/终止/维度
MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/train Elf3-Squat-Down \
  --env.scene.num-envs 256 --agent.max-iterations 5
```

`play --agent zero` 是**关键一步**：它把残差乘 0，只让 PD 追参考轨迹。
如果连它都在 1 s 内塌掉，说明是参考 / 初始姿态 / 增益的问题，不是策略的问题。

### 2.3 正式训练

两卡/单卡都先看一眼显存：

```bash
nvidia-smi
```

单卡顺序跑（推荐，便于对比日志）：

```bash
cd ~/elf3
MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/train Elf3-Squat-Down \
  --env.scene.num-envs 1024 --agent.max-iterations 4000 \
  2>&1 | tee ~/train_squat_down.log

MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/train Elf3-Squat-Up \
  --env.scene.num-envs 1024 --agent.max-iterations 4000 \
  2>&1 | tee ~/train_squat_up.log
```

显存够（≥ 2×8 GB 余量）就两个终端并行，各降到 768 env：

```bash
MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/train Elf3-Squat-Up \
  --env.scene.num-envs 768 --agent.max-iterations 4000 2>&1 | tee ~/train_squat_up.log
```

- 日志别放 `/tmp`（重启会清空），放家目录。
- 必须带 `PYTHONUNBUFFERED=1` + `tee`，否则管道模式下日志滞后几分钟，
  且 traceback 看不到。**`tee` 后面不要再接 `tail -N`**，见 §2.3.1。
- 曲线与 checkpoint 落在 `logs/rsl_rl/elf3_squat_down/` 和 `logs/rsl_rl/elf3_squat_up/`
  （两边实验名分开，别混），
  看曲线：`.venv/bin/tensorboard --host 0.0.0.0 --port 6006 --logdir logs/rsl_rl`
  （别用裸 `tensorboard`：未激活 venv 会 `command not found`；缺命令则
  `uv pip install --python .venv/bin/python tensorboard`；本地配 SSH `-L 6006:127.0.0.1:6006` 转发）。

### 2.3.1 训练中「每轮指标」要实时可见

**症状**：跑 `bash scripts/run_squat_train.sh down` 时屏幕长时间不动，
几千轮训练结束后才「唰」地冒出几十行指标，中间完全看不到进度。

**根因**：旧版脚本把训练输出接成了

```bash
.venv/bin/train ... 2>&1 | tee ~/train_squat_down.log | tail -40   # ❌
```

`tail -N` 必须等 stdin 到 EOF 才能确定「最后 N 行」是哪几行，所以训练不结束
它一行都不吐。**`tee` 那一步其实一直在实时写日志**，只是终端被 tail 挡住了。
同理，`grep` / `awk` 接在管道里也会各自带一层块缓冲。

**修法**（2026-11-09）：管道末端只留 `tee`，想要末尾摘要就训完再 `tail` 日志文件：

```bash
.venv/bin/train ... 2>&1 | tee ~/train_squat_down.log               # ✔
```

脚本里 smoke 与正式训练统一走 `run_logged()`，两种模式都实时输出。

**正在跑的那次不用等改代码**，另开一个终端直接看日志文件即可：

```bash
tail -F ~/train_squat_down.log
# 只看每轮关键指标；grep 必须带 --line-buffered，否则又多一层缓冲
tail -F ~/train_squat_down.log | grep --line-buffered -E \
  'Learning iteration|Mean reward|Mean episode length|Metrics/'
```

**终端还是不动时，按这个顺序排查**：

| 检查 | 命令 | 期望 |
|---|---|---|
| 日志文件在不在长 | 隔几秒看两次 `ls -l --time-style=+%T ~/train_squat_down.log` | mtime 持续更新 |
| 日志里有没有逐轮行 | `grep -c -E 'iteration\|Iteration\|Metrics/' ~/train_squat_down.log` | 随轮数增长 |
| Python 是否 unbuffered | 启动命令里有没有 `PYTHONUNBUFFERED=1` | 脚本已 export，裸命令要自己加 |
| 管道里有没有缓冲环节 | `tail -N`（无 `-f`）、无 `--line-buffered` 的 `grep`、无 `fflush` 的 `awk` | 都不该有 |
| 是不是 `\r` 覆盖式进度条 | `wc -l` 很小但文件很大 | 是 → `CR_FIX=1 bash scripts/run_squat_train.sh down` |

`CR_FIX=1` 会在 `tee` 前用 `sed -u 's/\r/\n/g'` 把回车转成换行，让每轮变成
独立一行（旧版 rsl_rl / tqdm 用 `\r` 原地覆盖打印进度时需要）。`sed -u` 是
无缓冲的，不会引入新的延迟。

---

### 2.4 看训练有没有真的在学

三条必看指标（都在日志里，`Metrics/traj_*` 由 `squat_probe` 写）：

```bash
# 进度：应该从 0 一路涨到 1（= 能把整条轨迹播完）
grep -o "Metrics/traj_progress: [0-9.]*" ~/train_squat_down.log | tail -5

# 跟踪误差（弧度，腿）：< 0.25 rad 算跟上，> 0.6 基本没在跟
grep -o "Metrics/traj_err_rms_leg: [0-9.]*" ~/train_squat_down.log | tail -5

# 保持段能不能站住（v2 新增）：sym_err_rad / base_xy / base_yaw_deg / arm_leg_touch
grep -o "Metrics/sym_err_rad: [0-9.]*"  ~/train_squat_down.log | tail -5
grep -o "Metrics/base_xy: [0-9.]*"      ~/train_squat_down.log | tail -5
grep -o "Metrics/base_yaw_deg: [0-9.]*" ~/train_squat_down.log | tail -5
```

判据（前 300 轮之内应该出现）：

| 指标 | 好 | 坏 |
|---|---|---|
| `traj_progress` 均值 | → 0.9 以上 | 停在 0.3~0.4（中途塌了） |
| `traj_err_rms_leg` | < 0.25 rad | 恒 0.6 以上（没在跟，只在保命） |
| `sym_err_rad` | < 0.05 | > 0.1（还是不对称） |
| `base_xy` | < 0.03 m | > 0.1（在慢慢挪，会倒） |
| `base_yaw_deg` | < 3° | > 8°（身体在扭） |
| `arm_leg_touch` | ≈ 0 | 恒 0.3+（手臂压腿） |

> `traj_done_frac` 在 v2 里不再适合当判据：参考播完后还有 5 s 保持段，
> 这段时间它恒为 1，均值被稀释成 ~0.6，看不出好坏。

### 2.5 回放（训练完）

一条命令，自动找该任务目录下**最新的 checkpoint**：

```bash
bash scripts/run_squat_train.sh play down    # = play Elf3-Squat-Down-Play + 最新 model_*.pt
bash scripts/run_squat_train.sh play up
# 想指定某一份：
CKPT=logs/rsl_rl/elf3_squat_down/<run>/model_1000.pt \
  bash scripts/run_squat_train.sh play down
```

它等价于（down / up 的实验名是分开的，找文件不会混）：

```bash
MUJOCO_GL=egl .venv/bin/play Elf3-Squat-Down-Play \
  --checkpoint-file logs/rsl_rl/elf3_squat_down/<run>/model_4000.pt
```

启动后终端会打印 viser 地址，本地端口转发后打开即可（见 `train/README.md` §10.2）。

#### 回放里「蹲下去又站起来」是 `traj_finished` 触发的重置，不是策略在起身

参考表里 `down` 只有 124 帧（1.034 → 0.523 m，单调下降），`up` 也只有 102 帧，
两份 npz 都是单程的。所以回放里看到的「起身」只可能来自**回合结束后的 reset**：

- 训练时 `traj_finished`（参考播完）是必要终止项，回合该在 2.46 s 结束；
- 回放时它意味着每 2.46 s 重置一次，机器人瞬间回到初始站姿再蹲一遍 ——
  看起来就是「蹲下 → 站起 → 蹲下」的无限循环。

已在 `squat_env_cfg(play=True)` 里去掉这条（只影响回放配置），播完停在末帧、
一直保持极限蹲。启动日志会打印：

```
[squat][play] 已移除 traj_finished 终止：播完保持末帧，不重置
```

如果看到这行却仍在循环，检查是不是跑成了 `Elf3-Squat-Down`（训练配置）而不是
`Elf3-Squat-Down-Play`：`play` 读的是 `play_env_cfg`。兜底手段是 `--no-terminations`
（mjlab 自带，直接清空所有终止项）。

#### 判断「不好看」是参考的问题还是策略的问题

```bash
# 纯参考开环：残差乘 0，只让 PD 追轨迹。画面 = 轨迹本身能有多好看
MUJOCO_GL=egl .venv/bin/play Elf3-Squat-Down-Play --agent zero
```

对比着看：`--agent zero` 也难看 → 参考轨迹/物理参数问题（改 `squat_extreme.py`）；
只有策略难看 → 训练/奖励问题（加长训练、调权重、放松残差限幅）。
想留档或发给别人看，就把回放导出成 mp4，见 §2.6。
**默认用 `direct` 后端**（自己离屏渲染，不依赖 `play --video` / viewer / DISPLAY）；
`play --video` 只作为备选，它默认只录 200 步（4 s）/ 320×240，
而回放是「下蹲 → 一直保持末帧」，4 s 连 5 s 保持段都录不完。


---

### 2.6 回放导出 mp4

**默认 `direct` 后端**：`scripts/export_squat_video.py` 自己建
`render_mode="rgb_array"` 环境、跑 `env.step(policy(obs))`、逐帧 `base.render()`，
用流式 writer 写 mp4。不开 viewer、不解析 `play` 的 `--video` 参数、不需要
`DISPLAY`、帧边渲染边写（攒 1000 帧 1280×720 要 2.7 GB，会 OOM）。

`play --video` 保留为 `VIDEO_BACKEND=play` 备选。它要三件事同时成立：
tyro 的 bool flag 写法随 mjlab 版本变（`--video` 或 `--video True`）、
viewer 得能自己往前跑（无 DISPLAY 时 viser 停在等待连接，一步都不 step）、
`VideoRecorder` 的 `step_trigger` 得被 wrapper 触发。任何一环不对都是
「mp4 没生成」，而真正的报错藏在 play 的输出里 —— 2026-11-09 实踩。
**服务器上默认别用它。**

#### 2.6.1 一条命令（推荐）

```bash
cd ~/elf3
bash scripts/run_squat_train.sh video down          # 下蹲，默认 1000 步 = 20 s
bash scripts/run_squat_train.sh video up            # 起立
bash scripts/run_squat_train.sh video hold-squat   # 保持任务默认 6000 步 = 120 s
bash scripts/run_squat_train.sh video hold-stand

# 指定 checkpoint / 改分辨率 / 改时长 / 半速采样（渲染快一倍）
CKPT=logs/rsl_rl/elf3_squat_down/<run>/model_4000.pt \
VIDEO_STEPS=2000 VIDEO_W=1920 VIDEO_H=1080 VIDEO_EVERY=2 \
  bash scripts/run_squat_train.sh video down
```

自动找最新完好的 `model_*.pt`（跳过 < 4 KB 的截断文件）→ 导出到
`~/squat_<任务>_<run>_<迭代>.mp4`。每 100 步打印一次进度。

#### 2.6.2 等价的 Python 调用（具体代码）

```bash
cd ~/elf3
MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/python \
  scripts/export_squat_video.py \
    --mode down \
    --steps 1000 --every 1 \
    --width 1280 --height 720 \
    --out ~/squat_down.mp4

# 指定 checkpoint / 纯参考开环对照 / 改机位
MUJOCO_GL=egl .venv/bin/python scripts/export_squat_video.py \
  --mode hold-squat --steps 6000 \
  --checkpoint logs/rsl_rl/elf3_squat_hold_squat/<run>/model_3000.pt \
  --dist 3.0 --elev -45 --azim 200 --every 2

MUJOCO_GL=egl .venv/bin/python scripts/export_squat_video.py --mode down --zero
```

四个 `--mode` 自动带出任务 ID、实验目录、默认步数（步数 / 50 = 秒）：

| mode | 任务 ID | 实验目录 | 默认步数 |
|---|---|---|---|
| `down` | `Elf3-Squat-Down-Play` | `elf3_squat_down` | 1000（20 s） |
| `up` | `Elf3-Squat-Up-Play` | `elf3_squat_up` | 1000（20 s） |
| `hold-squat` | `Elf3-Squat-Hold-Play` | `elf3_squat_hold_squat` | 6000（120 s） |
| `hold-stand` | `Elf3-Stand-Hold-Play` | `elf3_squat_hold_stand` | 6000（120 s） |

常用参数：`--checkpoint`、`--out`、`--steps`、`--every`、`--fps`、`--width/--height`、
`--dist/--elev/--azim`、`--device`、`--zero`、`--task`（完全自定义任务 ID）。
`--every N` 时输出帧率自动取 `控制频率 / N`，视频时长仍等于真实仿真时长。

#### 2.6.3 备选后端 `VIDEO_BACKEND=play`

```bash
VIDEO_BACKEND=play bash scripts/run_squat_train.sh video down
```

等价裸命令：

```bash
cd ~/elf3
CKPT=logs/rsl_rl/elf3_squat_down/<run>/model_4000.pt

MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/play Elf3-Squat-Down-Play \
  --checkpoint-file "$CKPT" \
  --num-envs 1 \
  --video --video-length 1000 \
  --video-width 1280 --video-height 720
```

产物固定为 `logs/rsl_rl/<exp>/<run>/videos/play/rl-video-step-0.mp4`，
录满后 viewer 不会自动退出（裸命令需 `Ctrl-C`）。**脚本会把 play 的完整输出
写到 `~/squat_<任务>_video_play.log`，失败时自动回显最后 60 行并给出退出码**，
不再需要翻屏幕找报错。

| 参数 | 框架默认 | 这里给 | 为什么 |
|---|---|---|---|
| `--video-length` | **200 步** | 1000（down/up）/ 6000（hold） | 单位是**步数**不是秒；控制 50 Hz，步数 / 50 = 秒 |
| `--video-width/height` | **320×240** | 1280×720 | 默认分辨率看不清脚和手臂-腿干涉 |
| `--num-envs` | 配置里的值 | **1** | `VideoRecorder` 只录 env 0 |
| `--checkpoint-file` | 无 | **必须给** | 不是 `--checkpoint`；`--agent zero/random` 时框架禁用录像 |
| `VIDEO_BOOL` | 0 | 报解析错时设 1 | 把 `--video` 写成 `--video True`（新版 tyro） |

#### 2.6.4 「没生成 mp4」怎么排查

| 现象 | 原因 | 处理 |
|---|---|---|
| direct 逐帧 `[warn] 渲染失败` | `MUJOCO_GL` 没设 / EGL 不可用 / 显存被训练占满 | `export MUJOCO_GL=egl`，停掉同时跑的训练 |
| direct 报「mp4 写不出，已存 .npz」 | 环境里没有 ffmpeg | `.venv/bin/pip install imageio-ffmpeg`，或用 opencv（脚本自动兜底） |
| direct 一帧都没录到 | `render_mode` 没生效 / 上面两种 | 看脚本开头的 `[info] mp4 writer = ...` 有没有打出来 |
| play 后端退出码非 0、日志里有 `Error parsing --video` | bool flag 写法不对 | `VIDEO_BOOL=1`，或换回默认 direct |
| play 后端等满 900 s 超时、日志停在 viser 地址 | 无 DISPLAY / 没人连 viser，viewer 不 step | 换默认 direct |
| 两种都 OOM | 训练占着显存 | 停训练再录 |

play 配置里 `traj_finished` 已移除、`episode_length_s=1e6`，回放是「下蹲 → 一直保持」，
所以视频长度**完全由 `--steps` / `--video-length` 决定**，跟回合长度无关。
保持任务要判断「久站会不会倒」，§3.3 要求看 60~120 s，对应 3000~6000 步。

#### 2.6.5 后处理 / 取回本地

```bash
# 核对时长、帧数、分辨率（确认「步数 / 50 = 秒」在你的版本里成立）
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,nb_frames,r_frame_rate:format=duration,size \
  -of default=nw=1 ~/squat_down_*.mp4

# 转成浏览器 / 微信都能直接播的 H.264（moviepy 出的 mp4 偶尔被播放器挑）
ffmpeg -y -i in.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart out.mp4

# 下蹲 + 起立拼成一条完整蹲起循环（两段需同分辨率、同帧率）
printf "file '%s'\nfile '%s'\n" "$PWD/squat_down.mp4" "$PWD/squat_up.mp4" > /tmp/list.txt
ffmpeg -y -f concat -safe 0 -i /tmp/list.txt -c copy squat_cycle.mp4

# 0.5 倍慢放，看落脚和手臂-腿干涉
ffmpeg -y -i in.mp4 -filter:v "setpts=2*PTS" -an slow.mp4

# 下载到本机（别留在 /tmp，重启会清）
scp ubuntu22:~/squat_down_*.mp4 .
```

---

## 3. 蹲姿 / 站姿「保持」独立任务（hold）

§1.1 的 5 s 保持段只是「顺便学一下」：跟踪段占 62% 的步数，一个网络要兼顾两件事。
想让「长时间保持不动」成为第一目标，就得让**整个回合都是保持段** —— 于是拆成两个
独立任务，各自训一个网络：

| 任务 | 出生姿态 | 回合 | 参考 | 目标 |
|---|---|---|---|---|
| `Elf3-Squat-Hold` | 极限蹲（z 0.523 m，膝 149°） | 20 s | down 表**末帧冻结** | 蹲住不动 |
| `Elf3-Stand-Hold` | 站姿（z 1.034 m） | 20 s | down 表**首帧冻结** | 站住不动 |

**不新增参考表**：直接复用 `squat_ref_v1.npz` 的 down 表，把帧号冻结
（`TrajTrackActionCfg.freeze_frame=-1` / `0`）。冻结后 `traj_track / height_track /
up_track / symmetry` 全部自动退化成「保持这个位形」——奖励代码一行没改，
也就不存在两份奖励实现慢慢漂移的问题。

### 3.1 与跟踪任务的差异

| 维度 | 跟踪（down / up） | 保持（hold） | 为什么 |
|---|---|---|---|
| 回合 | 2.46 s 跟踪 + 5 s 保持 | **20 s 全程保持** | 保持占比 100% 才能成为第一目标 |
| 扰动 | 1.0~2.5 s / ±0.15 m/s | **0.8~2.0 s / ±0.25 m/s** | 不推的话参考位形本身准静态稳定，什么都不做也能满分 |
| 初始状态 | 基座 ±1 cm，关节不扰动 | 基座 ±2 cm / ±4.6°，**关节 ±0.05 rad** | 否则策略只记住「初始就是这个」，一推就崩 |
| 额外奖励 | — | `quiet`（关节速度 RMS，σ 0.8 rad/s，w 0.7）；`action_rate_l2` -0.02 → **-0.05** | 保持的敌人不是姿势错，是抖 |
| 漂移终止 | 1.2 m | **0.5 m** | 保持任务里挪半米就是错的 |
| 塌陷终止 | z < 0.28 | 蹲 **0.35** / 站 **0.90** | 站姿塌 13 cm 就是跪了 |
| PPO | 32 步 / 4000 轮 | **64 步 / 3000 轮** | 回合 1000 步，32 步只覆盖 3%，采不到完整恢复 |

### 3.2 跑

```bash
# 先冒烟（会额外跑两个 hold 任务的 5 轮）
bash scripts/run_squat_train.sh smoke

# 只训两个保持任务（先 squat 后 stand）
bash scripts/run_squat_train.sh hold

# 单独一个
bash scripts/run_squat_train.sh hold-squat
HOLD_EPISODE=40 bash scripts/run_squat_train.sh hold-stand    # 回合拉到 40 s

# 回放（自动找该实验目录下迭代数最大的 model_*.pt）
bash scripts/run_squat_train.sh play hold-squat
bash scripts/run_squat_train.sh play hold-stand

# 导出 mp4（direct 后端，hold 默认 6000 步 = 120 s，够判断「久站会不会倒」）
bash scripts/run_squat_train.sh video hold-squat
bash scripts/run_squat_train.sh video hold-stand
```

四个任务四份实验目录，互不覆盖：

```
logs/rsl_rl/elf3_squat_down/          跟踪：站 -> 蹲
logs/rsl_rl/elf3_squat_up/            跟踪：蹲 -> 站
logs/rsl_rl/elf3_squat_hold_squat/    保持：极限蹲
logs/rsl_rl/elf3_squat_hold_stand/    保持：站姿
```

启动日志里要能看到这两行，否则配置没生效（`ELF3_HOLD_EPISODE` 是 import 时读的）：

```
[hold] squat（极限蹲保持）：20.0 s/回合，参考冻结在 down 第 123/123 帧，...
[traj] down: T=124 帧 ... | 冻结在第 123 帧（不推进，参考=静态位形，z=0.523 m）
```

### 3.3 判断「真的稳」还是「看着稳」

保持任务唯一的产出就是稳定性，所以判据看**趋势**，不看某一轮的值：

| 指标 | 稳 | 不稳 |
|---|---|---|
| `Metrics/base_xy` | 收敛到常数（< 0.03 m） | **单调上升** —— 慢漂 |
| `Metrics/base_yaw_deg` | 收敛（< 3°） | 单调涨 —— 身体在拧 |
| `Metrics/joint_speed` | < 0.5 rad/s | 长时间 > 1.5 —— 一直在抖 |
| `Metrics/traj_z` | 稳在参考 ±2 cm | 缓慢下沉 —— 腿在软 |
| `Mean episode length` | ≈ 1000 步（跑满 20 s） | 卡在 300~600 步 —— 5~12 s 就倒 |

`Mean episode length` 是最省事的一条：跑满 1000 步 = 整回合没摔。

回放时**别只看 10 s**。`Elf3-Squat-Hold-Play` 的回合是 1e6 s 且没有扰动，
让它自己跑 60~120 s 再判断：收敛就是稳，单向下滑就是没学透 —— 那时候该做的是
加大 `quiet` / `base_anchor` 权重或拉长 `HOLD_EPISODE` 重训，不是继续加迭代。

---

## 4. 常见报错 → 处理

| 报错 | 原因 | 处理 |
|---|---|---|
| `KeyError: 'Elf3-Squat-Down'` | 任务没注册（pull 了但没装/装的是旧副本） | `bash train/install_task.sh` |
| `KeyError: 'down/q'` / `找不到 squat_ref_v1.npz` | 参考表没进仓库 | `python train/assets/build_squat_ref.py`（需要 down/up 两份 npz） |
| `拿不到任何平地地形实现` | 这版 mjlab 既没有 `flat` 也没有 `pyramid_stairs_inv` | 把 traceback 发我，改 `squat_env_cfg._flat_terrain()` 的第三条分支 |
| `关节名对不上` 警告 | 机器人 XML 的关节顺序变了 | 重跑 `build_squat_ref.py`，再看动作项打印的 target 顺序 |
| `控制周期 ... != 轨迹 dt` 警告 | 改了 `decimation` / `timestep` | 保持 0.002×10，或把 `TrajTrackActionCfg.advance` 设成 2 |
| 训练指标全 0 / `traj_progress` 不动 | 探针没跑到 | 确认 `squat_probe` 的权重是 1e-9 而不是 0（0 会被 RewardManager 跳过） |
| `play --agent zero` 1 s 内就摔 | 参考本身站不住 | 先别训，把 log 发我：多半是初始姿态或摩擦随机化的问题 |

---

## 5. 文件清单

| 文件 | 作用 |
|---|---|
| `train/assets/build_squat_ref.py` | 把 down/up 轨迹整理成 `squat_ref_v1.npz`（29 关节 + 高度 + 朝向） |
| `train/assets/ref_tables/squat_ref_v1.npz` | 成品参考表（14 KB，入库） |
| `train/mjlab_tasks/crab/traj_ref.py` | 参考表加载 + 进程内缓存 |
| `train/mjlab_tasks/crab/traj_action.py` | `TrajTrackAction`：时间轴 + 残差动作项 |
| `train/mjlab_tasks/crab/squat_mdp.py` | 观测/奖励/终止项（含 hold 用的 `quiet` / `joint_speed`） |
| `train/mjlab_tasks/crab/squat_env_cfg.py` | 两个**跟踪**任务的环境配置（平地、无速度指令） |
| `train/mjlab_tasks/crab/squat_hold_cfg.py` | 两个**保持**任务的环境配置（参考帧冻结、20 s 回合、强扰动） |
| `train/mjlab_tasks/crab/rl_cfg.py` | `elf3_squat_ppo_runner_cfg(which)`，四个实验名分开 |
| `train/mjlab_tasks/crab/__init__.py` | 注册 8 个任务（4 任务 × 训练/回放） |
| `train/install_task.sh` | 自检清单加到 8 个任务 |
| `scripts/run_squat_train.sh` | 冒烟 + 训练 + 回放 + 导出 mp4（`smoke` / `all` / `down` / `up` / `hold` / `hold-squat` / `hold-stand` / `play` / `video`） |
| `scripts/export_squat_video.py` | mp4 导出主实现：离屏 rgb_array + 逐帧渲染 + 流式写 mp4，不依赖 viewer / DISPLAY / `play --video` |
| `train/export_onnx.py` | 导出 ONNX + 观测契约 JSON；`--squat <mode>` 自动找 ckpt，含 load 签名兼容、torch 直出兜底、数值对拍 |
| `scripts/export_squat_npz.py` | 导出下蹲/起立各自独立的参考 npz（29 关节 `q` + 38 维 `qpos` + 部署契约），与 ONNX 一一配对 |

参考轨迹的来源见 `docs/squat_extreme.md`（`launch/split_traj.py` 从循环轨迹切出
down / up 两段，接缝帧一致）。

---

## 6. 模式时长与结束状态（部署语义）

> **先说清楚边界**：仓库里目前**没有真机部署 / 模式切换的实现**。
> 只有 mjlab 仿真训练与回放；`train/export_onnx.py` 能按 `--task` 导出任意注册任务的
> actor 网络，但没有状态机把蹲起策略接进 `sim/vendor/bxi_controller_ros2` 那套 ROS2 框架。
> 下面是从仿真配置里读出来的**模式契约**，真机接入必须由上层状态机显式落地。

### 6.1 三个场景，三种时长

| 场景 | down | up | 到点之后 |
|---|---|---|---|
| **训练回合**（`squat_env_cfg(play=False)`） | 2.46 + 5 + 0.5 = **7.96 s** | 2.02 + 5 + 0.5 = **7.52 s** | `time_out` → **reset 回出生姿态**（down 回站姿、up 回极限蹲） |
| **回放 / 部署态**（`play=True`） | 动作 **2.46 s**（124 帧 × 20 ms） | 动作 **2.02 s**（102 帧 × 20 ms） | **没有结束**：参考帧钳在末帧，无限期保持 |
| **保持任务**（hold，play=True） | — | — | 出生即末帧/首帧，全程冻结，无限期保持 |

动作段长度来自 `squat_ref_v1.npz`：`dt=0.02`、`duration=(T-1)*dt`，
down 124 帧 → 2.46 s（z 1.0339 → 0.5232 m），up 102 帧 → 2.02 s（0.5232 → 1.0339 m）。
训练回合的 `+5` 是 `ELF3_SQUAT_HOLD`，`+0.5` 是余量；两者都不是部署时长。

### 6.2 回放态为什么没有「结束」

三处代码共同决定，缺一不可（都在 `squat_env_cfg.py` / `traj_action.py`）：

1. `play=True` 时 `cfg.episode_length_s = int(1e6)`（≈ 11.6 天），`time_out` 实际上永不触发；
2. `play=True` 时 `terminations.pop("traj_finished")`，同时 `events.pop("push_robot")`、
   `enable_corruption=False` —— 不再重置，也不再人为推它；
3. `TrajTrackAction.process_actions()` 每步 `idx += 1` 后 `.clamp_(max=T-1)`，
   **到末帧就永久停住**，参考寄存器变成静态位形。

所以切换后的最终状态是：

* **down**：2.46 s 走完 → 极限蹲（z≈0.523 m、膝 149°、躯干前倾 18.5°），
  策略继续以 50 Hz 输出残差（腿 ±0.35 / 腰 ±0.15 / 臂 ±0.12 rad）稳住这个位形；
  不会自己起身，不会自动退出模式。
* **up**：2.02 s 走完 → 站姿（z≈1.034 m），之后无限保持站姿。

**两个策略是分开训的，down 不会自动接 up**。要「蹲下去再站起来」的完整循环，
必须由上层显式切模式（或用 §6.5 的状态机）。同理，也没有退出码、没有自动回到默认站立模式。

### 6.3 「动作完成」信号从哪来

`TrajTrackAction.finished` 在 `_idx >= T-1` 后恒为 `True`（冻结模式下恒 False）。
play 里它没被接成终止项，但**真机可以拿它当 done**：帧号到 `T-1` 即动作完成。
更稳的做法是自己维护一个 0..T-1 的帧计数器——因为观测本身依赖它：

```
actor 观测 = base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3)
           + joint_pos(29) + joint_vel(29) + actions(29)
           + traj_joint_err(29) + traj_height_err(1) + traj_progress_sincos(2)
```

后三项（`traj_ref_err` / `traj_height_err` / `traj_progress`）都读的是
`TrajTrackAction` 的参考寄存器。**真机上必须把 `squat_ref_v1.npz` 和帧计数器一起
搬到控制器**，每 20 ms 推进一帧，否则策略拿不到这几路输入。
控制周期必须是 20 ms（`0.002 × 10`），否则参考会被播快/播慢，`__init__` 里会打 warn。
这是蹲起策略与爬楼策略部署时最大的区别：爬楼策略的观测只依赖机器人自身传感器，
蹲起策略额外依赖一条外部时间轴。

### 6.4 唯一会「结束」的情况：异常终止

| 终止项 | 阈值 | play 里的后果 |
|---|---|---|
| `fell_over` | 倾角 > 55° | done → reset 回出生姿态 |
| `torso_contact` | 躯干触地力 > 20 N | 同上 |
| `base_too_low` | down z<0.28 / up z<0.30 m | 同上 |
| `drifted` | 水平位移 > 1.2 m | 同上 |
| `time_out` | 1e6 s | 实际不会触发 |

`export_squat_video.py` 的逐帧循环**不主动处理 done**，所以录像里看不到 reset；
但 mjlab `play` 的交互循环会在 done 时重置。历史上「蹲下去又站起来」的假象就是
`traj_finished` 触发 reset，见 §2.5「回放里蹲下去又站起来」那段。

> ⚠️ **真机上不能照搬 reset**：`init_state` 是另一个位形（down 的出生是站姿），
> 重置等于让关节目标瞬间跳变几十度，比摔倒本身更危险。
> 触发上述条件应改走软急停：冻结当前关节目标 + 阻尼下电，或切到预定义的安全过渡轨迹。

### 6.5 真机接入要补的四件事

1. **参考时间轴**：控制器加载 `squat_ref_v1.npz`，切模式时帧计数器清零，
   20 ms 推进一帧，到 `T-1` 发出 `motion_done`；保持期间不再推进（等价 `freeze_frame`）。
2. **状态迁移**（建议的四态机）：
   `DOWN(2.46 s)` → `HOLD_SQUAT` → `UP(2.02 s)` → `HOLD_STAND`。
   `motion_done` 后**切到对应的 hold 策略**（`Elf3-Squat-Hold` / `Elf3-Stand-Hold`），
   而不是继续用 down/up 网络外推——后者的训练只覆盖到 7.96 / 7.52 s，
   长时间保持是分布外；hold 策略整个 20 s 回合都在学「保持」，且观测不含 progress，
   天然适合无限期运行。
3. **安全兜底**：§6.4 的四条终止改造成软急停；再加超时保护
   （例如 down 超过 3.5 s 仍未到末帧就报错停机），防止帧计数器卡住。
4. **策略导出**：`train/export_onnx.py --task Elf3-Squat-Down-Play --checkpoint ...`
   四个任务各导一份；导出后务必核对观测拼接顺序与 §6.3 的维度一致，
   并确认真机能否提供 `base_lin_vel`（没有估计器就要改观测重训，见
   `docs/crab_rl_training.md` 里爬楼版的处理）。

---

## 7. 导出 ONNX

`train/export_onnx.py` 现在**四个蹲起/保持任务开箱即用**：自动找最新完好的
checkpoint、自动带出任务 ID 与实验目录、同时写一份观测契约 JSON。

### 7.1 一条命令

前提：在**仓库根目录**、用装了 mjlab 的 `.venv`、且已 `git pull` 拿到新脚本。

```bash
cd ~/elf3
.venv/bin/pip install onnx onnxruntime          # 首次；导出/对拍要用

.venv/bin/python train/export_onnx.py --squat down
.venv/bin/python train/export_onnx.py --squat up
.venv/bin/python train/export_onnx.py --squat hold-squat
.venv/bin/python train/export_onnx.py --squat hold-stand

# 指定 checkpoint / 自定义输出路径
.venv/bin/python train/export_onnx.py --squat down \
  --checkpoint logs/rsl_rl/elf3_squat_down/<run>/model_4000.pt \
  --out train/checkpoints/squat_down.onnx
```

| mode | 任务 ID | 自动找 ckpt 的目录 | 默认产物 |
|---|---|---|---|
| `down` | `Elf3-Squat-Down-Play` | `logs/rsl_rl/elf3_squat_down/` | `logs/export/squat_down.onnx` |
| `up` | `Elf3-Squat-Up-Play` | `logs/rsl_rl/elf3_squat_up/` | `logs/export/squat_up.onnx` |
| `hold-squat` | `Elf3-Squat-Hold-Play` | `logs/rsl_rl/elf3_squat_hold_squat/` | `logs/export/squat_hold_squat.onnx` |
| `hold-stand` | `Elf3-Stand-Hold-Play` | `logs/rsl_rl/elf3_squat_hold_stand/` | `logs/export/squat_hold_stand.onnx` |

自动选的是「最新 run 里迭代数最大的 `model_*.pt`」，会跳过 < 4 KB 的截断文件
（训练被 kill 时写坏的）。**爬楼任务的原用法不变**：

```bash
.venv/bin/python train/export_onnx.py \
  --task Elf3-Crab-Residual \
  --checkpoint logs/rsl_rl/elf3_crab/<run>/model_3000.pt \
  --out train/checkpoints/elf3_crab_residual.onnx
```

非 `--squat` 模式必须显式给 `--checkpoint`；不给会直接报错，不会默默导一个默认爬楼模型。

### 7.2 产物与契约

每次导出两个文件（重录时旧 `.onnx` 先挪成 `.prev.onnx`，不会被误当新产物）：

```
logs/export/squat_down.onnx
logs/export/squat_down.json     ← 真机侧照着它拼观测
```

JSON 里对部署有用的字段：

| 字段 | 含义 |
|---|---|
| `obs_dim` | actor 观测总维度，**以这个为准，别手算** |
| `obs_terms_order` | 观测项拼接顺序（严格按 `cfg.observations["actor"].terms` 字典顺序） |
| `action_dim` | 29 |
| `action_semantics` | 输出是残差、`q_target` 的完整后处理公式 |
| `reference.table` / `traj_key` | 要搬到控制器上的参考表与键 |
| `reference.frames` / `dt` / `duration_s` | 124 / 0.02 / 2.46（down），102 / 0.02 / 2.02（up） |
| `reference.freeze_frame` | hold 任务冻结的帧；非 null 时全程不推进 |
| `reference.z_frozen` | hold 任务真正要保持的高度（**不是 `z_end`**） |
| `verify` | ONNX 与 PyTorch 策略的数值对拍结果 |

hold 任务的 actor 观测**少 `traj_progress` 两项**（`with_progress=False`），
所以维度比跟踪任务少 2 —— 导出脚本会从 `env.reset()` 实测，不需要手改。

契约里的 `reference.table` 指向合并表 `squat_ref_v1.npz`；若控制器按模式
各加载一份，用 §8 导出的 `squat_down.npz` / `squat_up.npz`（内容逐位相同）。

### 7.3 自动验证

导出后会用 `onnxruntime` 载入，检查输入维度是否等于 `obs_dim`，再用同一个随机观测
分别跑 `runner.get_inference_policy()` 与 ONNX，要求 `max|Δ| <= 1e-4`；不一致直接
以退出码 5 报错。这一步是在防「导到了不含 obs 归一化的模块」——那类模型能加载、
能出数，但输出全是错的，比没有模型更危险。确实是误报时加 `--skip-verify`。

服务器版 mjlab 的归一化模块就包在 `runner.alg.actor` 里（`diagnose_policy.py` 的
「归一化统计量体检」打印过它的 running mean/var），所以 runner 自带导出和 torch
直出都不会丢统计量。别在部署侧再手工归一化一次。

```bash
# 手动再看一眼输入输出
.venv/bin/python - <<'PY'
import onnx
m = onnx.load("logs/export/squat_down.onnx")
print([(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print([(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
PY
```

### 7.4 坑（按踩到的概率排序）

1. **ONNX 输出是 29 维残差，不是关节目标。** 部署侧必须复现
   `q_target = q_ref(frame) + ACTION_SCALE_MAP * (clip(a, ±clip_rad/scale) * residual_scale)`，
   clip 是腿 0.35 / 腰 0.15 / 臂 0.12 rad。直接把输出当关节角下发，机器人会瞬间乱甩。
   项目里 `crab_replay.py --policy onnx-residual` 就是同样的后处理范例。
2. **观测顺序错了模型也会正常出数**，只是输出是错的。严格按 JSON 的
   `obs_terms_order` 拼，别按自己觉得合理的顺序。
3. **真机不存在 `traj_*` 这三路观测**：`traj_joint_err` / `traj_height_err` /
   `traj_progress_sincos` 都读的是仿真里 `TrajTrackAction` 的参考寄存器。
   控制器必须加载参考表并维护帧计数器（20 ms/帧、到 `frames-1` 停止推进），
   否则策略缺输入。详见 §6.3 / §6.5。
4. **`MUJOCO_GL=egl`**：脚本要建一个 `ManagerBasedRlEnv` 才能实测观测维度，
   无 DISPLAY 的服务器要设这个环境变量；导出本身不吃 GPU，但别和训练抢显存。
5. **版本兼容已内置**：`runner.load` 依次试 `load_cfg/strict` → `map_location` →
   最简三签名；导出默认 `--engine auto` 先试 `runner.export_policy_to_onnx`，
   没有该方法就用 `torch.onnx.export` 导 `runner.alg.actor`。想强制走哪条用
   `--engine runner` / `--engine torch`；`env.reset()` 拿不到维度时用 `--obs-dim <N>`。
6. **一个 ONNX 只对应一个任务**。down / up / hold 是分开训的四个网络，
   四份 ONNX 都要导，按 §6.5 的四态机切换，不能拿一份复用。

### 7.5 部署侧最小骨架（伪代码）

```python
import json, numpy as np, onnxruntime as ort

c = json.load(open("logs/export/squat_down.json"))
sess = ort.InferenceSession(c["onnx"])
inp = sess.get_inputs()[0]
ref = np.load(c["reference"]["table"])
key = c["reference"]["traj_key"]
q_ref = ref[f"{key}/q"]                      # [T, 29]
z_ref = ref[f"{key}/z"]
T, frame = c["reference"]["frames"], 0
scale = np.asarray(ACTION_SCALE_MAP)        # 顺序与 q_ref 列一致
clip = np.where(is_leg, 0.35, np.where(is_waist, 0.15, 0.12))

def control(robot_state):
    global frame
    obs = np.concatenate(build_blocks_in_order(c["obs_terms_order"], robot_state,
                                               q_ref[frame], z_ref[frame]))
    assert obs.size == c["obs_dim"]
    a = sess.run(None, {inp.name: obs[None].astype(np.float32)})[0][0]
    raw = np.clip(a, -clip / scale, clip / scale)        # residual_scale 默认 1
    q_target = q_ref[frame] + scale * raw
    frame = min(frame + 1, T - 1)                       # 到末帧停住 = §6 的保持态
    return q_target
```

`build_blocks_in_order` 里 `traj_joint_err = q_meas - q_ref[frame]`、
`traj_height_err = z_meas - z_ref[frame]`、`traj_progress_sincos = [sin(πp), cos(πp)]`，
`p = frame / (T-1)`。hold 任务把 `frame` 固定成 `freeze_frame`，且**不拼 progress 块**。

---

## 8. 导出下蹲 / 起立参考 npz

> 只想要 **MuJoCo 回放用的 38 维 qpos 轨迹**？仓库里本来就有两份，直接用即可，
> 不用跑本节的脚本：
> `sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/data/mujoco_simulation/`
> 下的 `squat_extreme_down_traj.npz`（124 帧 / 2.46 s）与
> `squat_extreme_up_traj.npz`（102 帧 / 2.02 s），由 `launch/split_traj.py` 切出，
> 可直接喂 `python squat_replay.py --traj squat_extreme_down_traj.npz`。

### 8.1 为什么要再导一份

**真机部署要的不是上面那两份。** 策略的 actor 观测里有
`traj_joint_err` / `traj_height_err` / `traj_progress_sincos`（§6.3、§7.4），
它们读的是 29 关节参考角 `q[frame]` 和基座高度 `z[frame]`，而原始轨迹里只有 38 维
`qpos`。训练侧把这些烘焙进了 `train/assets/ref_tables/squat_ref_v1.npz`，但那份是
**down / up 合并在一个文件里**（键名带 `down/` `up/` 前缀），且不含 `qpos`。

`scripts/export_squat_npz.py` 把两者合成**每个模式一份、自包含**的 npz，
默认输出到 `logs/export/`，正好与 `train/export_onnx.py` 的产物一一配对：

```
logs/export/squat_down.onnx  +  logs/export/squat_down.npz
logs/export/squat_up.onnx    +  logs/export/squat_up.npz
logs/export/squat_ref_manifest.json    ← 帧数、时长、sha256 校验和
```

### 8.2 一条命令

```bash
cd ~/elf3
python scripts/export_squat_npz.py                       # 两份都导（纯 numpy，不用 venv/GPU）

python scripts/export_squat_npz.py --mode down           # 只导下蹲
python scripts/export_squat_npz.py --outdir sim/vendor/onnx   # 和 ONNX 放一起
python scripts/export_squat_npz.py --prefix squat_v2    # 换文件名前缀
```

脚本只依赖 numpy，**不 import mjlab / mujoco，不需要 GPU 或 DISPLAY**，本机也能跑。
输入是三份已入库的文件（两份原始轨迹 + 合并参考表），所以产物可随时重建。
`logs/` 被 gitignore，交付时记得把这两份 npz 一起带上。

### 8.3 每份 npz 的键

| 键 | 形状 / 类型 | 用途 |
|---|---|---|
| `q` | `[T,29]` float32 | **29 个可控关节参考角**，`traj_joint_err = q_meas - q[frame]`；动作后处理也用它 |
| `qpos` | `[T,38]` float64 | MuJoCo 全量 qpos，可直接喂 `squat_replay.py` 回放验证姿态 |
| `z` | `[T]` float32 | 基座高度，`traj_height_err = z_meas - z[frame]` |
| `up` / `pitch` | `[T,3]` / `[T]` | 躯干 up 向量与前倾角（度），验收/可视化用 |
| `time` / `dt` | `[T]` / 标量 | `dt=0.02`（50 Hz）；`time = arange(T)*dt` |
| `names` | `[29]` | 与 `q` 的列一一对应（`JOINT_NAMES` 顺序） |
| `joint_names` | `[29]` | 同上，别名，兼容 `squat_replay.py` |
| `meta` | dict | 部署契约，见下 |

`meta` 里对控制器有用的字段：`mode`、`task`、`frames`、`duration_s`、
`control_hz=50`、`z_start` / `z_end`、`freeze_at_end=True`、
`qpos_layout`（`0:3` 位置 / `3:7` 四元数 wxyz / `7:36` 29 关节 / `36:38` 两个被动头关节）、
`action_formula`、`clip_rad`（腿 0.35 / 腰 0.15 / 臂 0.12 rad）、
`progress_formula`、`obs_from_ref`、`source`、`ref_table`。

### 8.4 导出时自动做的交叉校验

21 项断言，任一不过就**退出码 1、不落盘**（别用 `--no-verify` 蒙混过去）：

* `q` 与原始 `qpos[:,7:36]`、`z` 与 `qpos[:,2]`、`time` 与 `arange(T)*dt` 一致；
* 关节名与 `JOINT_NAMES` 逐项一致（防 XML 关节顺序变了导致静默错位）；
* 帧数、`dt=0.02` 一致；`down` 高度单调下降、`up` 单调上升；
* 单帧关节跳变 < 0.30 rad（实测 down 0.0762 / up 0.0455）；
* **接缝**：`down` 末帧的 38 维 `qpos` 与 `up` 首帧完全相同（实测差 0.00），
  蹲姿高度一致 —— 这保证 `DOWN → UP` 切换时关节目标不跳变。

`q` / `z` 是**逐位复制**训练参考表（float32），不是重算，所以部署侧算出来的
`traj_joint_err` 与训练时完全相同，不会因为浮点差异产生分布外输入。

### 8.5 部署侧最小读取

```python
import numpy as np, onnxruntime as ort

d = np.load("squat_down.npz", allow_pickle=True)
q_ref, z_ref, T = d["q"], d["z"], int(d["meta"].item()["frames"])
frame = 0

def control(robot_state, action):          # 20 ms 调一次
    global frame
    obs = build_obs(robot_state, q_ref[frame], z_ref[frame], frame / (T - 1))
    a = sess.run(None, {inp.name: obs[None].astype(np.float32)})[0][0]
    q_target = q_ref[frame] + scale * np.clip(a, -clip/scale, clip/scale)
    frame = min(frame + 1, T - 1)         # 到末帧停住 = §6 的无限保持态
    return q_target
```

切到 `up` 模式时重新 `np.load("squat_up.npz")` 并把 `frame` 清零；因为接缝帧相同，
切换瞬间 `q_ref[0]` 与上一模式的末帧一致，不会跳目标。

### 8.6 三个坑

1. **hold 任务没有独立 npz。** `Elf3-Squat-Hold` / `Elf3-Stand-Hold` 复用 down 表并把帧号
   冻结在 123 / 0（§3），所以 `squat_down.npz` 就是它们的参考表，控制器把 `frame`
   固定住、不推进即可，不需要第五个文件。
2. **`q` 是 29 维、`qpos` 是 38 维**，别混。ONNX 观测和动作后处理用 `q`；
   MuJoCo 仿真回放才用 `qpos`。`qpos[7:36]` 才等于 `q`，`36:38` 是被动头关节。
3. **`dt` 必须对齐 20 ms。** 帧计数器跑快/跑慢会让 `q_ref` 与机器人实际状态
   错位，表现为「蹲到一半开始抖」。§6.5 的超时保护（down 超过 3.5 s 仍未到末帧就停机）
   也依赖这个时间基准。

---

## 9. 在网页端 MuJoCo WASM 里播放

**能播，而且不需要 GPU / 训练 / ONNX。** `web/` 里跑的是 MuJoCo 官方
WebAssembly 构建，页面先用 VFS 编译 `web/assets/elf3.xml`，回放时按时间插值把
`qpos` 写进 `data.qpos`，再调 `mj_kinematics` 刷新几何位姿。也就是说它播的是
**录好的姿态序列**，不是策略网络，也不是真实物理。§8 导出的
`logs/export/squat_{down,up}.npz` 正好就是这样的序列（`qpos [T,38]` @ 50 Hz），
所以只要烘焙一次即可：

```bash
python scripts/export_squat_npz.py       # 已有 squat_down/up.npz 可跳过
python web/tools/bake_squat.py            # 生成 3 段网页回放数据
cd web && node server.mjs --no-https --open-path "/?motion=squat_cycle"
```

浏览器打开：

| URL | 内容 |
| --- | --- |
| `?motion=squat_cycle` | 下蹲 → 蹲姿保持 1 s → 起立 → 站姿保持 1 s，323 帧 / 6.46 s，无缝循环 |
| `?motion=squat_down` | 124 帧 / 2.46 s，网页端**自动循环**（回卷时从蹲姿跳回站姿起点）；真机仍是 `freeze_at_end` 冻结在蹲姿 |
| `?motion=squat_up` | 102 帧 / 2.02 s，网页端自动循环（回卷跳回蹲姿起点）；真机冻结在站姿 |

也可以在右侧面板「运动仿真 → 回放」下拉里直接选；选蹲起会自动隐藏两套台阶、
切到 3/4 机位（能同时看清膝角与躯干前倾）。VR 头显里用同一个 HTTPS 地址 + 相应
URL 参数即可 1:1 观看。

**三个和真机部署不同的地方，别混：**

1. **不跑策略、不跑物理**。网页端没有 onnxruntime，也不调 `mj_step`，所以没有
   重力 / 接触 / 扰动，机器人永远不会倒 —— 它演示的是**设计出来的参考动作**，
   不是 `Elf3-Squat-*` 策略的控制效果。想看策略闭环的实际画面，要在服务器把
   MuJoCo + §7 的 `squat_down.onnx` 闭环每步 `qpos` 录成同格式 npz，再用
   `python web/tools/bake_squat.py --src-dir <目录>` 烘焙（键名保持一致）。
2. **38 → 36 维关节对账**。网页模型 `elf3.xml` 是老版 nq=36，没有
   `head_z` / `head_y` 两个被动头关节；`bake_squat.py` 按关节名把 npz 的
   `qpos[:, :36]` 重排后再写 bin，不依赖列顺序不变。
3. **落地自检**。脚本按网页 `MjScene.robotMinZ()` 的公式逐帧核对视觉网格最低点
   （**不要重复叠加 `mesh_pos`**，MuJoCo 已把质心偏移折进 `geom_xpos`）。
   当前 226 帧全部为 0.00 cm，即脚底正好贴地，`zOffset = 0`；偏了会直接报错，
   而不是在网页里看到脚陷进地板。

完整的网页端数据格式、循环拼接、`meta.loop` 语义（现在是「首尾是否同相位」的
数据标记，网页端一律自动循环）与自检项，见 `web/README.md` §3 / §7.8。

