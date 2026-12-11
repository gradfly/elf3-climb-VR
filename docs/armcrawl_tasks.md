# armcrawl 三段残差 RL 任务：站立↔俯卧 与 匍匐爬行

三段参考**共用一张表** `train/assets/ref_tables/armcrawl_ref_v1.npz`，但用**不同键组**，
训练任务、出生姿态、奖励侧重、checkpoint、实验目录全部独立，互不覆盖。

> 匍匐「前进/左转/右转」的转向参考 + heading 观测 + 训练策略见 [`armcrawl_turn.md`](armcrawl_turn.md)
> （三个独立任务 `Elf3-Armcrawl-{Straight,Left,Right}`，obs 136 维）。真机遥控接线仍待实现。

## 键组与任务对照

| 阶段 | 参考键 | 任务 ID | 帧数 / 时长 | 出生 z | 参考 x |
|---|---|---|---|---:|---|
| 站立→俯卧首帧（prone2stand 逆运动） | `stand2prone/*` | `Elf3-Stand2Prone` / `-Play` | 243 / 4.86 s | 1.034 m | -0.677 → 0 |
| 匍匐爬行 0.40 m/s | `armcrawl/*` | `Elf3-Armcrawl` / `-Play` | 100 / 1.98 s | 0.300 m | 0 → 0.792 m |
| 匍匐→站立（双脚钉死+重心四点区内+3次手撑，2× 提速） | `prone2stand/*` | `Elf3-Prone2Stand` / `-Play` | 243 / 4.86 s | 0.300 m | 固定 0 |

三段可无缝串联：`stand2prone` 末帧 = `armcrawl` 首帧 = `prone2stand` 首帧；
`prone2stand` 末帧回到站立（= `stand2prone` 首帧）。但训练时是三个独立任务。

### 站立→俯卧 = 匍匐→站立的逆运动（2026-12-11 起）
`stand2prone.npz` **直接取 `prone2stand.npz` 的时间倒序**（`scripts/armcrawl_stand2prone.py`
默认路径，旧正向几何生成保留在 `--legacy`）。243 帧 / 4.86s，与起身段严格镜像：
- 首帧 = p2s 末帧 = 站立（x=-0.677，脚掌钉地点）；
- **末帧 = p2s 首帧 = `p2_cycle[0]`（匍匐爬行首帧），逐元素误差 0.000000** —— 满足
  「站立→俯卧末帧与爬行首帧一致」硬性衔接；
- 同一轨迹倒放，自碰 0 / 穿地 0 / max|Δq| 9.50°/帧 与 p2s 完全一致。
- 依赖顺序：先跑 `armcrawl_prone2stand.py`，再跑本脚本（本脚本读 p2s 并断言末帧）。

### 匍匐→站立的结构（双脚钉死 + 双手撑地交替后撤 + 躯干抬起）
`prone2stand.npz` 的 `stage` 字段标记四段：
`prone`（俯卧静止 3 帧）→ `hand_walk`（134 帧）→ `rise`（55 帧）→
`stand`（深蹲直接起立 51 帧，复用 `squat_extreme_up_traj`，**无 prep_hold**）。
总 **243 帧 / 4.86 s**。几何按 486 帧原速生成后，用 `SPEEDUP=2` 各段均匀抽取一半帧
（保留每段首末帧），DT 仍 0.02 → 关节速度翻倍、总时长减半（用户 2026-12-11「速度提高 2 倍」）。

- **`hand_walk`**：双脚世界坐标从首帧就钉死在俯卧原位 `(x≈-0.677, y≈±0.20)`，
  **全程 x/y 漂移 0.0mm**（用 `_toe_ik_free`，hip_z 自由保留俯卧外展 ±40°，
  不用锁 hip_z=0 的 IK——那会把脚拖走 26cm 且首帧腿角跳 45°）。
  躯干**不锁俯卧**：pitch 90°→53°、z 0.30→0.435 m（肩高 0.30→0.49 m）。
  **3 次摆动**（`HW_KEYS` 关键点序列，右→左→右，取代旧的相位连续摆动）：
  每次手相对肩大幅后撤（世界 x 后退 0.15~0.30 m），摆动相抬手 z=+0.08 m
  （再高肘会顶进髋部/腕撞髋），撑地手仍贴地。末次右手撑地 x≈-0.40，**距脚 0.281 m ≤ 0.30 m**。
  **腰部随每次摆手同步后移**：base_x 0 → -0.03 → -0.06 → -0.09 → -0.13 →
  -0.17 → -0.21 → -0.25 m，3 次摆动每次腰都退；再整体额外后移 0.06 m
  （`WAIST_BACK`，撑地手目标同步补偿以保持世界原位），腰末位 -0.31 m、重心后移约 0.27 m。
  **修正用户反馈「手走时腰太靠前、容易前倾」**：重心离支撑前沿余量从 46.8→93.8 mm。
  代价：腰后退后腿需更伸直才够到钉死的脚，脚掌几何上被拖 14.2 mm
  （膝高 IK 目标 0.13→0.16 抑制，硬性上限 20 mm）。
- **`rise`**：脚保持钉住，纯关节空间插值 Q0→平移深蹲 + 逐帧防穿地抬基座
  （不再每帧重解脚 IK，避免 ankle/hip 换支跳变）。
- **端点**全部逐元素精确对齐（误差 0.000000）。

**严格碰撞口径（踩坑，已定为硬性门槛写入根 README）**：旧版用 `mj_kinematics`
后直接读 `d.ncon`，恒为 0，是假阴性，实际大腿互穿 ~100mm、腕脚相交 ~25mm。
现必须 `mj_forward` 并枚举**非相邻 body** 的 geom 接触对。当前自检：
最低 -4.1mm、穿地 0 帧、**自接触对 0**、max|Δq| 9.50°/帧、关节余量 0.5°。
**柔顺度**：原速 486 帧时俯卧→手走首 8 帧 smootherstep 淡入消掉唯一的 9.4° 左膝跳变，
max|Δq| 9.41→4.80°/帧、max|Δ²q| 9.42→1.30°/帧²；`SPEEDUP=2` 抽帧后变为
**max|Δq| 9.50°/帧、max|Δ²q| 5.42°/帧²**（仍 <12° 判据；加速度增大是提速 2 倍的物理必然）。

**重心稳定性（新增硬性自检项）**：`check()` 用 `com_support_margin()` 逐帧计算重心投影
到「两腕 + 两脚掌内侧点」四点凸包的余量（>0=区外）。要求全程出区 0 帧（容差 15mm，
吸收脚掌胶囊半径 1cm），**手撑地相重心离边界 ≥5cm**（实测最浅 93.8mm）。
站立末段 squat_up 复用轨迹的 CoM 比脚掌中心偏后 13mm，在脚掌胶囊范围内、容差内通过。
**权衡**：用户 2026-12-11 明确选「保重心余量≥5cm」优先于「末手距脚≤30cm」，
故末手撤到 x≈-0.31、距脚约 0.37m（原 0.28m）。随后用户反馈「腰太靠前、易前倾」，
再加 `WAIST_BACK=0.06` 整体后移腰/躯干，余量 46.8→93.8mm；代价是脚掌被拖 14.2mm
（原 0.0mm，几何极限，硬上限 20mm，`check()` 已纳入判据）。
3 次摆动（右2+左1），末手距脚约 0.39m，腰后移 0.31m。
腰后移使 rise 中段右肘顶髋（-19.5mm），加右肩外展泡（-0.30rad·sin²，
起止为 0）消掉，端点仍逐元素精确。

## 为什么必须分开

- **出生姿态不同**：过渡从站立 z=1.034 起，爬行从俯卧 z=0.300 起。混在一个任务里
  策略不知道该从哪个姿态启动。
- **奖励不同**：过渡段参考 x 恒 0，但开环 `mj_step` 实测接触会把机器人推 +0.53 m；
  若对过渡段开 `xy_track`，等于惩罚"撑起身放平"这个动作本身。因此过渡任务
  **关掉 `xy_track` 与 `traj_xy_far` 终止**，只跟踪姿态/高度/朝向；爬行段两者都保留。
- **观测维度相同（134）但语义不同**：过渡段 `traj_xy_err` 没有被奖励使用，爬行段
  靠它学习推进。部署时按 checkpoint 对应的阶段拼装，不可互换。
- **增益**：两段都用训练增益 ×1；过渡任务增益 ×8 会摔倒（实测末段朝向误差 0.96）。

## 三段训练策略（用户 2026-12-11「分别设计合适的仿真训练策略」）

三段共用一套**残差跟踪**框架（观测 134 维、动作 29 维、`q_target = q_ref + clip(action)`、
50Hz、平面地形、图内已归一化），但按各自物理特点做了差异化调参。
⚠️ 三段的 checkpoint **不能互换**（观测语义与参考键组不同）。

| 维度 | armcrawl（快速爬行） | stand2prone（站→俯） | prone2stand（匍→站，2×提速） |
|---|---|---|---|
| 任务 ID | `Elf3-Armcrawl` | `Elf3-Stand2Prone` | `Elf3-Prone2Stand` |
| 参考帧 | 100 / 1.98s | 243 / 4.86s（p2s逆运动） | 243 / 4.86s |
| 出生 | 俯卧 z=0.30 | 站立 z=1.034 | 俯卧 z=0.30 |
| 残差 clip 腿/腰/臂 | 0.40 / 0.20 / **0.45** | 0.30 / 0.15 / 0.30 | 0.30 / 0.15 / **0.25** |
| traj_track σ / w | 0.35 / 1.5 | 0.40 / 2.0 | 0.35 / 2.0 |
| leg_track σ / w | 0.30 / 2.0 | 0.35 / 1.0 | 0.30 / 1.5 |
| height_track σ / w | 0.06 / 1.5 | **0.09 / 2.0** | **0.05 / 2.5** |
| up_track σ / w | 0.25 / 1.5 | **0.32 / 2.0** | **0.20 / 2.0** |
| xy_track | **开** (σ0.12/w1.0) | 关 | 关 |
| action_rate_l2 | -0.02 | -0.04 | **-0.05** |
| traj_z_far 终止 | 0.35m | 0.35m | **0.25m** |
| traj_xy_far 终止 | **开** (1.0m) | 关 | 关 |
| PPO num_steps / iter | 48 / 8000 | 32 / 4000 | **40 / 6000** |
| PPO init_std | 0.8 | 0.8 | **0.7** |

设计理由：
- **爬行**：核心是按参考节拍推进 0.40 m/s，`xy_track` + `traj_xy_far` 必开；臂 clip 0.45
  允许大幅摆臂。这是三段里推进最难、训练轮数最多的（8000）。
- **站→俯**：参考 x 恒 0，物理接触会把机体推 +0.5m，惩罚 xy 偏离等于惩罚动作本身 →
  关掉两个 xy 项；下落过程姿态/高度本就大幅变化 → σ 加宽（0.40/0.09/0.32）；
  速率惩罚 -0.04 让下落稳、不甩臂。
- **匍→站**：最易失衡（支撑从手转到脚、重心要过脚），**非对称起身**（手交替后撤），
  故不启用 symmetry 奖励；高度/朝向 σ 收紧（0.05/0.20）把"站起来"作为强目标；
  速率惩罚 -0.05 最大、init_std 0.7 最小，防开局把重心甩出四点支撑区；
  z 终止收紧到 0.25m，摔姿及时终止。提速 2 倍后轮数提到 6000。

落码位置：`train/mjlab_tasks/crab/armcrawl_env_cfg.py`（`_build_rewards` / `_build_terminations`
按 key 分支 + `armcrawl_env_cfg` 的 clip 字典）与 `rl_cfg.py`（三段独立 PPO 超参）。

## 三段串联序列（站立→俯卧→爬行→站立）

`scripts/build_armcrawl_full_sequence.py` 把三段拼成一条完整动作：

```bash
python scripts/build_armcrawl_full_sequence.py
# -> logs/armcrawl_full_sequence.npz / _report.txt / full_seq_{side,3q}.gif / full_seq_keyframes.png
```

- 结果 **591 帧 / 11.82s**：站立(x=-0.677)→俯卧(x=0, 4.86s)→爬行 0.792m→起身→站立(x=0.115)。
- 接缝：`stand2prone`（逆运动）末 = `armcrawl` 首（逐元素相同，跳变 0°）；`armcrawl` 末与
  `prone2stand` 首有 6.2° 左腿相位差，用 6 帧 blend 过渡（跳变 0.46°）；整段
  `prone2stand` 平移 +0.792m 接在爬行终点后（脚/手位对齐）。
- 自检 PASS：自碰 0、穿地 0（armcrawl 段腕 -3.5/上臂 -8mm，其余 -6mm）、
  max|Δq| 9.50°/帧、站立首尾姿态一致。S2P 与 P2S 互逆，两段水平位移抵消，
  总净位移 0.792m 即爬行段前进量。
- 该序列是**几何/可视化产物**，用于回放验证与网页 motion；训练仍是三个独立任务
  （串联后单一 checkpoint 不现实：观测语义不同、起身非对称、时长 10s 采样效率低）。

## 生成与训练

```bash
# 1) 三段几何源（logs/ 不进 git）
python scripts/armcrawl_stand2prone.py     # -> stand2prone.npz + s2p_*.gif
python scripts/armcrawl_cycle.py           # -> p2_cycle.npz（0.40 m/s 爬行）
python scripts/armcrawl_prone2stand.py     # -> prone2stand.npz + p2s_*.gif

# 2) 一次烘焙到同一张表（默认两段都写入）
python train/assets/build_armcrawl_ref.py
#   --crawl-only / --s2p-only / --p2s-only  只写单段

# 3) 安装/注册两个任务
bash train/install_task.sh

# 4) 训练：TASK 选段，互不干扰
TASK=stand2prone bash scripts/run_armcrawl_train.sh smoke
TASK=stand2prone bash scripts/run_armcrawl_train.sh train
TASK=armcrawl     bash scripts/run_armcrawl_train.sh train
TASK=prone2stand  bash scripts/run_armcrawl_train.sh train
# TASK=both 训前两段，TASK=all3 依次训三段

# 5) 导出（契约 phase 字段标注阶段）
python train/export_onnx.py --armcrawl stand2prone
python train/export_onnx.py --armcrawl prone2stand
python train/export_onnx.py --armcrawl armcrawl
```

实验目录：`logs/rsl_rl/elf3_{armcrawl,stand2prone,prone2stand}/`。

### 开环物理的局限（重要）
`prone2stand` 几何自检 PASS（不穿地/不自碰/连续），但**开环 `mj_step` 站不起来**：
增益 ×1/2/4/8/12 全失败，基座 z 最多到 0.52、末帧跌回 0.09。根因是撑起阶段
支撑要从手转到脚、重心需过脚，开环位置跟踪做不到这种动态平衡（与爬行开环
只走 30% 同类问题）。该阶段**必须靠残差 RL 闭环**，参考只提供运动骨架。

## 本机 CPU 冒烟（Windows）

本机只做调试，正式训练用 Linux 训练机。隔离环境 `.venv-win` 的跑法：

```bash
export ELF3_REPO=E:/mujoco/elf3-climb-VR ELF3_ARMCRAWL_PUSH=0 CUDA_VISIBLE_DEVICES=""
.venv-win/Scripts/python.exe -m mjlab.scripts.train Elf3-Stand2Prone \
  --env.scene.num-envs 32 --agent.max-iterations 2 --agent.logger tensorboard
```

实测 2/2 iter PASS：stand2prone mean reward 5.30，prone2stand -0.51
（爬行任务同设置 -0.38）。
