# Elf3-Crawl-Omni：OmniRetarget 爬行策略训练与参考表烘焙

本指南覆盖从 LAFAN1 crawl 动作 → OmniRetarget 重定向到 elf3 → 三段参考表 →
mjlab 残差 RL 训练 → ONNX 导出 → 本机闭环验证的完整链路。真机部署见
`docs/crawl_omni_hw_deploy.md`。

这是**完全独立**的一套任务：不改 `Elf3-Prone-*`、`Elf3-Squat-*`、手搓 `prone_crawl`、
squat ONNX、web 前端。任务 ID：

```
Elf3-Crawl-Omni-Stand2Crawl      站立 -> 趴姿（含 1 s 冻结尾）
Elf3-Crawl-Omni-Crawl            趴姿向前爬行
Elf3-Crawl-Omni-Crawl2Stand      趴姿 -> 站立
（各有一个 -Play 回放任务，共 6 个新 ID）
```

## 0. 关键事实 / 不要踩的坑

- **OmniRetarget 只造参考轨迹**，不训练策略。代码在 `amazon-far/holosoma`（Apache-2.0），
  训练仍在本仓库走 mjlab。官方 HF 数据集没有独立的 pure crawl npz，所以数据源走
  LAFAN1 crawl 自行 retarget。
- **elf3 URDF**：用户给的链接重定向到 `bxirobotics/bxi_controller_ros2`，29-DOF 文件在
  `resources/elf3_dof29/urdf/elf3.urdf`，依赖同目录 `meshes/*.STL`（29 个，整目录取）。
  其 29 个 revolute 关节顺序与本仓库 `robot_cfg.py:JOINT_NAMES` **完全一致**。
- **LAFAN 映射只用 `Spine1` 作躯干锚点**，不要加 `Hips`（官方 `("lafan","g1")` /
  `("lafan","t1")` 映射表都没有 `Hips` 键；多锚点会与交互网格约束冲突）。
- **落地 z 以 retarget 实测为准**，不要硬编码手搓 prone 的 0.10 m / 0.48 m：
  LAFAN1 crawl 是手膝爬行，躯干近水平但比蜥蜴式贴地高。
- 分支 `origin/codex/prone-residual-rl` 趟过趴姿训练的坑，但只**逐文件移植**，
  不切分支、不整包 cherry-pick。

---

## 1. Phase A — Holosoma 环境 + LAFAN1 retarget

在**独立目录**进行（不进 elf3 仓库）。设 `$HOLOSOMA=~/holosoma`：

```bash
git clone https://github.com/amazon-far/holosoma.git "$HOLOSOMA"
cd "$HOLOSOMA" && bash scripts/setup_retargeting.sh
```

> 大仓库在代理下 `git clone` 常 `early EOF`；可试
> `git -c http.postBuffer=524288000 -c http.lowSpeedTime=999999 clone --depth 1 --filter=blob:none`。
> 若仍失败，先用 GitHub contents API 单取下述两个 config 文件即可验证补丁
> （本仓库 `scripts/patch_holosoma_elf3.py` 支持 `--config-types` 指向任意目录）。

### A1 注册 elf3（只改 2 个文件）

本仓库提供**幂等补丁脚本**，按 upstream main 的真实源码锚点自动改这两处并备份 `.bak`：

```bash
cd E:/mujoco/elf3-climb-VR
python scripts/patch_holosoma_elf3.py --holosoma "$HOLOSOMA" --apply \
  --check-urdf "$HOLOSOMA/models/elf3/elf3_29dof.urdf"
```

`--check-urdf` 会校验映射用到的 15 个 link 在 URDF 中都存在——这一步抓到过
**规划初稿的错**：膝/肘 link 真实名为 `l_knee_y_link` / `l_elbow_y_link`
（带 `_y` 轴后缀），不是 `l_knee_link` / `l_elbow_link`，写错会在 retarget 时找不到 link。
不加 `--apply` 则只 dry-run。手工改动内容如下（与脚本一致）：

`src/holosoma_retargeting/holosoma_retargeting/config_types/robot.py`：
- `_ROBOT_DEFAULTS` 加 `"elf3": {"robot_dof": 29, "robot_height": 1.03, "object_name": "ground"}`
- `_foot_sticking_links()` 加 `if self.robot_type == "elf3": return ["l_ankle_x_link", "r_ankle_x_link"]`
  （爬行走 `robot_only`，foot-sticking 用 0.02 放宽；若手撑地段优化器不稳，再考虑把手端加入）

`.../config_types/data_type.py`：`JOINTS_MAPPINGS` 加 `("lafan","elf3")`，键必须精确匹配
`LAFAN_DEMO_JOINTS` 的 22 个字符串：

```
Spine1        -> torso_link        # 骨盆/躯干基准；勿加 Hips
LeftUpLeg     -> l_hip_y_link      RightUpLeg  -> r_hip_y_link
LeftLeg       -> l_knee_y_link     RightLeg    -> r_knee_y_link   # 注意 _y 后缀
LeftFoot      -> l_ankle_y_link    RightFoot   -> r_ankle_y_link
LeftToeBase   -> l_ankle_x_link    RightToeBase-> r_ankle_x_link
LeftArm       -> l_shoulder_x_link RightArm    -> r_shoulder_x_link  # 肩 roll
LeftForeArm   -> l_elbow_y_link    RightForeArm-> r_elbow_y_link   # 注意 _y 后缀
LeftHand      -> l_wrist_z_link    RightHand   -> r_wrist_z_link
```

### A2 模型文件

`models/elf3/elf3_29dof.urdf` + 整目录 `models/elf3/meshes/*.STL`。取下载链接时用
`api.github.com` contents 接口（本环境 `github.com:443` 被代理拦，raw 直连可能失败）。

MuJoCo XML 不能直接拿 `elf3.xml`（它有 31 个 hinge，含 head_z/head_y）：复制后删两行
head joint，验证 `nq=36, nv=29` → `models/elf3/elf3_29dof.xml`。

### A3 LAFAN1

```bash
cd "$HOLOSOMA/data_utils"
git clone https://github.com/ubisoft/ubisoft-laforge-animation-dataset.git
cd ubisoft-laforge-animation-dataset && git lfs pull
unzip lafan1.zip
python extract_global_positions.py --input_dir ./lafan1/lafan --output_dir ../demo_data/lafan
# 产出 positions[T,22,3] 的 .npy
```

### A4 选序列

```bash
ls "$HOLOSOMA/data_utils/demo_data/lafan" | grep -i crawl
```

LAFAN1 各 subject 有 crawl1/crawl2。同时看有无独立 stand2crawl/crawl2stand；
没有就走 A5 单条全长 retarget + 离线切片（本仓库 `build_crawl_omni_parts.py` 已实现
按 z 阈值自动切三段 + 缺段时用线性插值补 crawl2stand）。

### A5 retarget（**质量闸门**）

```bash
cd "$HOLOSOMA/src/holosoma_retargeting/holosoma_retargeting"
python examples/robot_retarget.py --data_path demo_data/lafan --task-type robot_only \
  --task-name <crawl_seq> --data_format lafan --robot elf3 --task-config.ground-range -10 10 \
  --save_dir demo_results/elf3/robot_only/lafan --retargeter.foot-sticking-tolerance 0.02 \
  --retargeter.debug --retargeter.visualize
python viser_player.py --robot_urdf models/elf3/elf3_29dof.urdf \
  --qpos_npz demo_results/elf3/robot_only/lafan/<crawl_seq>.npz
```

目视检查：躯干高度、手/膝穿地、腕链翻折。**retarget 差则后面全废**，不行就调 A1 映射
（先动 `Spine1` 与 `LeftArm/RightArm` 的 link）重跑。

### A6 50 Hz 转换 + A7 回灌

```bash
python convert_data_format_mj.py --input_file <...>.npz --output_fps 50 \
  --output_name <...>.npz --data_format lafan --object_name ground --once
```

⚠️ convert 输出**没有 `qpos` 键**（是 `joint_pos/body_pos_w/body_quat_w/...`），
`scripts/build_crawl_omni_parts.py` 已兼容原始 `qpos[T,36]` 与转换输出拼装两条路。

产物复制到 `E:/mujoco/elf3-climb-VR/logs/export/crawl_omni_source.npz`（logs 被 gitignore）。

---

## 2. Phase B — 三段参考表

### B0 共享 loader 向后兼容（已落码）

- `train/mjlab_tasks/crab/traj_ref.py`：`TrajRef` 加可选 `xy` 字段；`load_traj()` 在
  `<key>/xy` 存在时读入（squat 表无此键 → None，行为不变）。
- `train/mjlab_tasks/crab/traj_action.py`：加只读属性 `ref_base_xy`。

### B1 切三段

```bash
cd E:/mujoco/elf3-climb-VR
python scripts/build_crawl_omni_parts.py
```

- 读 `logs/export/crawl_omni_source.npz`，按 z 阈值自动切三段；段内末尾重复末帧
  50 次做 **1 s 冻结尾**。
- 段间 x 连续：打印段间差必须为 `0.000000`；否则物理瞬移。
- 输出 `logs/export/crawl_omni_{stand2crawl,crawl,crawl2stand}.npz`
  （含完整 38 维 qpos：根节点 xyz/quat + 29 关节 + 2 头关节补 0）。

### B2 烘焙参考表

```bash
python train/assets/build_crawl_omni_ref.py
```

- 逐帧断言关节名 == `JOINT_NAMES`（29 项）。
- 每段存 `<key>/{q[T,29], z[T], xy[T,2], up[T,3], pitch[T], time[T], dt, names, meta}`。
- `up = R^T·e_z`，与 `squat_mdp._up_body` 公式逐字一致，并有断言防行列混淆；
  `pitch = degrees(arctan2(-up_x, up_z))`。
- 产物 `train/assets/ref_tables/crawl_omni_ref_v1.npz`。打印每段帧数/时长/z 起止/
  x 起止/单帧最大关节跳变（>0.30 rad 报警）。

⚠️ 合成测试数据不得留在 `logs/export/`，否则会被误当真实 OmniRetarget 数据训练。

---

## 3. Phase C — 训练任务（已落码）

新增/修改文件：
- `train/mjlab_tasks/crab/crawl_omni_env_cfg.py` / `crawl_omni_mdp.py`
- `train/mjlab_tasks/crab/rl_cfg.py`（新增 `elf3_crawl_omni_ppo_runner_cfg`，只加函数）
- `train/mjlab_tasks/crab/__init__.py`（独立 try/except 注册 6 个任务）
- `train/install_task.sh`（want 加 6 个 ID；have 过滤加 `"Crawl"`）
- `scripts/run_crawl_omni_train.sh`

**关键配置**：平地；`scene.sensors=()`（避免腹部/手/脚接触误杀趴姿）；`commands={}`；
动作 `TrajTrackActionCfg`，残差 clip **腿 0.40 / 腰 0.20 / 臂 0.45** rad（臂必须放大，
趴姿靠手撑起）。

**Actor 观测 10 项共 134 维**（比 squat 的 132 维多 `traj_xy_err:2`）：

```
base_lin_vel(3)  base_ang_vel(3)  projected_gravity(3)
joint_pos(31)    joint_vel(31)    actions(29)          # 31 含 2 个被动头关节
traj_joint_err(29)  traj_height_err(1)  traj_xy_err(2)  traj_progress(2)
```

奖励：`traj_track 1.5/σ0.35`、`leg_track 2.0/σ0.30`、`height_track 1.5/σ0.06`、
`up_track 1.5/σ0.25`、`xy_track 1.0/σ0.10`、`joint_pos_limits -1`、`action_rate_l2 -0.02`、
`alive 0.5`、`is_terminated -100`。
**删掉**站姿专用项：`symmetry / base_anchor / yaw_anchor / arm_leg_contact`。

终止：**只留** `time_out`、`traj_finished(time_out=True)`、`traj_z_far(max_err=0.35)`、
`traj_xy_far(max_dist=1.0)`。**删掉** `bad_orientation(55°)`、`torso_contact`、`base_too_low`、
`drifted`——趴姿会被这几条每帧判死。`episode_length_s = duration + 0.5`（无 hold 逻辑）。

`push_robot` interval (2,4) s、velocity ±0.20/±0.20/±0.10 + roll/pitch/yaw ±0.1，
`PUSH=0` 可关。出生姿态 = 参考第 0 帧（pos=(xy0,z0)，joint_pos=q0）。

---

## 4. Phase C7 — 服务器训练（VNC 前台，不用 tmux）

```bash
cd ~/elf3 && bash train/install_task.sh      # 自检应含 6 个新 ID（共 18 个任务）
bash scripts/run_crawl_omni_train.sh smoke   # zero 策略 + 每任务 5 iter × 256 env
NUM_ENVS=1024 ITERS=6000 bash scripts/run_crawl_omni_train.sh all
```

- smoke 必须先通过，且能看到 `[crawl-omni]` 前缀的出生位姿/参考时长打印；
  没有就说明配置没生效，别开训。
- **训练日志用 `tee` 写文件，绝不接 `tail -N`**（tail 要等 EOF，训练结束前不吐行）。
  另开终端看：`tail -F ~/train_crawl_omni_<mode>.log | grep --line-buffered 'Metrics/crawl_omni_'`
- 验收：`xy_err<0.15 m`、`z_err<0.10 m`、`up 夹角<20°`、`is_terminated` 罕见。
  不达标先把 `xy_track` 1.0→0.5 或 `PUSH=0` 复训，不要直接动 clip。
- 回放：`bash scripts/run_crawl_omni_train.sh play crawl`；指定 checkpoint 用
  `CKPT=<path> bash scripts/run_crawl_omni_train.sh play crawl`。
- **评估前必须 `--freeze-command 0.17`**（沿用既有训练约定）。

---

## 5. Phase D — ONNX 导出

`train/export_onnx.py` 已加 `--crawl-omni`：

```bash
cd ~/elf3 && for m in stand2crawl crawl crawl2stand; do \
  .venv/bin/python train/export_onnx.py --crawl-omni $m; done
```

- `OBS_TERM_SIZES` 含 `traj_xy_err: 2`；metadata 12 键（7 个硬件键从
  `mods/com.bxi.squat_actions/assets/squat_down.onnx` 模板取，5 个观测键动态生成）。
- 核对：`obs[1,134]`、10 项观测、metadata 12 键齐、`verify.max_abs_err <= 1e-4`。
- 把 3 份 ONNX + `crawl_omni_ref_v1.npz` 复制到
  `.../mods/com.bxi.crawl_omni_actions/assets/`。
- 导出优先 runner 自带导出（带 metadata）；失败退 `torch.onnx.export`（不带 metadata，
  **这种情况下不要部署**）。契约 json 写在 `logs/`（gitignore）。

---

## 6. Phase E — 本机闭环验证（无 ROS）

在 `sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/` 下：

```bash
python mods/com.bxi.crawl_omni_actions/verify_policy.py          # 数值自检
python launch/verify_crawl_omni_sim.py --policy all --diag-every 25
```

`verify_policy.py`：对拍 `q_ref + scale*clip(raw)` 与直接 ORT 推理（阈值 1e-3），
检查 134 维分块、`traj_xy_err` 偏移 (130,2)、`previous_action` 是截幅前 raw、帧计数封顶。

`verify_crawl_omni_sim.py`：真正闭环（MuJoCo `<position>` 执行器 + `mj_step`），
**摔倒判据用趴姿专用**，不沿用 squat 的竖直倾角/固定 z：

```
up_err = angle(up_meas, up_ref[idx])   # up = R^T·e_z，与训练 up_track 同款约定
fall = up_err>45° or |z-z_ref|>0.30 or ||xy-xy_ref||>0.50 or 非有限 or z<0.03
```

默认 `--obs-mode deploy`（真机无 odom：`base_lin_vel / traj_height_err / traj_xy_err` 填 0）；
`--obs-mode train` 用仿真真值覆盖这三项，两者对比即回答「真机填 0 近似会不会毁掉策略」。
三段默认连续（段间保留末态，复现真机状态机切换），`--segmented` 才逐段 reset。

---

## 7. 文件清单（本任务）

**[new]**：`scripts/patch_holosoma_elf3.py`、`scripts/build_crawl_omni_parts.py`、`scripts/run_crawl_omni_train.sh`、
`train/assets/build_crawl_omni_ref.py`、`train/assets/ref_tables/crawl_omni_ref_v1.npz`、
`train/mjlab_tasks/crab/{crawl_omni_env_cfg.py, crawl_omni_mdp.py}`、
`docs/crawl_omni_rl_training.md`、`docs/crawl_omni_hw_deploy.md`、
`launch/verify_crawl_omni_sim.py`、
`mods/com.bxi.crawl_omni_actions/{mod.yaml, plugin.py, state.py, crawl_omni_residual_policy.py, verify_policy.py}`
及其 `assets/crawl_omni_{stand2crawl,crawl,crawl2stand}.onnx` + `assets/crawl_omni_ref_v1.npz`。

**[modify]（只加行）**：`train/mjlab_tasks/crab/{traj_ref.py, traj_action.py, rl_cfg.py, __init__.py}`、
`train/install_task.sh`、`train/export_onnx.py`。

**[no change / 硬性]**：`web/index.html`、`docs/squat_*.md`、`launch/verify_squat_sim.py`、
`mods/com.bxi.squat_actions/*`、全部 `Elf3-Squat-*`/`Elf3-Prone-*`、squat ONNX、手搓 prone IK 轨迹。
