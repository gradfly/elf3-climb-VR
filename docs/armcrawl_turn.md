# 匍匐「前进 / 左转 / 右转」参考轨迹与训练策略

> 日期：2026-12-11
> 目标：为匍匐模式真机遥控前进/左转/右转提供**训练侧基础**（参考轨迹 + heading 观测 + 奖励 + 任务注册）。
> ⚠️ 本文只覆盖「训练策略」层。真机 Mod（`com.bxi.armcrawl_actions`）与遥控器接线**尚未实现**，见文末。

## 1. 为什么要重训（现有策略不能转向）

调研结论（`armcrawl_env_cfg.py` / `armcrawl_ref_v1.npz`）：
- armcrawl 观测 134 维**无任何 command / heading / 转向输入**，`cfg.commands={}`；
- 参考表 `armcrawl/xy` 是固定直线（x 0→0.792，y 恒 0）；
- `up_track` 只看 up 向量，俯卧时 up 恒竖直，转 yaw 不改变 up → 策略学不到转向。

所以必须加「航向」观测 + 带航向的参考轨迹 + 对应奖励，然后重训。

## 2. 转向轨迹生成器

`scripts/armcrawl_turn.py`：把已验证的直线轨迹 `p2_cycle.npz` 做**刚体变换**成三条：

| mode | 半径 | 末航向 | 说明 |
|---|---|---|---|
| straight | ∞ | 0° | 原直线（x 0→0.792） |
| left | 2.0 m | +22.69° | 逆时针弧 |
| right | 2.0 m | -22.69° | 顺时针弧 |

做法：每帧把整机绕世界 Z 转 yaw(t)=±s/R，基座平移到半径 R 圆弧；**关节角 q[7:38] 不动**。
好处：自碰/穿地/关节限位/max|Δq| 与直线逐帧完全一致（实测 selfcol 0、穿地 0、7.98°/帧）。

产物：`logs/prone_armcrawl/turn_{mode}.npz`，含 `qpos[T,38]` / `heading[T]`（弧度）/ `dt` / `meta`。
`heading` 与四元数严格一致（见第 4 节的坑）。

**局限（如实记录）**：刚体旋转让支撑手/脚世界落点划弧（非重新 IK 钉地），转向相有轻微支撑点漂移。
这是给 RL 的运动骨架——意图（航向）由参考给，四肢差速协调由残差策略在闭环里学；
不指望开环轨迹本身物理精确。一周期只转 22.7°，真机连续按转向键即可累积大转弯。

## 3. 参考表与观测

`build_armcrawl_ref.py` 新增三组键 `armcrawl_{straight,left,right}/*`，每条带 `heading[T]` 字段
（直行/过渡表该字段填 0，老表零改动兼容）。

`traj_ref.py` 的 `TrajRef` 加可选 `heading`；`traj_action.py` 暴露 `ref_heading` 属性。

**观测维度**：转向任务 actor = **136 维**（原 134 + `heading_err` sincos 2 维）；
直行/三段过渡仍是 134 维。→ 转向 checkpoint 不能与它们互换。

新增 2 维观测：`heading_err_sincos` = [sin(Δyaw), cos(Δyaw)]，Δyaw = 机体航向 − 参考航向。

## 4. ⚠️ 关键坑：俯卧姿态的航向提取

**不能用直立 yaw 公式** `atan2(2(wz+xy), 1-2(y²+z²))`：俯卧四元数 `[.707,0,.707,0]`
时它恒返回 **180°**（实测），会让 `heading_track` 全程符号错误、策略学不到转向。

正确：俯卧时**机体 +Z 轴（头顶/前进方向）指向世界 +X**，航向取该轴水平投影：
```
yaw = atan2(2*(y*z - w*x), 2*(x*z + w*y))    # R[:,2] 的水平分量
```
已用三条 turn_*.npz 验证：与 heading 字段误差 **0.0000°**。
实现在 `armcrawl_mdp.body_yaw()`。

## 5. 奖励与终止

转向任务（key ∈ armcrawl_{straight,left,right}）在直线爬行奖励骨架上：
- **新增** `heading_track`（weight 2.0, σ=0.20rad≈11°）—— 核心，逼策略让机体朝参考弧线；
- `xy_track`（σ0.12）照常开，跟随圆弧 xy 参考；
- `traj_track/leg_track/height_track/up_track` 同直线；
- `action_rate_l2=-0.02`；`traj_xy_far` 终止开（1.0m）；`traj_z_far` 0.35m。

## 6. 任务注册与 PPO

任务 ID：`Elf3-Armcrawl-{Straight,Left,Right}`（+ `-Play`），各自独立实验目录
`logs/rsl_rl/elf3_armcrawl_{straight,left,right}/`。

PPO（`elf3_armcrawl_turn_ppo_runner_cfg`）：继承直线 armcrawl，
`init_std` 0.8→0.75（防开局乱甩破坏支撑）、`max_iterations` 8000→10000。

## 7. 训练 / 导出命令（训练机）

```bash
# 0) 参考表须含转向键（本仓库已烘焙好；换机重做则：）
python scripts/armcrawl_turn.py && python train/assets/build_armcrawl_ref.py
bash train/install_task.sh

# 1) 冒烟
TASK=turn_straight bash scripts/run_armcrawl_train.sh smoke
TASK=turn_left     bash scripts/run_armcrawl_train.sh smoke
TASK=turn_right    bash scripts/run_armcrawl_train.sh smoke

# 2) 训练（TASK=turn 一次训三条）
TASK=turn bash scripts/run_armcrawl_train.sh train
# 或单条：TASK=turn_left bash scripts/run_armcrawl_train.sh train

# 3) 导出（契约标注 turn_mode，obs 136 维）
python train/export_onnx.py --armcrawl turn_straight --checkpoint <pt>
python train/export_onnx.py --armcrawl turn_left     --checkpoint <pt>
python train/export_onnx.py --armcrawl turn_right    --checkpoint <pt>
```

## 8. 真机 Mod 适配层（已实现，待上机标定）

`sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/mods/com.bxi.armcrawl_actions/`
已建好，包含 `plugin.py / mod.yaml / state.py / armcrawl_residual_policy.py /
verify_policy.py` 与 5 份 ONNX + 参考表（s2p、p2s、turn straight/left/right）：

- 状态流转：`basic_actions/normal --(TR+x)--> armcrawl_stand2prone --(finished)-->
  armcrawl_crawl --(TR+x)--> armcrawl_prone2stand --(finished)--> normal`。
- 右摇杆 `vel_des.x` 只调「100 帧周期推进节奏」（死区停帧、满杆 20 ms/帧），
  不改 50 Hz 控制周期、不缩放 q_ref；LB/RB 边沿切换 straight/left/right ONNX，
  只在周期边界生效，换周期用 10 帧混合消除 0.108 rad 的参考首尾差。
- 通用遥控器适配器已支持组合键：
  `RemoteEventAdapter` 新增 `require_held`/`debounce_cycles`，
  `mod_loader._validate_remote_inputs` 同步放宽字段白名单并禁止 held pair 撞单键事件
  （回归脚本 `test/test_remote_event_chord.py`）。
- 离线自检：`python mods/com.bxi.armcrawl_actions/verify_policy.py` —— 5 份 ONNX
  metadata/维度/帧数/clip 对拍、坏 p2s ONNX md5 拦截、循环边界目标连续性、事件冲突全 PASS。

**仍需在真机完成（不要跳过）**：
1. `mod.yaml` 中 `armcrawl_toggle` / LB / RB 的 6 个 slot/value 目前是占位值，
   `enable: false`。先 `ros2 topic echo /motion_commands` 实测 TR+x/LB/RB/右摇杆字段，
   填完占位并检查 pair 冲突，再改 `enable: true`、重新 `colcon build`。
2. 确认 IMU 能提供绝对航向；否则在 `plugin.py` 把 `USE_IMU_HEADING=False`，
   转向退化为开环（会明显不准，只允许吊架短时验证）。
3. 无 odom 时 `base_lin_vel/traj_xy_err/traj_height_err` 填 0 属近似，
   长回合位移精度有限；首跑务必吊架 + `btn_2` 急停 + IMU 失联保护。
4. 三份 turn 是**独立 checkpoint**，切状态 = 切 ONNX，不是单一条件化策略。

### 部署命令（本机无法直连真机时照此执行）

```bash
PKG=sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3
ROBOT=<真机 user@host>
scp -r $PKG/mods/com.bxi.armcrawl_actions $ROBOT:/opt/bxi/bxi_rl_controller_ros2_example/mods/
scp $PKG/bxi_example_py_elf3/framework/runtime/state_machine.py \
    $PKG/bxi_example_py_elf3/framework/runtime/mod_loader.py \
    $ROBOT:/opt/bxi/bxi_rl_controller_ros2_example/bxi_example_py_elf3/framework/runtime/
# 真机上
cd /opt/bxi/bxi_rl_controller_ros2_example
colcon build --packages-select bxi_example_py_elf3 && source install/setup.bash
ros2 topic echo /motion_commands       # 标定 TR/x/LB/RB 后修改 mod.yaml，enable: true
python3 launch/example_launch_demo_hw.py
```

## 9. 自检记录

- 三条轨迹：自碰 0、穿地 0、max|Δq| 7.98°/帧、heading 单调、首 yaw=0 —— PASS。
- heading 字段 vs 四元数提取：误差 0.0000°（numpy + torch 双验）。
- 全部改动文件 Python/shell 语法检查 PASS。
- 本机无 mjlab（在训练机），未做配置构建冒烟；语法与逻辑已核对。

Mod 适配层（2026-12-14）自检：
- `python mods/com.bxi.armcrawl_actions/verify_policy.py`：5 份 ONNX obs 134/136、
  帧数 243/486/100、clip 字典、对拍误差 <1e-3、坏 p2s md5 拦截、事件冲突、循环边界
  max|Δq_target| 0.020~0.065 rad —— 全 PASS。
- `PYTHONPATH=. python test/test_remote_event_chord.py`：旧单键行为不变 + 组合键
  debounce/held 判定 + held pair 冲突拒绝 —— 4/4 PASS。
- 真机 SSH（`ssh elf3`，223.109.239.30:20628）当前 connection refused，未能实际部署；
  `mod.yaml` 保持 `enable: false`，待现场标定后启用。
