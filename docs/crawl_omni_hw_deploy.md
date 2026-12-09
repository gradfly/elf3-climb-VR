# 三份 OmniRetarget 爬行 ONNX 真机操作指南（SOP）

适用范围：把 `com.bxi.crawl_omni_actions` Mod 的三份自训爬行 ONNX
（`crawl_omni_stand2crawl.onnx` / `crawl_omni_crawl.onnx` / `crawl_omni_crawl2stand.onnx`）
接入 bxi_controller_ros2，在 ELF3 真机上完成「站 → 趴 → 爬 → 站」全过程。
训练/导出见 `docs/crawl_omni_rl_training.md`。

前提：真机已装好 ROS2 环境（`/opt/bxi/bxi_ros2_pkg`、`hardware_elf3`、遥控器、
`/opt/bxi/robot_config.yaml` 均可用），**不用重跑**上游 `script/README.md` 的
`usr_pro.sh` 整包部署（udev / IMU / 自启服务已就位）。

> ⚠️ **首次必须上吊架**，周围 1 m 清空。三段全程只有 btn_2 零力矩急停保障，
> 爬行中不允许手扶救姿（会污染数据且不安全）。

---

## 0. 状态机与按键速览

```
normal（走路） ──btn_10=7──> stand2crawl ──完成自动──> crawl ──完成自动──> crawl2stand ──完成自动──> normal（走路）
                                  │                     │                      │
                                  └──────── btn_2 / IMU 失联 ────────┴──────────────┘
                                                       ↓
                                              zero_torque（零力矩）
```

- `btn_10=7` 是唯一入口事件（避开 squat 3/4、applause 5、hello 6、lie_down 8）。
- 三段**自动流转**（`state.py` 里 `finish_state` 代码驱动），不写成 `mod.yaml` route——
  route 不支持「动作完成」事件；每段末尾 1 s 冻结尾已烘焙进参考表，`end_frame_trim=0`。
- **btn_2 零力矩可从任一态强制打断**（mod.yaml routes）；IMU 失联由 daemon `force=True`
  直接切状态，绕过 routes。
- 末段切回 `com.bxi.basic_actions/normal`（**走路**，不是 normal_run）：
  `model_normal.onnx` 其实属于 2 m/s 奔跑，爬行完直接奔跑有安全风险。
- `mod.yaml` 的 `confirm: true` 只是 UI 元数据，遥控按键触发不需要二次确认。

---

## 1. 部署到真机

### 1.1 同步代码（二选一）

真机工程目录通常是 `/opt/bxi/bxi_rl_controller_ros2_example`，可用
`ros2 pkg prefix bxi_example_py_elf3` 定位。

方式 A — git（真机工程是本仓库 clone 时）：

```bash
cd /opt/bxi/bxi_rl_controller_ros2_example
git pull
```

方式 B — scp（只拷新 Mod）：

```bash
# 在开发机执行
scp -r sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/mods/com.bxi.crawl_omni_actions \
  user@robot:/opt/bxi/bxi_rl_controller_ros2_example/src/bxi_example_py_elf3/mods/
```

### 1.2 编译

```bash
source /opt/bxi/bxi_ros2_pkg/setup.bash
cd /opt/bxi/bxi_rl_controller_ros2_example
colcon build --packages-select bxi_example_py_elf3
source ./install/setup.bash
```

三份 ONNX 用 `ModelSpec.portable_onnx()` 自动回退 to onnxruntime，**无需转 RKNN**。

验收：`install/bxi_example_py_elf3/share/bxi_example_py_elf3/mods/com.bxi.crawl_omni_actions/assets/`
下应有 3 份 `crawl_omni_*.onnx` + `crawl_omni_ref_v1.npz`。

### 1.3 自检（真机有 Python 依赖时）

```bash
python src/bxi_example_py_elf3/mods/com.bxi.crawl_omni_actions/verify_policy.py
```

应输出三份 ONNX 加载成功、obs 134 维（`traj_xy_err` 偏移 130:132）、各段帧数与参考表
一致、后处理与直接 ORT 推理逐帧一致（`<1e-3`）、`previous_action` 是截幅前 raw。
需 `onnxruntime`、`pyyaml`。

---

## 2. 首跑增益与安全

真机框架**没有**全局 `kp_scale`；增益靠适配层的 `gain_scale`（构造参数，默认 1.0，
kp/kd 统一乘这个系数）。

**首跑必须 `gain_scale=1.0`（训练原值），不要降到 0.3**：策略是在训练 kp 下学的爬行，
偏离训练增益 = 分布外，且趴姿靠手撑起、降增益支撑更软更易塌。0.3 只可用于离线
`--gain-scale 0.3` 保守检查。

安全靠三件事保证，**不靠降增益**：
1. 吊架承重（首次全程）；
2. btn_2 零力矩急停可从任一态打断；
3. 命令丢失 >100 ms 自动失能；每段看门狗超时
   `elapsed > frames*0.02 + 2 s` 尚未完成 → `zero_torque(force=True)`。

---

## 3. 真机观测缺口（首跑已知近似）

三路观测在真机无 odom / 无基座高度估计时先填 0（适配层 `crawl_omni_residual_policy.py`
已实现），与训练噪声同量级：

| 观测项 | 维数 | 真机来源 | 处理 |
|---|---|---|---|
| `base_lin_vel` | 3 | 无 odom | 填 0 |
| `traj_height_err` | 1 | 无基座高度 | 填 0（**勿填 `-z_ref`**，会 OOD；蹲起已踩坑） |
| `traj_xy_err` | 2 | 无 odom | 填 0（训练噪声 ±0.01） |

`projected_gravity` / `base_ang_vel` 来自 IMU，`joint_pos/vel` 来自编码器（29 关节 +
2 被动头关节补 0），`actions` 回填上一步**截幅前 raw**，其余按 metadata 顺序拼。

若实机长回合漂移 > 0.5 m：优先补 odom 或降速重训，**不要直接改适配层填值**。
本机可用 `verify_crawl_omni_sim.py --obs-mode deploy|train` 对比两种观测模式的差距。

---

## 4. 真机首跑流程

1. 上吊架，周围 1 m 清空，确认 btn_2 与 IMU 急停可用。
2. 启动控制器，先让机器人进 `normal`（走路）态站稳 >2 s——**两阶段复位**：
   不要从任意姿态瞬移到参考首帧；`soft_switch` 进 stand2crawl 首帧。
3. 按 `btn_10=7` 进入 stand2crawl。观察：
   - 站立→撑地→趴姿是否平顺，手/膝有无穿地；
   - 关节目标跳变（>0.5 rad 会触发看门狗保护路径之外的风险）。
4. 自动进入 crawl：观察前进里程与参考一致性（参考段里程以实测参考表为准，
   不是手搓 prone 的 0.48 m）；up 相对参考夹角应 <25°。
5. 自动进入 crawl2stand → 回走路 normal。全程手不离 btn_2。
6. 收机：若任一态卡住（看门狗触发 zero_torque），先断电查日志再重试，
   不要连续按 btn_10=7 重入。

---

## 5. 出问题怎么定位

- **切态后瞬移/猛甩**：初始姿态没对齐参考首帧。检查 `build_crawl_omni_parts.py`
  输出的段首 qpos 与参考表 `<mode>/q[0]` 是否一致（四元数符号会被 `q_ref+z` 构造破坏）。
- **up 夹角持续增大 / 塌腰**：retarget 质量或 clip 不够。臂 clip 0.45 是趴姿靠手撑起的
  关键，别改小；回看 viser 验收截图。
- **长回合水平漂移**：真机无 odom，见 §3；先比对
  `verify_crawl_omni_sim.py --obs-mode train` 是否成立。
- **看门狗频繁触发 zero_torque**：`frames*0.02+2 s` 超时说明参考没推进（`policy.finished()`
  恒 False），检查 20 ms 帧计数与 ONNX 帧数是否匹配参考表。
- **ONNX 加载报 `joint_names` 错 / ORT 维度错**：metadata 12 键缺项，多半是
  `torch.onnx.export` 兜底导出（无 metadata）被误部署，重新用 runner 导出。

---

## 6. 与其他动作的关系

- 本 Mod 与 `com.bxi.squat_actions` 完全独立；squat 的 btn_10=3/4 入口不受影响。
- `btn_10` value 7 未被厂家 applause(5)/hello(6)/lie_down(8) 占用。
- 切回走路用 `com.bxi.basic_actions/normal`（AMP 走路），不是 `normal_run`。
- 本 Mod 的三段**不是**手搓 `prone_crawl` 轨迹，也不复用 `Elf3-Prone-*` checkpoint。
