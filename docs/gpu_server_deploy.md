# GPU 云服务器部署与换机手册

> 面向「换一台 GPU 云主机继续跑螃蟹步 RL 训练」这一场景，把依赖要求、机器选型、
> 部署步骤、验收标准、常见报错和换机检查清单集中在一处。
> 训练任务本身的设计见 `docs/crab_rl_training.md`，训练代码用法见 `train/README.md`。

---

## 0. 先记住一句话

这套环境**只有 PyTorch 一条依赖链**，唯一的版本冲突点是
「驱动的 CUDA 版本」与「torch wheel 的 CUDA 版本」谁高谁低。
其余框架（TensorFlow / PaddlePaddle / TensorRT / tritonserver）**一个都不需要**。

---

## 1. 依赖清单

### 1.1 必须装

| 组件 | 版本要求 | 说明 |
|---|---|---|
| NVIDIA 驱动 | **≥ R580（CUDA 13.0）**，2026-12 起是硬要求 | 决定能装哪个 cuXXX 的 torch。**warp 1.20（mujoco-warp 依赖）要求驱动 CUDA ≥ 13.0**；mjlab(main) 要求 torch ≥ 2.7、tensordict 0.14 需要 torch ≥ 2.9（最低只有 cu126 构建，需驱动 ≥ 12.6）。驱动 12.4/12.5 已跑不动本仓库训练，见 §2.2 与 §8.3 |
| Ubuntu | 22.04 LTS | 24.04 也可，但 EGL 相关包名略有差异 |
| Python | **3.11**（严格） | 3.10 缺 wheel，3.13 对 mujoco-warp 支持不全 |
| uv | 最新 | 建 venv 与装包，比 pip 快很多 |
| PyTorch | 2.x + 对应 cuXXX 构建 | 由 `bootstrap_gpu.sh` 按驱动自动选 |
| mujoco / mujoco-warp | 跟随 mjlab 解析 | 不要手钉版本 |
| mjlab | **GitHub main 分支** | PyPI 版没有 `mjlab.tasks.registry`，`install_task.sh` 会直接失败 |
| rsl_rl / onnx / onnxruntime | 由 mjlab 与 `export_onnx.py` 带入 | 导出与回放用 |
| 系统库 | `libegl1 libgl1 libglib2.0-0 libgomp1` | 缺了 `MUJOCO_GL=egl` 离屏渲染直接崩 |

### 1.2 绝对不要装

| 组件 | 结论 | 原因 |
|---|---|---|
| TensorFlow | 不装 | 仓库零引用；它会拽自己的 cuDNN 版本，和 mujoco-warp 抢 |
| PaddlePaddle | 不装 | 仓库零引用；对 numpy 版本极敏感，容易把 mujoco 连带降级 |
| tritonserver | 不装 | 推理链路是 onnxruntime（`crab_replay.py`），不需要推理服务端 |
| TensorRT | 不装（可选） | 只有真机低延迟部署才值得做，训练/回放阶段没有任何收益 |

> 易混点：pip 里的 `triton` 不是 `tritonserver`。前者是 torch 的间接依赖
> （`torch.compile` 用），装 torch 时自动带上，不用管也不用单独指定版本。

---

## 2. 版本矩阵

### 2.1 唯一的硬规则

```
torch.version.cuda  ≤  驱动支持的 CUDA 版本
```

反了就是 `torch.cuda.is_available() == False`，而且报错信息不会告诉你原因。
历史上踩过一次：服务器驱动只到 CUDA 12.4，但依赖把 torch 顶到了 cu130，
训练脚本启动即失败。

**2026-12-07 实测补充的「下限规则」**（只满足上面那条还不够）：

```
驱动支持的 CUDA  ≥  13.0   ← warp 1.20（mujoco-warp 依赖）的硬要求
驱动支持的 CUDA  ≥  12.6   ← torch ≥ 2.9 的最低构建是 cu126
                             （tensordict 0.14 需要 torch 2.9 才有的
                               is_structseq_instance；cu124 索引停在 2.6.0）
```

驱动 12.4 / 12.5（R550 系）两条都过不去 → **必须升级到 R580+**。

### 2.2 选型对照

| 驱动 CUDA | 装哪个 torch | bootstrap / 结论 |
|---|---|---|
| ≥ 13.0 | cu130 | 自动，**唯一推荐档** |
| 12.8 – 12.9 | cu128 | torch 能装，但 warp 1.20 拒绝（要 ≥13.0）→ 升驱动 |
| 12.6 – 12.7 | cu126 | 同上 → 升驱动 |
| 12.4 – 12.5 | ✘ 无解 | cu124 索引 torch 停更 2.6.0（< mjlab 要求的 2.7 / tensordict 需要的 2.9）；bootstrap 直接报错要求升驱动 |
| < 12.4 | ✘ 无解 | 先升级驱动 |

`bootstrap_gpu.sh` 会读 `nvidia-smi` 里的 `CUDA Version:` 自动落到上表某一档；
也可以强制指定：`TORCH_CU=cu126 bash scripts/bootstrap_gpu.sh`。
torch 源也可覆盖（download.pytorch.org 不通时）：
`TORCH_INDEX=https://mirrors.aliyun.com/pypi/simple/ bash scripts/bootstrap_gpu.sh`
（此时装的是 PyPI 版 torch 默认 CUDA 构建，`TORCH_CU` 不再起作用）。

### 2.3 安装顺序（这条比版本号更重要）

```
系统库 → uv + Python 3.11 → mujoco / mujoco-warp / mjlab → torch（最后，--force-reinstall）
```

**torch 必须最后装并强制重装**。如果先装 torch，随后装 mjlab / mujoco-warp 时，
它们的依赖声明会把 torch 升级成更高 CUDA 的构建，`cuda_available` 就废了。
`bootstrap_gpu.sh` 已经按这个顺序写好，不要自己拆开逐条装。

---

## 3. 机器选型

| GPU | 显存 | 建议 `num_envs` | 备注 |
|---|---|---|---|
| RTX 4090 | 24 G | 4096 | 性价比首选；4096 env 约占 20 G |
| RTX 3090 | 24 G | 3072 | 算力略低，先按 3072 |
| L40S | 48 G | 8192 | 显存充裕，适合一次跑满课程 |
| A100 80G | 80 G | 12288–16384 | 大 batch 更稳，单价高 |

其他配置：

| 项 | 建议 | 原因 |
|---|---|---|
| CPU | **≥ 16 核** | 地形生成与 env reset 在主进程，常是真实瓶颈 |
| 内存 | ≥ 64 G | 4096 env 的地形缓存在内存里 |
| 系统盘 | ≥ 100 G | 依赖 + checkpoint |
| 数据盘 | 有则更好 | `logs/` 软链过去，回收实例不丢进度 |
| 计费 | 按量优先 | 竞价实例被回收会丢课程进度（见 §6.3） |

---

## 4. 部署步骤

### 4.0 一键（推荐）

新机器上只有两条命令：

```bash
git clone https://github.com/gradfly/elf3-climb-VR.git ~/elf3
cd ~/elf3 && bash scripts/deploy_gpu.sh
```

`deploy_gpu.sh` 把下面的 §4.1–§4.5 和 §5 三层冒烟串成一串，并且**每一步都带断言**
（不合规就停在那一步，不会带着半坏的环境往下跑）：

| 步骤 | 做的事 | 不过就停的判据 |
|---|---|---|
| [0/6] 体检 | GPU / 驱动 CUDA / 显存 / 磁盘 / CPU | 无 `nvidia-smi`、驱动 CUDA < 12.4 |
| [1/6] 环境 | `bootstrap_gpu.sh`：系统库 → uv → py3.11 → mujoco 生态 → torch 最后装 | 没生成 `.venv/bin/python` |
| [2/6] 校验 | `mjlab.tasks.registry` 可导入、`torch.cuda.is_available()` | 装成 PyPI 版 mjlab / torch 的 cuXXX 高于驱动 |
| [3/6] 资产 | `make_robot_xml.py` + 复核 nq/nv/nu 与 geom group | `nq≠38`、group 0 非空（height_scan 会打到自己） |
| [4/6] 注册 | `install_task.sh` | 4 个 `Elf3-Crab-*` 任务没齐 |
| [5/6] 冒烟 | `play --agent zero/random` + 256 env × 5 iter | 小规模训练非 0 退出 |

常用开关：

```bash
bash scripts/deploy_gpu.sh --no-smoke        # 跳过冒烟，先要环境
bash scripts/deploy_gpu.sh --force           # 删掉 .venv 重装（换过 GPU / torch 装错时）
bash scripts/deploy_gpu.sh --num-envs 2048   # 只改末尾建议的训练命令（默认按显存推）
```

跑完会直接打印正式训练 / 续训 / 导出 ONNX 的三条命令。
重复执行是幂等的：`.venv` 已就绪就跳过 bootstrap，`logs/` 里的历史 run 不动。

> 没 GPU 的机器（只想跑脚本步态回放）不要用这个脚本，那是 `run_crab.sh` 的活。
> 下面 §4.1–§4.5 是手动版，脚本卡住时按这些步骤逐条排查。

### 4.1 验驱动

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```

`driver_version` 对应的 CUDA 版本低于 12.4 就别往下走了，先换镜像或升驱动。

### 4.2 系统依赖

```bash
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  libegl1 libgl1 libglib2.0-0 libgomp1 libglu1-mesa-dev \
  ca-certificates curl git build-essential
```

`bootstrap_gpu.sh` 里也会装一遍，这里先装是为了后续 `git clone` 不被缺包卡住。

### 4.3 取代码

```bash
git clone https://github.com/gradfly/elf3-climb-VR.git ~/elf3
cd ~/elf3
```

服务器到 `github.com:443` 若被拦（国内机房常见），用镜像前缀或本地打包上传：

```bash
# 方式 A：镜像
git clone https://ghproxy.net/https://github.com/gradfly/elf3-climb-VR.git ~/elf3
# 方式 B：本地打包（在本机仓库根）
tar czf elf3.tar.gz --exclude=.git --exclude=.workbuddy --exclude=node_modules .
scp elf3.tar.gz user@<IP>:~/ && ssh user@<IP> 'mkdir -p ~/elf3 && tar xzf ~/elf3.tar.gz -C ~/elf3'
```

### 4.4 一键建环境

```bash
cd ~/elf3
bash scripts/bootstrap_gpu.sh
source .venv/bin/activate
```

脚本依次做六件事：系统库 → 装 uv → Python 3.11 venv → mujoco/mujoco-warp/mjlab
→ torch（按驱动选 cuXXX，`--force-reinstall`）→ 校验 EGL 离屏渲染与 `torch.cuda`。
末尾会把 `MUJOCO_GL=egl` 写进 `.venv/bin/activate.d/`，之后激活即生效。

**期望输出**（这三行，缺一不可）：

```
    mjlab.tasks.registry OK
EGL 离屏渲染 OK，帧尺寸 (64, 64, 3)
torch 2.x.x+cuXXX | torch.version.cuda 12.x
GPU: NVIDIA GeForce RTX 4090
```

`mjlab.tasks.registry OK` 是新加的一道闸：bootstrap 现在从 GitHub main 装 mjlab，
装完立刻验证这个模块在。缺了就说明装成了 PyPI 旧版，直接停在这里，
而不是等到 `install_task.sh` 才炸。

### 4.5 生成资产 + 注册任务

```bash
python train/assets/make_robot_xml.py   # 期望：nq=38 nv=37 nu=0，plane geom = 0
bash train/install_task.sh              # 期望：已注册 4 个 Elf3-Crab-* 任务
```

`install_task.sh` 会把仓库的 `train/mjlab_tasks/crab/` **软链接**到 mjlab 的 `tasks/crab/`
（mjlab 只自动导入自己 `tasks/` 下的子包），所以 `git pull` 后立刻生效，不必重跑；
文件系统不支持软链接时用 `--copy`，那就每次 pull 后都要重跑。

### 4.6 确认残差参考表

`train/assets/ref_tables/crab_ref_v1.npz`（约 241 KB，56 组 rise × tread）**已随仓库提供**，
clone 下来即可用。确认一下它在：

```bash
ls -l train/assets/ref_tables/crab_ref_v1.npz   # 期望约 241 KB
```

只有在「改了几何参数域、要按新范围重建」或「文件缺失」时才需要重算（纯 CPU，约 90 s）：

```bash
python train/assets/build_ref_tables.py
```

自检会验证 IK 误差、帧间二阶差（不是一阶——抬腿快是正常钟形加速）、`dy_cycle ≈ tread`、
限位余量，任一不过会直接报错。文件缺失时跑 `Elf3-Crab-Residual`，会在 reset 时报找不到参考表。

兜底踏面（测不到台阶边时用的值）按 env 所在地形列取，映射靠
`terrain_cfg.column_treads()` + `env_origins`/`terrain_origins` 反查。**启动时检查这一行**：

```
[residual] 列兜底 tread 已启用：列->踏面 {0: 0.4, 1: 0.4, 2: 0.3, 3: 0.24}，各列 env 数 [...]
```

- 看到它 = 映射生效，40 个地形档位的参考步幅全部对齐。
- 看到 `[residual][warn] ... 兜底 tread 保持全局 0.30` = 这个 mjlab 版本拿不到列信息。
  训练仍能正常跑，只是近平地档位的步幅会差 25%（原因与修法见 `train/README.md` 9.1.1）。
- 列号与实测踏面是否一致，用 `diagnose_policy.py --dump-scan-all` 核对一次。

---

## 5. 首次验收：三层冒烟

**不要跳过任何一层**，尤其不要一上来就 4096 env——出错时你分不清是环境问题还是规模问题。

```bash
# 第 1 层：能建环境、能跑 1–2 s 不报错（摔倒是正常的，PD 无平衡能力）
play Elf3-Crab-Residual-Play --agent zero

# 第 2 层：随机动作，验 MDP 各模块（观测/奖励/终止）不炸
play Elf3-Crab-Residual-Play --agent random

# 第 3 层：小规模训练 5 轮，验 reward 曲线有值、显存够
train Elf3-Crab-Residual --env.scene.num-envs 256 --agent.max-iterations 5
```

第 3 层通过后，先看三条曲线再放大：

- `Episode_Reward/ref_tracking` 有值且在动（不是恒 0）
- `Episode_Reward/forward_progress_y` ≥ 0
- `Curriculum/terrain_levels/mean` 从 0 开始

---

## 6. 训练运行规范

### 6.1 正式训练

```bash
source .venv/bin/activate
WANDB_MODE=disabled PYTHONUNBUFFERED=1 train Elf3-Crab-Residual \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 \
  --log-root logs/rsl_rl \
  2>&1 | tee ~/train.log
```

- **用 VNC 连服务器，不需要 `tmux new -s crab`**。VNC 会话本身持久，断开重连
  后进程还在；只有改用 SSH 才需要 tmux 兜底（防 SIGHUP）。
- 先用 2048 跑 50 轮确认显存余量，再上 4096。
- `WANDB_MODE=disabled` 在没有 wandb 账号时必加，否则启动即卡在登录。
- `PYTHONUNBUFFERED=1`：否则管道模式下 Python 会块缓冲，日志滞后好几分钟。

### 6.2 轮数的真实语义（最容易误判的一条）

| 你以为 | 实际 |
|---|---|
| `--agent.max-iterations 3000` 是总轮数 | 是**本次运行再跑多少轮** |
| 从 800 轮续训到 3000 | 会再跑 3000 轮，不是跑到 3000 |
| checkpoint 编号是全局累计 | 是 `model_<本次轮数>.pt` |

### 6.3 续训会重置课程

速度课程和地形等级在 resume 时回到起点（速度 0.05–0.12、地形等级 0）。
所以**尽量一次跑够**（VNC 会话跨断线保留，直接前台跑就行），不要切成多次续训
——每次都要重新爬课程，等于白跑几百轮。

### 6.4 checkpoint 与产物

- 每 50 iter 落盘一次，在 `logs/rsl_rl/elf3_crab/<时间戳>/`。
- 竞价实例：把 `logs/` 软链到数据盘，并挂一个定时回传（见 §9）。

---

## 7. 报错速查

| 报错 | 原因 | 处理 |
|---|---|---|
| 装 torch 时 `pypi.nvidia.com` / `.cn` 重试超时 | 服务器残留 NVIDIA extra-index（pip.conf / uv.toml / 环境变量）抢走 `nvidia-cublas-cu12` 的解析（uv 索引优先级与 pip 不同；本仓库与 mjlab 都不声明该源） | 删掉指向 `pypi.nvidia.*` 的 extra-index 行，或 `unset UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS` 后重跑（§8.3 #1） |
| `ImportError: cannot import name 'is_structseq_instance' from 'torch.utils._pytree'`（rsl_rl→tensordict 长堆栈） | torch 版本太旧（cu124 索引停在 2.6.0），tensordict 0.14 需要 torch ≥ 2.9 | `uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 --force-reinstall torch`（**必须带 `--python`**，否则容易装错环境）；`run_squat_train.sh` 已加前置检查直接拦（§8.3 #2） |
| `ModuleNotFoundError: No module named 'mjlab.tasks.crab'` | crab 任务包是软链接挂在 `site-packages/mjlab/tasks/crab`，mjlab 被重装后链接丢失 | `bash train/install_task.sh`（缺 `elf3_robot_only.xml` 时先 `.venv/bin/python train/assets/make_robot_xml.py`）；bootstrap 已改为装完自动重挂（§8.3 #3） |
| 训练启动 `ValueError: Invalid device identifier: cuda:0` / `insufficient CUDA driver version` | warp 1.20 要求驱动 CUDA ≥ 13.0，机器驱动更低（Warp 只列 cpu） | 升级 NVIDIA 驱动到 R580+；`deploy_gpu.sh` 体检已提前拦（<13.0 直接 die）（§8.3 #4） |
| `torch.cuda.is_available() == False` | torch 的 CUDA 版本高于驱动 | 按 §2.2 重装匹配的 cuXXX，`--force-reinstall` |
| `ModuleNotFoundError: mjlab.tasks.registry` | 装的是 PyPI 版 mjlab | `git clone https://ghproxy.net/https://github.com/mujocolab/mjlab.git /tmp/mjlab && uv pip install /tmp/mjlab`（`bootstrap_gpu.sh` 已自动按 main 装并校验） |
| `ImportError: libEGL.so.1` | 缺系统库 | `apt install libegl1 libgl1` |
| `注册失败：没有找到 Crab 任务` | 没跑 `install_task.sh`，或改完代码没重跑 | `bash train/install_task.sh` |
| 找不到 `crab_ref_v1.npz` | 参考表没生成 | `python train/assets/build_ref_tables.py` |
| `KeyError: 'robot/imu_ang_vel'` | 该 mjlab 版本不自动建 IMU 传感器 | 改用 `mdp.base_ang_vel` / `mdp.base_lin_vel` |
| `invalid scale` / `actuator_names` 不匹配 | `ACTION_SCALE_MAP` 的键与执行器名不一致 | 把 `actuator_names=(".*",)` 改成具体关节名元组 |
| `solver iterations limit reached` 刷屏 | mujoco-warp 用 float32，`tolerance=1e-8` 永远不成立 | 已修为 `iterations=20`、`tolerance=1e-6`；旧代码自行改 |

---

## 8. 新服务器训练 squat / hold（2026-12-07 实测）

> 目标：在新 GPU 服务器上从零搭环境并重训 `Elf3-Squat-Hold`（obs 126 维真机对齐
> + 外力触碰扰动）。crab 任务共用同一套环境，本节只讲 squat / hold 的流程与坑。
> hold 重训设计见 `docs/squat_hold_retrain.md`，真机部署见 `docs/squat_hw_deploy.md`。

### 8.1 环境硬要求（先查这一条，不满足别开始）

| 项 | 要求 | 不满足的后果 |
|---|---|---|
| 驱动 CUDA | **≥ 13.0**（NVIDIA R580+） | warp 1.20 只认 cpu → `Invalid device identifier: cuda:0` |
| Python | 3.11 | mjlab / warp 对 3.13 支持不全 |
| 磁盘 | ≥ 40 GB | 依赖 + checkpoint 放不下 |
| 网络 | 能访问 github.com | mjlab 必须装 GitHub main（PyPI 版无 `tasks.registry`） |

查驱动：`nvidia-smi | grep "CUDA Version"`。驱动 12.4/12.5（R550）实测跑不起来：
torch ≥ 2.9 最低只有 cu126 构建（需 ≥ 12.6），warp 1.20 还要 ≥ 13.0 —— 只能升驱动
（`sudo apt install -y nvidia-driver-580 && sudo reboot`；**云主机请在控制台换带新驱动
的镜像**，别在系统里直接 apt 装驱动以免失联）。

### 8.2 完整步骤

```bash
# 1. 克隆（确认拿到含 hold 重训配置的提交）
git clone https://github.com/gradfly/elf3-climb-VR ~/elf3 && cd ~/elf3
git log --oneline -5          # 应能看到 hold 重训配置 / bootstrap 相关提交

# 2. 一键部署：体检 → venv(py3.11 + torch + mjlab main) → 资产 → 任务注册 → crab 冒烟
bash scripts/deploy_gpu.sh
#    驱动 < 13.0 会在体检阶段就被拦下（2026-12-07 起）；参考表 squat_ref_v1.npz
#    与 crab_ref_v1.npz 都随仓库提供，无需重建

# 3. 蹲起任务冒烟，确认 hold 重训配置生效（没有这几行别开训）
bash scripts/run_squat_train.sh smoke
#    [hold] squat（极限蹲保持）：40.0 s/回合，参考冻结在 down 第 123/123 帧
#    [hold] actor 观测 126 维（base_ang_vel+projected_gravity+joint_pos+joint_vel+actions+traj_joint_err）
#    [hold] 扰动事件：push_robot+touch_robot

# 4. 正式训练（40 s 回合）
HOLD_EPISODE=40 bash scripts/run_squat_train.sh hold-squat
#    NUM_ENVS 默认 1024、ITERS 默认 6000，可按显存调
#    若刷屏 CUDA error 34 / stub library 后崩在 cuda:0：不是驱动太旧，先查
#    LD_LIBRARY_PATH 是否带了 /usr/local/cuda/.../stubs（见 §8.3 #5）
#    日志实时 tee 到 ~/train_squat_hold_squat.log；tee 后面绝不能再接 tail -N
#    另开终端看逐轮指标：
#    tail -F ~/train_squat_hold_squat.log | grep --line-buffered -E \
#      'Learning iteration|Mean reward|Mean episode length|Metrics/'

# 5. 训练中检查（20 s+ 是否稳在参考蹲姿：tilt ~18.5° 不漂、z > 0.48）
bash scripts/run_squat_train.sh play hold-squat
bash scripts/run_squat_train.sh video hold-squat      # 导出 mp4 离线看
#    看曲线别用裸 tensorboard（未激活 venv 会 command not found）：
#      .venv/bin/tensorboard --host 0.0.0.0 --port 6006 --logdir logs/rsl_rl
#      若提示无此命令：uv pip install --python .venv/bin/python tensorboard
#      本地看：ssh -L 6006:127.0.0.1:6006 <user>@<server> -p <port>，浏览器开 localhost:6006

# 6. 导出 ONNX（自动找最新 checkpoint）
.venv/bin/python train/export_onnx.py --squat hold-squat
#    产物 logs/export/squat_hold_squat.onnx + 同名契约 json
#    核对：obs_dim=126；metadata observation_names 为 6 项
#      base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,traj_joint_err

# 7. 拉回本地（在本地执行，不在服务器）
SERVER=user@<IP> bash scripts/sync_back.sh
cp logs/export/squat_hold_squat.onnx \
   sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/mods/com.bxi.squat_actions/assets/squat_hold.onnx

# 8. 本地验收（Windows）
python mods/com.bxi.squat_actions/verify_policy.py               # 应识别 hold obs_dim=126
python launch/verify_squat_sim.py --policy hold --diag-every 30  # 60 s 长保持
python launch/verify_squat_sim.py --obs-mode train               # 全链 down→hold→up
#    通过后 plugin.py 的 hold_mode 切回 "onnx" → colcon build → 真机吊架首验
```

### 8.3 本轮实测踩坑（按出现顺序）

| # | 现象 | 根因 | 处理 |
|---|---|---|---|
| 1 | 装 torch 时 `pypi.nvidia.com` / `.cn` 5 次重试超时（127.9 s） | 服务器**残留 NVIDIA extra-index**（pip.conf / uv.toml / 环境变量）抢走 `nvidia-cublas-cu12` 的解析；uv 的索引优先级与 pip 不同，本仓库与 mjlab/mujoco-warp 都不声明该源 | 找出来源（`env \| grep -iE 'pip_\|uv_'`、`cat ~/.config/pip/pip.conf /etc/pip.conf ~/.config/uv/uv.toml`），删掉指向 `pypi.nvidia.*` 的行；或 `unset UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS` 后重跑 |
| 2 | `ImportError: cannot import name 'is_structseq_instance' from 'torch.utils._pytree'`（rsl_rl→tensordict 长堆栈） | 装了 torch **2.6.0+cu124**（cu124 索引已停更），而 mjlab 要求 torch ≥ 2.7、tensordict 0.14 需要 torch ≥ 2.9（该 API 2.9 才加入） | `uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 --force-reinstall torch`；**必须带 `--python .venv/bin/python`**，否则没激活 venv 时会装错环境（"重装没生效"的常见原因）。索引实测（2026-12）：cu126=2.14.1 / cu128=2.11.0 / cu130=2.14.1 |
| 3 | `ModuleNotFoundError: No module named 'mjlab.tasks.crab'` | crab 任务包是**软链接**挂在 `site-packages/mjlab/tasks/crab` → 仓库；mjlab 被重装（重跑 bootstrap / uv 顺带修复依赖）后链接丢失 | `bash train/install_task.sh`（缺 `elf3_robot_only.xml` 时先 `.venv/bin/python train/assets/make_robot_xml.py`）。bootstrap 已改为装完 mjlab 自动重挂 + 自检 |
| 4 | 训练启动 `ValueError: Invalid device identifier: cuda:0`（Warp 只列 cpu，日志有 `insufficient CUDA driver version`） | warp 1.20 要求驱动 CUDA ≥ 13.0，机器是 12.4（R550） | 升级 NVIDIA 驱动到 R580+；`deploy_gpu.sh` 体检已提前拦（< 13.0 直接 die） |
| 5 | Warp 初始化刷屏 `Failed to get driver entry point 'cuDriverGetVersion' (CUDA error 34)`、`CUDA driver not available`，只列 cpu → `Invalid device identifier: cuda:0`，但 `nvidia-smi` 正常 | 加载到 CUDA Toolkit 的**存根库** `stubs/libcuda.so`（`CUDA_ERROR_STUB_LIBRARY=34`），多数是 `LD_LIBRARY_PATH` 里带了 stubs 目录；与 #4 的「驱动太旧」不是同一故障 | `echo $LD_LIBRARY_PATH | tr ':' '\n'` 找 stubs 并去掉（含 conda stubs）；`ldconfig -p \| grep libcuda` 确认真驱动；容器需挂载驱动库（`/usr/local/nvidia/lib64`）并用 `--gpus all` 启动。`run_squat_train.sh` 启动即自动剔除 `LD_LIBRARY_PATH` 中的 stubs 目录，并按 CUDA 运行时实际使用的 `libcuda.so.1` 自检（无版本号的 `libcuda.so` 命中 stub 只警告、不误报），启动即报具体原因 |

### 8.4 脚本侧已内置的防复发机制

- `deploy_gpu.sh`：体检要求驱动 CUDA ≥ 13.0，不满足直接报错并给升驱动指引。
- `bootstrap_gpu.sh`：驱动 < 12.6 明确报错（cu124 陷阱）；mjlab 装完自动重挂 crab
  任务包并自检（缺 xml 时先生成）；torch 安装失败打印三步排查；`TORCH_INDEX` 可覆盖默认源。
- `run_squat_train.sh`：所有模式前置 `check_torch()` —— torch < 2.9 直接拦下并打印
  修复命令，同时验证 tensordict 与 `is_structseq_instance` 可导入；2026-12-08 起
  还检查 `libcuda.so.1`（warp/CUDA 运行时按 SONAME 加载的那个）：stub library
  （错误 34）、加载不到、驱动 CUDA < 13.0 都会在训练启动前给出明确报错，不再让
  warp 刷屏后才崩；无版本号的 `libcuda.so` 命中 stub 只作警告（conda 环境常见，
  不影响 warp）。脚本还会在启动 Python 前自动把 `LD_LIBRARY_PATH` 里的 stubs
  目录剔掉并打印 `[fix]` 行，多数情况无需手动改环境变量。
- crab 任务包（`train/mjlab_tasks/crab/warn_overflow.py`）：mujoco-warp ≥ 3.12 的
  `linesearch/solver iterations limit reached` 是每个 world 每步打印两行，1024 env
  会瞬间淹没日志。任务包导入时给 `SimulationCfg.apply_wp_opt()` 打补丁，只清掉
  `ITERATIONS` / `LS_ITERATIONS` 两位；**真实资源溢出（nefc/njmax/nconmax/CCD 等）
  仍会报警**。启动看到 `[elf3] 已屏蔽 ...` 即为生效。调试时
  `ELF3_WARN_OVERFLOW=1` 恢复全部警告，`ELF3_WARN_OVERFLOW=all` 连资源溢出也静音。
  这类"迭代到上限"不同于缓冲区溢出（MuJoCo 保留最后一次迭代继续跑）；若真在意
  收敛精度，可把 `env_cfg.py` 的 `ls_iterations=20` 提到 50，代价是吞吐下降。

---

## 9. 换机检查清单

按顺序打勾，一条不落：

1. [ ] `nvidia-smi` 的 CUDA 版本 **≥ 13.0**（warp 1.20 硬要求），且记下具体值
2. [ ] `bash scripts/bootstrap_gpu.sh` 末尾两行校验全绿（EGL + CUDA）
3. [ ] `make_robot_xml.py` 输出 `nq=38 nv=37 nu=0`
4. [ ] `install_task.sh` 输出 **12 个任务**齐全（含 Elf3-Squat-* / Elf3-*-Hold）
5. [ ] `train/assets/ref_tables/crab_ref_v1.npz` 与 `squat_ref_v1.npz` 存在（仓库自带）
6. [ ] 三层冒烟全过（squat 任务另跑 `bash scripts/run_squat_train.sh smoke`，见 §8.2）
7. [ ] **`uv pip freeze > requirements.lock.txt` 并提交**——否则下次换机版本又会漂
8. [ ] `logs/` 指向数据盘；`sync_back.sh` 定时回传配好

第 7 条是这份手册存在的根本原因：项目里没有 lock 文件，环境全靠脚本现场解析，
同样的脚本在不同时间跑会解析出不同的 torch / mjlab 版本。**跑通一次就锁一次。**

回传产物（在**本地**执行，不在服务器）：

```bash
SERVER=user@<IP> bash scripts/sync_back.sh
# 只拉 *.onnx / *.pt / *.ckpt / *.json / *.bin / tfevents，不碰大体积中间数据
```

导出可部署策略：

```bash
python train/export_onnx.py --task Elf3-Crab-Residual \
  --checkpoint logs/rsl_rl/elf3_crab/<run>/model_3000.pt \
  --out train/checkpoints/elf3_crab_residual.onnx
```

---

## 10. 时长与成本参考

| 项 | 参考值 | 来源 |
|---|---|---|
| 4090 上单轮迭代 | 1–5 s（含前向 + PPO 更新） | `docs/crab_rl_training.md` §3.3，经验值 |
| 2000 轮 | 约 1–3 h | 同上 |
| 完整课程到可用策略 | 1–2 天 | 同上 |
| 环境搭建（含下载） | 10–20 min | 视镜像与网络 |
| 参考表重建（仅改参数域时） | 约 90 s（CPU） | `build_ref_tables.py` |

实际吞吐以训练日志里的 `fps` 为准，上表只用于估预算。

---

## 11. 与其他文档的关系

| 文档 | 内容 |
|---|---|
| `docs/crab_rl_training.md` | 任务建模、奖励、课程、PPO 超参、验收指标 |
| `train/README.md` | 任务安装、冒烟、训练、续训、导出、残差任务细节 |
| `docs/squat_hold_retrain.md` | hold 重训方案（obs 126 维真机对齐 + 外力触碰扰动）与训练/导出/验收命令 |
| `docs/squat_hw_deploy.md` | 三份蹲起 ONNX 的真机部署 SOP（按键、增益、急停、trim 兜底） |
| `README.md` §3 | 脚本步态（无 RL）的一键跑法与体检基线 |
| 本文 | 机器怎么选、环境怎么装、换机怎么验、squat/hold 新机流程（§8） |
