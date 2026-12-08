#!/usr/bin/env bash
# =============================================================================
# bootstrap_gpu.sh — 云服务器训练环境一键搭建
# =============================================================================
# 在已 `git clone` 本项目的云服务器（Ubuntu 22.04 + NVIDIA GPU）上运行，
# 自动装好：uv -> Python 3.11 虚拟环境 -> PyTorch(CUDA) -> MuJoCo 生态(mjlab /
# mujoco-warp) -> 校验 GPU 与无头 EGL 离屏渲染。
#
# 只是「装 Python 环境」。要连资产生成 / 任务注册 / 冒烟一起做，用：
#   bash scripts/deploy_gpu.sh
#
# 用法：
#   bash scripts/bootstrap_gpu.sh
#
# 可选环境变量（都有合理默认值）：
#   REPO_DIR    项目根目录           默认：脚本所在仓库根
#   PY_VER      Python 版本          默认：3.11   （mjlab/warp 对 3.13 支持不全）
#   TORCH_CU    PyTorch CUDA 索引    默认：按驱动自动（cu124/cu126/cu128/cu130）
#   PIP_INDEX   普通包镜像           默认：阿里云（国内快）
#
# 设计要点（来自迁移踩坑记录）：
#   - 必须用 3.11 而非系统自带的 3.10，且避开 3.13
#   - 无头渲染依赖 libegl1/libgl1，否则 mujoco 离屏渲染直接崩
#   - torch 必须最后装并 --force-reinstall：mjlab/mujoco-warp 的依赖会把它升级成
#     与驱动不匹配的 CUDA 版本（曾出现驱动 12.4 却装上 cu130，cuda_available=False）
#   - 把 MUJOCO_GL=egl 写进 venv 的 activate.d，crab_replay --record 自动走离屏
# =============================================================================
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PY_VER="${PY_VER:-3.11}"
TORCH_CU="${TORCH_CU:-}"          # 留空 = 按驱动自动选择（cu124/cu126/cu128/cu130）
PIP_INDEX="${PIP_INDEX:-https://mirrors.aliyun.com/pypi/simple}"
VENV="$REPO_DIR/.venv"

echo "==> 项目目录 : $REPO_DIR"
echo "==> 目标 Python: $PY_VER | torch: ${TORCH_CU:-自动} | 镜像: $PIP_INDEX"
cd "$REPO_DIR"

echo "==> [1/6] 安装系统依赖（无头渲染 + 编译工具）"
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  libegl1 libgl1 libglib2.0-0 libgomp1 libglu1-mesa-dev \
  ca-certificates curl git build-essential

echo "==> [2/6] 安装 uv（若缺失）"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { echo "uv 安装失败，请手动安装后重试"; exit 1; }

echo "==> [3/6] 准备 Python $PY_VER 并建虚拟环境"
uv python install "$PY_VER" || true
uv venv --python "$PY_VER" "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "==> [4/6] 探测驱动支持的 CUDA 版本，选择匹配的 torch 构建"
if [ -z "$TORCH_CU" ]; then
  DRV_CUDA=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
  if [ -z "$DRV_CUDA" ]; then
    echo "    [!] 未检测到 nvidia-smi / 驱动；默认 cu124，若失败请先修 GPU 驱动"
    TORCH_CU="cu124"
  else
    MAJ=${DRV_CUDA%%.*}; MIN=${DRV_CUDA#*.}
    if   [ "$MAJ" -ge 13 ]; then TORCH_CU="cu130"
    elif [ "$MAJ" -eq 12 ] && [ "$MIN" -ge 8 ]; then TORCH_CU="cu128"
    elif [ "$MAJ" -eq 12 ] && [ "$MIN" -ge 6 ]; then TORCH_CU="cu126"
    else
      # 2026-12-07 修：cu124 索引 torch 停更在 2.6.0，而 mjlab(main) 要求
      # torch>=2.7、tensordict(0.14) 需要 torch>=2.9 的 is_structseq_instance——
      # cu124 只能装出必然 ImportError 的组合（rsl_rl→tensordict 导入即崩）。
      # 2026-12 索引实测：cu126=2.14.1 / cu128=2.11.0 / cu130=2.14.1。
      cat <<EOS

[ERR] 驱动 CUDA 仅 $DRV_CUDA（< 12.6），无法给 mjlab 提供可用 torch：
      mjlab(main) 要求 torch>=2.7，tensordict 0.14 需要 torch>=2.9，
      而 cu124 索引 torch 停更在 2.6.0。
      二选一：
        1) 升级 NVIDIA 驱动到 CUDA >= 12.6（如 ubuntu：sudo apt install
           nvidia-driver-570-open 或从 NVIDIA 官网装 570+ 系列），重跑本脚本；
        2) 在驱动 >= 12.6 的机器上跑训练。

EOS
      exit 1
    fi
    echo "    驱动 CUDA $DRV_CUDA  ->  选用 torch-$TORCH_CU"
  fi
else
  echo "    使用指定的 TORCH_CU=$TORCH_CU"
fi

echo "==> [5/6] 先装 MuJoCo 生态（mujoco / mujoco-warp）"
uv pip install --index-url "$PIP_INDEX" \
  mujoco mujoco-warp numpy pyyaml tensorboard

# mjlab 必须装 GitHub main，不能用 PyPI 发行版：
# PyPI 版的 mjlab 没有 mjlab.tasks.registry，train/install_task.sh 会直接
# ModuleNotFoundError，且任务注册表 list_tasks() 也不存在。
MJLAB_REPO="${MJLAB_REPO:-https://github.com/mujocolab/mjlab.git}"
echo "    装 mjlab（main 分支）: $MJLAB_REPO"
if ! uv pip install "mjlab @ git+$MJLAB_REPO"; then
  echo "    [!] 直连 GitHub 失败（国内机房常见），改走 ghproxy 镜像重试"
  if ! uv pip install "mjlab @ git+https://ghproxy.net/$MJLAB_REPO"; then
    echo "[ERR] mjlab main 装不上。手动兜底："
    echo "      git clone https://ghproxy.net/$MJLAB_REPO /tmp/mjlab"
    echo "      uv pip install /tmp/mjlab"
    exit 1
  fi
fi
"$VENV/bin/python" - <<'PY' || { echo "[ERR] mjlab 缺少 tasks.registry —— 多半装成了 PyPI 旧版，请按上面兜底流程重装"; exit 1; }
import mjlab.tasks.registry  # noqa: F401
print("    mjlab.tasks.registry OK")
PY

# 任务包是**软链接**挂在 site-packages/mjlab/tasks/crab -> 仓库 train/mjlab_tasks/crab
# 的（install_task.sh 的设计：仓库即唯一真源）。mjlab 一旦被重装（重跑本脚本、
# uv 顺带修复依赖、或手动 uv pip install -U mjlab），site-packages/mjlab 整个
# 被替换，链接就没了，表现为 `ModuleNotFoundError: No module named
# 'mjlab.tasks.crab'`（2026-12-07 新服务器实测踩到）。这里幂等重挂 + 自检，
# 免得装完环境还要人肉补一步。
if [ -f train/install_task.sh ]; then
  echo "    挂载 crab 任务包并自检（train/install_task.sh）"
  # 自检要求 elf3_robot_only.xml 在位，缺了就先生成（deploy_gpu.sh 也会做，幂等）
  if [ ! -f "sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/data/mujoco_simulation/elf3_robot_only.xml" ]; then
    "$VENV/bin/python" train/assets/make_robot_xml.py
  fi
  bash train/install_task.sh
fi

echo "    再装 torch（$TORCH_CU）—— 必须放最后并强制重装，"
echo "    否则 mjlab/mujoco-warp 的依赖会把 torch 升级成与驱动不匹配的 CUDA 版本"
# 索引可覆盖（2026-11-23）：download.pytorch.org 国内机房常慢/不通。换普通 PyPI
# 镜像拿 torch 的默认 CUDA 构建也行（PyPI 的 torch 2.x 默认 cu12x wheel，
# 驱动 CUDA >= 12.4 都能跑）：
#   TORCH_INDEX=https://mirrors.aliyun.com/pypi/simple/ bash scripts/bootstrap_gpu.sh
# ⚠️ 若报 pypi.nvidia.com / pypi.nvidia.cn 超时：那是服务器残留的 NVIDIA
#    extra-index 在抢 nvidia-* 依赖的解析（uv 的索引优先级与 pip 不同），
#    按下方 [ERR] 提示清理后重跑，换 TORCH_INDEX 也救不了残留配置。
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/$TORCH_CU}"
if ! uv pip install --index-url "$TORCH_INDEX" --force-reinstall torch; then
  cat <<'EOS'

[ERR] torch 安装失败（绝大多数是索引源/网络问题）。按顺序排查：

  1) 报错 URL 里出现 pypi.nvidia.com / pypi.nvidia.cn ？
     = 这台服务器残留了 NVIDIA 的 extra-index 配置（pip.conf / uv.toml /
       环境变量），uv 解析 nvidia-cublas-cu12 等依赖时被它抢走并超时。
       本仓库与 mjlab/mujoco-warp 都不声明这个源，一定是环境残留。
     找出来源：
       env | grep -iE 'pip_|pip$|uv_|uv$' | grep -viE 'path|prompt'
       cat ~/.config/pip/pip.conf /etc/pip.conf ~/.pip/pip.conf 2>/dev/null
       cat ~/.config/uv/uv.toml /etc/uv/uv.toml 2>/dev/null
     删掉其中指向 pypi.nvidia.* 的 extra-index-url / [[tool.uv.index]] 行，
     或临时清掉环境变量后重跑：
       unset UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX \
             PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS
       bash scripts/bootstrap_gpu.sh

  2) 只是 download.pytorch.org 不通/太慢：换普通 PyPI 镜像装 torch
     默认 CUDA 构建（驱动 >= 12.4 即可）：
       TORCH_INDEX=https://mirrors.aliyun.com/pypi/simple/ \
         bash scripts/bootstrap_gpu.sh

  3) 仍失败就手动装 torch，再重跑本脚本（venv 就绪后会跳过已装步骤）：
       source .venv/bin/activate
       uv pip install --index-url https://mirrors.aliyun.com/pypi/simple/ \
         --force-reinstall torch
EOS
  exit 1
fi

echo "==> [6/6] 校验 GPU 与无头 EGL 离屏渲染"
cat > /tmp/_egl_test.py <<'PY'
import os
os.environ["MUJOCO_GL"] = "egl"
import mujoco
from mujoco import Renderer

# 先验 EGL（与 CUDA 无关，缺 libegl 会在这里失败）
xml = """<mujoco><worldbody>
<light pos="0 0 3"/>
<body><joint type="free"/><geom type="box" size=".1 .1 .1"/></body>
<camera name="cam" pos="0 0 2" xyaxes="0 1 0 0 0 1"/>
</worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
r = Renderer(m, 64, 64)
mujoco.mj_step(m, d)
r.update_scene(d)
print("EGL 离屏渲染 OK，帧尺寸", r.render().shape)

# 再验 CUDA（torch 构建与驱动不匹配时这里失败）
import torch
print("torch", torch.__version__, "| torch.version.cuda", torch.version.cuda)
# torch>=2.9 是 tensordict(0.14) 的硬要求（is_structseq_instance 在 2.9 才加入），
# torch 2.6~2.8 装出来 mjlab.tasks import 时才崩，这里提前拦：
_tk = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert _tk >= (2, 9), (
    f"torch {torch.__version__} < 2.9：rsl_rl→tensordict 导入会报 "
    "'cannot import name is_structseq_instance'。"
    "重装：uv pip install --index-url https://download.pytorch.org/whl/cu126 "
    "--force-reinstall torch（驱动 CUDA>=12.6）")
assert torch.cuda.is_available(), (
    "CUDA 不可用：当前 torch 是 %s；若驱动较旧，请装匹配的 cuXXX 版本"
    "（例如驱动 CUDA 12.4 时用 cu124），或升级 NVIDIA 驱动后重装。"
    % torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
PY
"$VENV/bin/python" /tmp/_egl_test.py
rm -f /tmp/_egl_test.py

# 让后续 crab_replay --record 默认走 EGL（无 DISPLAY 也能录）
mkdir -p "$VENV/bin/activate.d"
printf 'export MUJOCO_GL=egl\n' > "$VENV/bin/activate.d/mujoco.sh"

echo
echo "==> 完成。后续步骤："
echo "    source $VENV/bin/activate"
echo "    冒烟： python -c 'import torch, mujoco, mjlab; print(\"ok\")'"
echo "    复现 baseline： ./run_crab.sh --dry-run          # 看生效配置"
echo "                  ./run_crab.sh --stages gen,plan   # 生成地形 + 轨迹"
echo "                  ./run_crab.sh --record            # 验证 EGL 能离屏录（无窗口）"
echo "    回传产物： SERVER=user@<IP> bash scripts/sync_back.sh"
