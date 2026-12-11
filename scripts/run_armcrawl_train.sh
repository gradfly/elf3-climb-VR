#!/usr/bin/env bash
# =============================================================================
# run_armcrawl_train.sh — armcrawl（脚掌内侧支撑 + 大幅摆动，0.40 m/s）残差 RL 训练
# =============================================================================
# 任务：
#   Elf3-Armcrawl       训练
#   Elf3-Armcrawl-Play  回放 / 评测
#
# 参考轨迹来源（本机或训练机都要先生成，logs/ 不进 git）：
#   python scripts/armcrawl_cycle.py          # -> logs/prone_armcrawl/p2_cycle.npz
#   python train/assets/build_armcrawl_ref.py # -> train/assets/ref_tables/armcrawl_ref_v1.npz
#
# 用法（仓库根目录）：
#   bash scripts/run_armcrawl_train.sh smoke   # zero 策略冒烟 + 5 轮训练
#   bash scripts/run_armcrawl_train.sh train   # 正式训练（ITERS 轮）
#   bash scripts/run_armcrawl_train.sh all     # 等价于 smoke 后 train
#   bash scripts/run_armcrawl_train.sh play    # 回放最新 checkpoint
#   bash scripts/run_armcrawl_train.sh export  # 导出 ONNX + 观测契约
#
# 可调环境变量：
#   NUM_ENVS=1024      并行环境数
#   ITERS=8000         本次训练轮数（--agent.max-iterations）；各段默认值见 rl_cfg.py：
#                      armcrawl 8000 / stand2prone 4000 / prone2stand 6000
#   SMOKE_ITERS=5      冒烟轮数
#   PUSH=1             回合中随机推挤（0=关掉，先验证开环时可关）
#   VENV=.venv         虚拟环境目录（相对仓库根）
#   CKPT=...           play/export 时显式指定 checkpoint
#   CR_FIX=0           设 1 把 \r 进度条转成换行
#   TASK=armcrawl      armcrawl（默认）/ stand2prone / prone2stand / turn / turn_left /
#                      turn_right / turn_straight / both / all3
#
# 日志：~/train_armcrawl_<smoke|train>.log
# 实验目录：logs/rsl_rl/elf3_armcrawl/<时间戳>/
# =============================================================================
set -euo pipefail

MODE="${1:-all}"
NUM_ENVS="${NUM_ENVS:-1024}"
ITERS="${ITERS:-8000}"
SMOKE_ITERS="${SMOKE_ITERS:-5}"
VENV="${VENV:-.venv}"
CR_FIX="${CR_FIX:-0}"
TASK="${TASK:-armcrawl}"

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

BIN_TRAIN="$REPO/$VENV/bin/train"
BIN_PLAY="$REPO/$VENV/bin/play"
BIN_PY="$REPO/$VENV/bin/python"
if [ ! -x "$BIN_TRAIN" ]; then
  echo "[ERR] 找不到 $BIN_TRAIN"
  echo "      先激活/安装环境：bash scripts/deploy_gpu.sh"
  exit 1
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONUNBUFFERED=1
# env cfg 在 import 时构建，这些必须在启动 Python 之前 export
export ELF3_ARMCRAWL_PUSH="${PUSH:-1}"

case "$TASK" in
  armcrawl)
    TASKS_TRAIN=("Elf3-Armcrawl")
    TASKS_PLAY=("Elf3-Armcrawl-Play")
    EXPS=("logs/rsl_rl/elf3_armcrawl")
    ;;
  stand2prone)
    TASKS_TRAIN=("Elf3-Stand2Prone")
    TASKS_PLAY=("Elf3-Stand2Prone-Play")
    EXPS=("logs/rsl_rl/elf3_stand2prone")
    ;;
  both)
    TASKS_TRAIN=("Elf3-Armcrawl" "Elf3-Stand2Prone")
    TASKS_PLAY=("Elf3-Armcrawl-Play" "Elf3-Stand2Prone-Play")
    EXPS=("logs/rsl_rl/elf3_armcrawl" "logs/rsl_rl/elf3_stand2prone")
    ;;
  prone2stand)
    TASKS_TRAIN=("Elf3-Prone2Stand")
    TASKS_PLAY=("Elf3-Prone2Stand-Play")
    EXPS=("logs/rsl_rl/elf3_prone2stand")
    ;;
  turn)
    # 匍匐转向三任务（直行/左转/右转，obs 136 维含 heading）
    TASKS_TRAIN=("Elf3-Armcrawl-Straight" "Elf3-Armcrawl-Left" "Elf3-Armcrawl-Right")
    TASKS_PLAY=("Elf3-Armcrawl-Straight-Play" "Elf3-Armcrawl-Left-Play" "Elf3-Armcrawl-Right-Play")
    EXPS=("logs/rsl_rl/elf3_armcrawl_straight" "logs/rsl_rl/elf3_armcrawl_left"
          "logs/rsl_rl/elf3_armcrawl_right")
    ;;
  turn_left|turn_right|turn_straight)
    _tm="${TASK#turn_}"
    case "$_tm" in
      left) _Tag=Left;; right) _Tag=Right;; straight) _Tag=Straight;;
    esac
    TASKS_TRAIN=("Elf3-Armcrawl-$_Tag")
    TASKS_PLAY=("Elf3-Armcrawl-$_Tag-Play")
    EXPS=("logs/rsl_rl/elf3_armcrawl_$_tm")
    ;;
  all3)
    TASKS_TRAIN=("Elf3-Armcrawl" "Elf3-Stand2Prone" "Elf3-Prone2Stand")
    TASKS_PLAY=("Elf3-Armcrawl-Play" "Elf3-Stand2Prone-Play" "Elf3-Prone2Stand-Play")
    EXPS=("logs/rsl_rl/elf3_armcrawl" "logs/rsl_rl/elf3_stand2prone"
          "logs/rsl_rl/elf3_prone2stand")
    ;;
  *)
    echo "[ERR] 未知 TASK=$TASK（可用 armcrawl / stand2prone / prone2stand / turn / turn_left / turn_right / turn_straight / both / all3）"; exit 2
    ;;
esac

step() { echo; echo "==> $*"; }

# 实时日志：tee 后绝不能接 tail -N（tail 要等 EOF，训练期间一行不吐）
run_logged() {
  local log="$1"; shift
  echo "    实时日志：$log"
  echo "    另开终端：tail -F \"$log\" | grep --line-buffered -E 'Learning iteration|Mean reward|Metrics/'"
  if [ "$CR_FIX" = "1" ]; then
    "$@" 2>&1 | sed -u 's/\r/\n/g' | tee "$log"
  else
    "$@" 2>&1 | tee "$log"
  fi
}

check_ref() {
  local src="logs/prone_armcrawl/p2_cycle.npz"
  local table="train/assets/ref_tables/armcrawl_ref_v1.npz"
  if [ ! -f "$src" ]; then
    echo "[ERR] 缺 $src"
    echo "      补救：python scripts/armcrawl_cycle.py"
    exit 1
  fi
  if [ ! -f "$table" ]; then
    echo "[ERR] 缺 $table"
    echo "      补救：python train/assets/build_armcrawl_ref.py"
    exit 1
  fi
  echo "    参考：$src -> $table"
}

check_tasks() {
  step "自检任务注册（PUSH=$ELF3_ARMCRAWL_PUSH）"
  check_ref
  "$BIN_PY" - <<'PY'
import sys
from mjlab.tasks.registry import list_tasks
import mjlab.tasks.crab  # noqa: F401
want = ["Elf3-Armcrawl", "Elf3-Armcrawl-Play",
        "Elf3-Stand2Prone", "Elf3-Stand2Prone-Play",
        "Elf3-Prone2Stand", "Elf3-Prone2Stand-Play"]
turn_want = ["Elf3-Armcrawl-Straight", "Elf3-Armcrawl-Left", "Elf3-Armcrawl-Right"]
have = [t for t in list_tasks() if "Armcrawl" in t or "Stand2Prone" in t or "Prone2Stand" in t]
print("已注册:", have)
missing = [w for w in want if w not in have]
if missing:
    print(f"[ERR] 缺任务 {missing}")
    print("      往上翻 [armcrawl][ERR] 的具体原因；参考表缺失最常见")
    sys.exit(1)
turn_missing = [w for w in turn_want if w not in have]
if turn_missing:
    print(f"[warn] 缺转向任务 {turn_missing}（参考表无 turn_* 键组或旧版）；"
          "TASK=turn 不可用，其余任务正常。"
          "补救：python scripts/armcrawl_turn.py && python train/assets/build_armcrawl_ref.py")
print("armcrawl + stand2prone + prone2stand 任务齐全 ✔")
PY
}

smoke() {
  check_tasks
  for i in "${!TASKS_TRAIN[@]}"; do
    step "冒烟 ① zero 策略 ${TASKS_PLAY[$i]}（残差=0，纯参考开环；Ctrl-C 退出）"
    timeout 180 "$BIN_PLAY" "${TASKS_PLAY[$i]}" --agent zero || {
      echo "[warn] zero 冒烟退出码非 0（交互式 viewer 被 timeout 杀掉是正常的）"
    }
    step "冒烟 ② ${TASKS_TRAIN[$i]} ${SMOKE_ITERS} 轮 × 256 env"
    run_logged "$HOME/train_${TASK}_smoke.log" \
      "$BIN_TRAIN" "${TASKS_TRAIN[$i]}" \
        --env.scene.num-envs 256 --agent.max-iterations "$SMOKE_ITERS"
  done
}

train_one() {
  check_tasks
  for i in "${!TASKS_TRAIN[@]}"; do
    step "训练 ${TASKS_TRAIN[$i]}：${NUM_ENVS} env × ${ITERS} iter"
    run_logged "$HOME/train_${TASK}.log" \
      "$BIN_TRAIN" "${TASKS_TRAIN[$i]}" \
        --env.scene.num-envs "$NUM_ENVS" --agent.max-iterations "$ITERS"
  done
}

latest_ckpt() {
  if [ -n "${CKPT:-}" ]; then echo "$CKPT"; return 0; fi
  local exp="${EXP:-${EXPS[0]}}"
  local run pt
  run="$(ls -1dt "$exp"/*/ 2>/dev/null | head -1 || true)"
  if [ -n "$run" ]; then
    pt="$(ls -1 "$run"model_*.pt 2>/dev/null | sort -V | tail -1 || true)"
    [ -n "$pt" ] && { echo "$pt"; return 0; }
  fi
  pt="$(find "$exp" -name 'model_*.pt' -printf '%T@ %p\n' 2>/dev/null \
        | sort -rn | head -1 | cut -d' ' -f2- || true)"
  if [ -z "$pt" ]; then
    echo "[ERR] 没找到 checkpoint（$exp/*/model_*.pt）" >&2
    echo "      先训练：bash scripts/run_armcrawl_train.sh train" >&2
    return 1
  fi
  echo "$pt"
}

play_one() {
  for i in "${!TASKS_PLAY[@]}"; do
    EXP="${EXPS[$i]}"
    local pt; pt="$(latest_ckpt)" || exit 1
    step "回放 ${TASKS_PLAY[$i]}，checkpoint = $pt"
    "$BIN_PLAY" "${TASKS_PLAY[$i]}" --checkpoint-file "$pt"
  done
}

export_one() {
  for i in "${!TASKS_TRAIN[@]}"; do
    EXP="${EXPS[$i]}"
    local pt; pt="$(latest_ckpt)" || exit 1
    step "导出 ONNX + 观测契约（${TASKS_TRAIN[$i]}），checkpoint = $pt"
    case "${TASKS_TRAIN[$i]}" in
      Elf3-Stand2Prone) "$BIN_PY" train/export_onnx.py --armcrawl-s2p --checkpoint "$pt" ;;
      Elf3-Prone2Stand) "$BIN_PY" train/export_onnx.py --armcrawl prone2stand --checkpoint "$pt" ;;
      Elf3-Armcrawl-Straight) "$BIN_PY" train/export_onnx.py --armcrawl turn_straight --checkpoint "$pt" ;;
      Elf3-Armcrawl-Left) "$BIN_PY" train/export_onnx.py --armcrawl turn_left --checkpoint "$pt" ;;
      Elf3-Armcrawl-Right) "$BIN_PY" train/export_onnx.py --armcrawl turn_right --checkpoint "$pt" ;;
      *) "$BIN_PY" train/export_onnx.py --armcrawl --checkpoint "$pt" ;;
    esac
  done
}

case "$MODE" in
  smoke)  smoke ;;
  train)  train_one ;;
  all)    smoke; train_one ;;
  play)   check_tasks; play_one ;;
  export) check_tasks; export_one ;;
  *)
    echo "未知参数：$MODE"
    echo "可用：smoke / train / all / play / export"
    exit 2
    ;;
esac

echo
echo "==> 完成。"
echo "    指标："
echo "      grep -o 'Metrics/armcrawl_err_rms_leg: [0-9.]*'  ~/train_armcrawl.log | tail -5"
echo "      grep -o 'Metrics/armcrawl_xy_err: [0-9.]*'      ~/train_armcrawl.log | tail -5"
echo "      grep -o 'Metrics/armcrawl_progress: [0-9.]*'    ~/train_armcrawl.log | tail -5"
for e in "${EXPS[@]}"; do echo "      tensorboard --logdir $e --port 6006"; done
