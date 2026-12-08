#!/usr/bin/env bash
# =============================================================================
# run_squat_train.sh — 蹲下/起立跟踪 + 蹲姿保持：冒烟 + 训练（服务器上跑，VNC 直接执行）
# =============================================================================
# 用法（仓库根目录）：
#   bash scripts/run_squat_train.sh smoke        # 只冒烟：zero 动作 + 每个任务 5 轮小规模训练
#   bash scripts/run_squat_train.sh all          # 顺序训 down、up、hold_squat、hold_stand
#   bash scripts/run_squat_train.sh down         # 只训下蹲（站姿 -> 极限蹲，2.46 s）
#   bash scripts/run_squat_train.sh up           # 只训起立（极限蹲 -> 站姿，2.02 s）
#   bash scripts/run_squat_train.sh hold         # 只训两个「保持」任务（先 squat 后 stand）
#   bash scripts/run_squat_train.sh hold-squat   # 只训极限蹲保持（全程蹲着不动，20 s 回合）
#   bash scripts/run_squat_train.sh hold-stand   # 只训站姿保持
#   bash scripts/run_squat_train.sh play down        # 回放：自动找 logs/rsl_rl/elf3_squat_down 下最新 pt
#   bash scripts/run_squat_train.sh play hold-squat  #   同上，保持任务
#   bash scripts/run_squat_train.sh video down       # 回放导出 mp4（自动找最新 pt、无需窗口）
#   CKPT=logs/rsl_rl/.../model_1000.pt bash scripts/run_squat_train.sh play hold-squat
#   CKPT=logs/rsl_rl/.../model_1000.pt bash scripts/run_squat_train.sh video hold-squat
#
# 四个任务、四份实验目录（别混，回放/续训都按目录找）：
#   down        Elf3-Squat-Down     -> logs/rsl_rl/elf3_squat_down
#   up          Elf3-Squat-Up       -> logs/rsl_rl/elf3_squat_up
#   hold-squat  Elf3-Squat-Hold     -> logs/rsl_rl/elf3_squat_hold_squat
#   hold-stand  Elf3-Stand-Hold     -> logs/rsl_rl/elf3_squat_hold_stand
#
# 可调环境变量：
#   NUM_ENVS=1024        并行环境数
#   ITERS=6000           训练轮数（--agent.max-iterations，是"本次再跑多少轮"）
#   HOLD=5.0             蹲起任务里参考播完后还必须站住几秒（0 = 旧行为，播完即结束）
#   HOLD_EPISODE=20.0    「保持」任务的回合长度（秒），整个回合都是保持段
#   ARM_GUARD=1          手臂-腿接触检测开关（本版 mjlab 不支持自碰撞传感器时设 0）
#   SMOKE_ITERS=5        冒烟轮数
#   VENV=.venv           虚拟环境目录（相对仓库根）
#   CKPT=...             play / video 模式下显式指定 checkpoint（不给就自动找最新）
#   VIDEO_BACKEND=direct 导出后端：direct（默认，无 viewer 自己渲染）/ play（框架 VideoRecorder）
#   VIDEO_STEPS=1000     mp4 录多少步（控制 50 Hz，1000 步 = 20 s；hold 默认 6000 = 120 s）
#   VIDEO_EVERY=1        每 N 步取一帧（2 = 半速采样，渲染快一倍）
#   VIDEO_W=1280         mp4 宽（框架默认只有 320，必须放大）
#   VIDEO_H=720          mp4 高
#   VIDEO_OUT=...        指定输出 mp4 路径（默认 ~/squat_<任务>_<迭代>.mp4）
#   VIDEO_TIMEOUT=900    play 后端等 mp4 写完的最长秒数
#   VIDEO_BOOL=0         play 后端专用：设 1 把 --video 写成 "--video True"
#   CR_FIX=0             设 1 把 \r 原地覆盖式进度条转成换行（旧版 rsl_rl / tqdm 用 \r 打印时）
#   ELF3_WARN_OVERFLOW=0 默认屏蔽 mujoco-warp 的 solver/linesearch 迭代上限刷屏；
#                        设 1 恢复警告，设 all 连真实资源溢出警告也静音（调试用）
#
# 日志：~/train_squat_<mode>.log（如 ~/train_squat_hold_squat.log）
#
# ⚠️ 实时输出：训练 stdout 直接打到终端，同时 tee 同步写日志。
#    不要在 tee 后面再接 `tail -N` —— tail 要读到 EOF 才能确定「最后 N 行」，
#    训练不结束它就一行都不吐，看起来就是「每轮指标没有实时输出」。
#    （2026-11-09 修：旧版 smoke/train_one 末尾接了 tail -25 / tail -40。）
# =============================================================================
set -euo pipefail

MODE="${1:-all}"
NUM_ENVS="${NUM_ENVS:-1024}"
ITERS="${ITERS:-6000}"
SMOKE_ITERS="${SMOKE_ITERS:-5}"
VENV="${VENV:-.venv}"
CR_FIX="${CR_FIX:-0}"
VIDEO_W="${VIDEO_W:-1280}"
VIDEO_H="${VIDEO_H:-720}"
VIDEO_TIMEOUT="${VIDEO_TIMEOUT:-900}"
VIDEO_BOOL="${VIDEO_BOOL:-0}"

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
# 这几个在任务包 import 时就生效（配置是 import 时 build 的），必须先 export。
# 优先级：脚本短名（HOLD/ARM_GUARD/HOLD_EPISODE）> 外部 ELF3_* 同名变量 > 默认值。
# （2026-11-19 修：此前无条件用默认值覆盖外部 ELF3_HOLD_EPISODE，文档里
#   ELF3_HOLD_EPISODE=40 bash ... 的写法实际不生效，只有 HOLD_EPISODE=40 生效。）
export ELF3_SQUAT_HOLD="${HOLD:-${ELF3_SQUAT_HOLD:-5.0}}"
export ELF3_SQUAT_ARM_GUARD="${ARM_GUARD:-${ELF3_SQUAT_ARM_GUARD:-1}}"
export ELF3_HOLD_EPISODE="${HOLD_EPISODE:-${ELF3_HOLD_EPISODE:-20.0}}"

# 2026-12-08 加：LD_LIBRARY_PATH 里的 CUDA stubs 自愈。
# CUDA Toolkit 的 stubs/libcuda.so 会让驱动 API 返回 34（CUDA_ERROR_STUB_LIBRARY），
# warp 因此只看到 cpu，训练崩在 'Invalid device identifier: cuda:0'。
# 在启动任何 Python 子进程前把 stubs 目录剔掉（conda 的 stubs 目录同样处理）。
sanitize_ld_library_path() {
  local raw="${LD_LIBRARY_PATH:-}" cleaned bad
  [ -z "$raw" ] && return 0
  bad="$(printf '%s' "$raw" | tr ':' '\n' | grep -i 'stub' || true)"
  [ -z "$bad" ] && return 0
  cleaned="$(printf '%s' "$raw" | tr ':' '\n' | grep -vi 'stub' | paste -sd: - || true)"
  if [ "$cleaned" != "$raw" ]; then
    echo "[fix] 已从 LD_LIBRARY_PATH 剔除 CUDA stubs 目录："
    printf '%s\n' "$bad" | sed 's/^/       - /'
    export LD_LIBRARY_PATH="$cleaned"
  fi
}
sanitize_ld_library_path

step() { echo; echo "==> $*"; }

# 训练进程的 stdout/stderr 同时打到终端 + tee 写日志，两边都是实时的。
#
# ⚠️ 管道末端绝不能接 `tail -N`：tail 必须等 stdin EOF 才知道最后 N 行是哪几行，
#    所以在训练结束前它一行都不吐。旧版两处调用都接了 tail（smoke -25 / train -40），
#    表现就是「训练中屏幕不动、结束时突然冒出几十行」。
#    只想要末尾摘要的话，训练结束后自己去 tail 日志文件，别让它挡在管道里。
#
# CR_FIX=1：个别旧版 rsl_rl / tqdm 用 `\r` 原地覆盖打印进度，tee 写进日志会变成
#    一整行（没有换行符），grep / tail -f 都抓不到逐轮数据。这时把 \r 转成 \n。
#    sed -u 是无缓冲的，不会再引入一层延迟；CRLF 输出会多出空行，不影响内容。
run_logged() {
  local log="$1"; shift
  echo "    实时日志：$log"
  echo "    另开终端看逐轮指标：tail -F \"$log\" | grep --line-buffered -E 'Learning iteration|Mean reward|Mean episode length|Metrics/'"
  if [ "$CR_FIX" = "1" ]; then
    "$@" 2>&1 | sed -u 's/\r/\n/g' | tee "$log"
  else
    "$@" 2>&1 | tee "$log"
  fi
}

# mode -> mjlab 任务 ID。四个任务共用一套训练流程，只有 ID 不同。
task_of() {
  case "$1" in
    down)       echo "Elf3-Squat-Down" ;;
    up)         echo "Elf3-Squat-Up" ;;
    hold_squat) echo "Elf3-Squat-Hold" ;;
    hold_stand) echo "Elf3-Stand-Hold" ;;
    *) echo "[ERR] 未知任务 $1" >&2; return 1 ;;
  esac
}

check_torch() {
  # 前置检查（2026-12-07 加）：torch 版本 + tensordict 导入链。
  # 典型事故：bootstrap 的 cu124 索引 torch 停更在 2.6.0，而 mjlab(main) 要求
  # torch>=2.7、tensordict 需要 torch>=2.9 的 is_structseq_instance（2.9 才加入），
  # 于是 import mjlab.tasks 时才崩在 rsl_rl→tensordict，堆栈很长不好认。
  # 这里提前拦下并直接给修复命令。
  "$REPO/$VENV/bin/python" - <<'PY'
import sys

try:
    import torch
except Exception as e:
    print(f"[ERR] torch 导入失败：{e!r}")
    print("      先修环境：bash scripts/bootstrap_gpu.sh")
    sys.exit(1)

print(f"torch {torch.__version__}（cuda {torch.version.cuda}）")
ver = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if ver < (2, 9):
    print(f"[ERR] torch {torch.__version__} < 2.9 —— mjlab(main) 要求 torch>=2.7，")
    print("      tensordict 需要 torch>=2.9 的 is_structseq_instance；当前版本")
    print("      import mjlab.tasks 时会崩在 rsl_rl→tensordict（长堆栈）。")
    print("      修复（驱动 CUDA >= 12.6）：")
    print("        uv pip install --python .venv/bin/python \\")
    print("          --index-url https://download.pytorch.org/whl/cu126 \\")
    print("          --force-reinstall torch")
    print("      驱动 CUDA 12.4/12.5 无解（cu124 索引 torch 停更 2.6.0）：")
    print("      需先升级 NVIDIA 驱动（570+ 系列）再重装。")
    sys.exit(1)

# 2026-12-08 加：libcuda 驱动库自检。warp 1.20 初始化时如果 dlopen 到 CUDA
# Toolkit 的 stubs/libcuda.so，所有驱动 API 返回 34（CUDA_ERROR_STUB_LIBRARY），
# 于是只列出 cpu 设备 -> ValueError: Invalid device identifier: cuda:0。
# CUDA 运行时/warp 实际 dlopen 的是带 SONAME 的 libcuda.so.1；无版本号的
# libcuda.so 命中 stub 但 .so.1 正常时不应误报（conda 环境常见）。
import ctypes
import shutil

if shutil.which("nvidia-smi"):
    def probe(name):
        try:
            lib = ctypes.CDLL(name)
        except OSError as e:
            return 1, None, str(e)
        try:
            ver = ctypes.c_int()
            rc = lib.cuDriverGetVersion(ctypes.byref(ver))
        except Exception as e:
            return 1, None, repr(e)
        return rc, ver.value, None

    rc, ver, err = probe("libcuda.so.1")
    if rc == 34:
        print("[ERR] libcuda.so.1 是 CUDA stub library（错误 34 = CUDA_ERROR_STUB_LIBRARY）。")
        print("      warp 因此只看到 cpu，训练会崩在 'Invalid device identifier: cuda:0'。")
        print("      诊断：echo $LD_LIBRARY_PATH | tr ':' '\\n' | grep -i stub")
        print("            ldconfig -p | grep libcuda")
        print("      修复：从 LD_LIBRARY_PATH 去掉 /usr/local/cuda/.../stubs（及 conda stubs 目录），")
        print("            确认 libcuda.so.1 指向真实驱动（readlink -f 看目标，应在 /usr/lib 或 /usr/local/nvidia）")
        sys.exit(1)
    if rc != 0:
        rc0, _, _ = probe("libcuda.so")
        extra = "（libcuda.so 可用也没用：warp 按 SONAME 只认 libcuda.so.1）" if rc0 == 0 else ""
        print(f"[ERR] libcuda.so.1 加载不到 / cuDriverGetVersion 返回 {rc}：{err}{extra}")
        print("      容器需挂载驱动库（/usr/local/nvidia/lib64）并用 --gpus all 启动；")
        print("      裸机查：ldconfig -p | grep libcuda")
        sys.exit(1)
    if ver < 13000:
        print(f"[ERR] 驱动 CUDA {ver//1000}.{(ver%1000)//10} < 13.0：warp 1.20 要求 R580+。")
        sys.exit(1)
    print(f"libcuda OK：libcuda.so.1 -> 驱动 CUDA {ver//1000}.{(ver%1000)//10}")
    rc0, _, _ = probe("libcuda.so")
    if rc0 == 34:
        print("[warn] 无版本号的 libcuda.so 命中 stub（错误 34）；CUDA 运行时用 libcuda.so.1，已忽略。")

try:
    import tensordict  # noqa: F401
    from torch.utils._pytree import is_structseq_instance  # noqa: F401
except Exception as e:
    print(f"[ERR] tensordict 与 torch 不匹配：{e!r}")
    print("      重装 torch（见上），或把 tensordict 降到与当前 torch 匹配的版本。")
    sys.exit(1)
print("torch / tensordict 兼容 ✔")
PY
}

check_tasks() {
  check_torch
  step "自检任务注册"
  "$REPO/$VENV/bin/python" - <<'PY'
import sys
from mjlab.tasks.registry import list_tasks
import mjlab.tasks.crab  # noqa: F401
want = [
    "Elf3-Squat-Down", "Elf3-Squat-Down-Play",
    "Elf3-Squat-Up", "Elf3-Squat-Up-Play",
    "Elf3-Squat-Hold", "Elf3-Squat-Hold-Play",
    "Elf3-Stand-Hold", "Elf3-Stand-Hold-Play",
]
have = [t for t in list_tasks() if "Squat" in t or "Stand" in t]
print("已注册:", have)
missing = [w for w in want if w not in have]
if missing:
    print(f"[ERR] 缺任务 {missing}")
    print("      跑 bash train/install_task.sh；仍失败看上面的 [squat]/[hold][ERR] 提示")
    sys.exit(1)
print("蹲起 + 保持任务齐全 ✔")
PY
}

smoke() {
  check_tasks
  step "冒烟 ① zero 动作（残差=0，纯参考开环；播完会一直保持蹲姿，Ctrl-C 退出）"
  timeout 180 "$BIN_PLAY" Elf3-Squat-Down-Play --agent zero || {
    echo "[warn] zero 冒烟退出码非 0（交互式 viewer 被 timeout 杀掉是正常的）"
  }
  step "冒烟 ② 保持任务 zero 动作（冻在极限蹲，20 s 一回合，Ctrl-C 退出）"
  timeout 180 "$BIN_PLAY" Elf3-Squat-Hold-Play --agent zero || {
    echo "[warn] zero 冒烟退出码非 0（交互式 viewer 被 timeout 杀掉是正常的）"
  }
  for t in down up hold_squat hold_stand; do
    task="$(task_of "$t")"
    step "冒烟 ③ $t（$task）：${SMOKE_ITERS} 轮 × 256 env"
    run_logged "$HOME/train_squat_${t}_smoke.log" \
      "$BIN_TRAIN" "$task" \
        --env.scene.num-envs 256 --agent.max-iterations "$SMOKE_ITERS"
  done
  echo
  echo "[OK] 冒烟跑完。真实训练：bash scripts/run_squat_train.sh all"
  echo "     先确认上面有这几行（没有就是配置没生效，别开训）："
  echo "       [squat] down: 参考 2.46 s + 保持 5.0 s = 7.96 s/回合"
  echo "       [squat] 已加手臂-腿接触传感器 arm_leg_contact"
  echo "       [hold] squat（极限蹲保持）：<回合长度>s/回合，参考冻结在 down 第 123/123 帧"
  echo "              （回合长度 = HOLD_EPISODE / ELF3_HOLD_EPISODE，默认 20.0；"
  echo "                紧接着会打印 actor 观测 126 维 + touch_robot，确认重训配置生效）"
  echo "       [traj] down: ... 冻结在第 123 帧（不推进，参考=静态位形，z=0.523 m）"
}

train_one() {
  local which="$1" task
  task="$(task_of "$which")" || exit 1
  step "训练 $task（$which）：${NUM_ENVS} env × ${ITERS} iter"
  run_logged "$HOME/train_squat_${which}.log" \
    "$BIN_TRAIN" "$task" \
      --env.scene.num-envs "$NUM_ENVS" --agent.max-iterations "$ITERS"
}

# 回放：默认自动找该实验目录下修改时间最新的 model_*.pt
latest_ckpt() {
  local exp="logs/rsl_rl/elf3_squat_$1"
  local ck=""
  if [ -n "${CKPT:-}" ]; then
    echo "$CKPT"; return 0
  fi
  # run 目录按时间戳命名，同目录里 model_<iter>.pt 按字母序 == 按迭代数序
  ck="$(ls -1dt "$exp"/*/ 2>/dev/null | head -1 || true)"   # 最新 run 目录
  if [ -z "$ck" ]; then
    ck="$(ls -1dt "$exp"*/ 2>/dev/null | head -1 || true)"  # 没有 run 子目录的兜底
  fi
  if [ -z "$ck" ]; then
    echo "[ERR] 没找到任何 checkpoint（$exp/*/model_*.pt）" >&2
    echo "      先训练：bash scripts/run_squat_train.sh $1" >&2
    return 1
  fi
  local pt
  pt="$(ls -1 "$ck"model_*.pt 2>/dev/null | sort -V | tail -1 || true)"
  if [ -z "$pt" ]; then
    # 最新 run 里还没有 model（刚开训没到 save_interval），往前找其它 run
    pt="$(find logs/rsl_rl/elf3_squat_$1 -name 'model_*.pt' -printf '%T@ %p\n' 2>/dev/null \
          | sort -rn | head -1 | cut -d' ' -f2- || true)"
  fi
  if [ -z "$pt" ]; then
    echo "[ERR] 最新 run 目录 $ck 里没有 model_*.pt，全目录也没找到" >&2
    return 1
  fi
  echo "$pt"
}

play_one() {
  local which="$1" task pt
  task="$(task_of "$which")" || exit 1
  pt="$(latest_ckpt "$which")" || exit 1
  step "回放 $task-Play，checkpoint = $pt"
  echo "    （想换别的：CKPT=<路径> bash scripts/run_squat_train.sh play ${which//_/-}）"
  "$BIN_PLAY" "$task-Play" --checkpoint-file "$pt"
}

# 回放导出 mp4。
#
# VIDEO_BACKEND=direct（默认）：走 scripts/export_squat_video.py，
#   自己建 render_mode="rgb_array" 环境、逐帧渲染、流式写 mp4。
#   不开 viewer、不解析 play 的 --video 参数、不需要 DISPLAY —— 服务器上最稳。
# VIDEO_BACKEND=play：走 mjlab 自带 VideoRecorder（产物落在 run 目录），
#   依赖 --video 的写法与 viewer 能自己前进；失败时把 play 的完整日志打出来。
video_one() {
  local which="$1" task pt steps def_steps
  task="$(task_of "$which")" || exit 1
  pt="$(latest_ckpt "$which")" || exit 1
  if [[ "$which" == hold* ]]; then def_steps=6000; else def_steps=1000; fi
  steps="${VIDEO_STEPS:-$def_steps}"

  case "${VIDEO_BACKEND:-direct}" in
    direct)
      step "导出 mp4（direct）：$task-Play，ckpt=$pt，${steps} 步"
      # 不给 --out，让 Python 脚本自己生成带 run 目录名的文件名（不同 run 不会撞）
      local direct_args=(
        --mode "${which//_/-}" --checkpoint "$pt"
        --steps "$steps" --every "${VIDEO_EVERY:-1}"
        --width "$VIDEO_W" --height "$VIDEO_H" --num-envs 1
      )
      if [ -n "${VIDEO_OUT:-}" ]; then direct_args+=(--out "$VIDEO_OUT"); fi
      "$BIN_PY" "$REPO/scripts/export_squat_video.py" "${direct_args[@]}"
      ;;
    play)
      _video_play "$which" "$task" "$pt" "$steps"
      ;;
    *)
      echo "[ERR] VIDEO_BACKEND 只能是 direct（默认）或 play"; exit 2 ;;
  esac
}

# 备用后端：mjlab play --video。把 stdout/stderr 完整留到日志，失败时回显，
# 否则屏幕一滚就再也看不到真正的报错了。
_video_play() {
  local which="$1" task="$2" pt="$3" steps="$4"
  local outdir tmp dest pid sz last stable n run_tag rc log
  local video_args

  outdir="$(dirname "$pt")/videos/play"
  tmp="$outdir/rl-video-step-0.mp4"
  log="$HOME/squat_${which}_video_play.log"
  mkdir -p "$outdir"
  [ -f "$tmp" ] && mv -f "$tmp" "$outdir/rl-video-step-0.prev.mp4" || true
  if [ "${VIDEO_BOOL:-0}" = "1" ]; then video_args=(--video True); else video_args=(--video); fi

  step "导出 mp4（play 后端）：$task-Play，ckpt=$pt"
  echo "    ${steps} 步 = $((steps / 50)) s @50 fps，${VIDEO_W}x${VIDEO_H}"
  echo "    play 日志：$log（另开终端 tail -F \"$log\"）"
  "$BIN_PLAY" "$task-Play" --checkpoint-file "$pt" --num-envs 1 \
    "${video_args[@]}" --video-length "$steps" \
    --video-width "$VIDEO_W" --video-height "$VIDEO_H" > "$log" 2>&1 &
  pid=$!

  last=-1; stable=0; n=0
  while kill -0 "$pid" 2>/dev/null; do
    if [ -s "$tmp" ]; then
      sz="$(stat -c %s "$tmp" 2>/dev/null || echo 0)"
      if [ "$sz" = "$last" ]; then stable=$((stable + 1)); else stable=0; fi
      last="$sz"
      [ "$stable" -ge 3 ] && { echo "    mp4 写完：$tmp ($sz B)"; break; }
    fi
    sleep 1
    n=$((n + 1))
    if [ "$n" -ge "${VIDEO_TIMEOUT:-900}" ]; then echo "[warn] 等了 ${n}s 还没写完（超时）"; break; fi
  done
  rc=0
  kill "$pid" 2>/dev/null || true
  wait "$pid" || rc=$?

  if [ ! -s "$tmp" ]; then
    echo "[ERR] 没生成 $tmp；play 退出码=$rc，等了 ${n}s"
    echo "----- play 输出（$log 最后 60 行）-----"
    tail -60 "$log"
    echo "----------------------------------------"
    echo "最常见三种："
    echo "  1) --video 写法不对 → VIDEO_BOOL=1 再试（或直接 VIDEO_BACKEND=direct）"
    echo "  2) 无 DISPLAY 时 viser 停在等连接、一步都不走 → VIDEO_BACKEND=direct"
    echo "  3) 显存被同时跑的训练占满 → 停训练或换卡"
    return 1
  fi
  run_tag="$(basename "$(dirname "$pt")" | tr -cd 'A-Za-z0-9._-')"
  dest="$HOME/squat_${which}_${run_tag}_$(basename "$pt" .pt).mp4"
  cp -f "$tmp" "$dest"
  echo "[OK] mp4 已导出：$dest"
}

case "$MODE" in
  smoke) smoke ;;
  down)  check_tasks; train_one down ;;
  up)    check_tasks; train_one up ;;
  hold)  check_tasks; train_one hold_squat; train_one hold_stand ;;
  hold-squat) check_tasks; train_one hold_squat ;;
  hold-stand) check_tasks; train_one hold_stand ;;
  play)
    check_tasks
    case "${2:-}" in
      down|up|hold-squat|hold-stand)
        play_one "${2//-/_}" ;;
      *) echo "用法：play down | play up | play hold-squat | play hold-stand"; exit 2 ;;
    esac
    ;;
  video)
    check_tasks
    case "${2:-}" in
      down|up|hold-squat|hold-stand)
        video_one "${2//-/_}" ;;
      *) echo "用法：video down | video up | video hold-squat | video hold-stand"; exit 2 ;;
    esac
    ;;
  all)
    check_tasks
    train_one down
    train_one up
    train_one hold_squat
    train_one hold_stand
    ;;
  *) echo "未知参数：$MODE（可用 smoke / down / up / hold / hold-squat / hold-stand / play / video / all）"
     exit 2 ;;
esac

echo
echo "==> 完成。回放导出 mp4（默认 direct 后端，不需要 DISPLAY）：bash scripts/run_squat_train.sh video down"
echo "    （保持任务默认录 120 s：VIDEO_STEPS=6000 bash scripts/run_squat_train.sh video hold-squat）"
echo
echo "    完整日志：~/train_squat_<mode>.log（训练过程中一直实时写入）"
echo "    训练中另开终端实时看逐轮指标（grep 必须带 --line-buffered，否则又会被缓冲）："
echo "    tail -F ~/train_squat_down.log | grep --line-buffered -E 'Learning iteration|Mean reward|Mean episode length|Metrics/'"
echo
echo "    训完看指标（把 down 换成 up / hold_squat / hold_stand 即可）："
echo "    grep -o 'Metrics/traj_err_rms_leg: [0-9.]*' ~/train_squat_down.log | tail -5"
echo "    grep -o 'Metrics/sym_err_rad: [0-9.]*'     ~/train_squat_down.log | tail -5"
echo "    grep -o 'Metrics/base_xy: [0-9.]*'         ~/train_squat_down.log | tail -5"
echo "    grep -o 'Metrics/base_yaw_deg: [0-9.]*'    ~/train_squat_down.log | tail -5"
echo "    grep -o 'Metrics/arm_leg_touch: [0-9.]*'   ~/train_squat_down.log | tail -5"
echo "    grep -o 'Metrics/joint_speed: [0-9.]*'     ~/train_squat_hold_squat.log | tail -5"
echo "    .venv/bin/tensorboard --host 0.0.0.0 --port 6006 --logdir logs/rsl_rl/elf3_squat_down  （无此命令：uv pip install --python .venv/bin/python tensorboard）"
