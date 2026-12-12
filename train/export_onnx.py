#!/usr/bin/env python3
"""把训练好的 checkpoint 导出为 ONNX 策略（爬楼 / 蹲起 / 保持任务通用）。

最省事的用法（在**仓库根目录**跑，需已装 mjlab 的 .venv）：

    # 蹲起四任务：自动找该实验目录下最新的完好 checkpoint
    .venv/bin/python train/export_onnx.py --squat down
    .venv/bin/python train/export_onnx.py --squat up
    .venv/bin/python train/export_onnx.py --squat hold-squat
    .venv/bin/python train/export_onnx.py --squat hold-stand

    # 爬楼（原来的用法不变）
    .venv/bin/python train/export_onnx.py \
        --task Elf3-Crab-Residual \
        --checkpoint logs/rsl_rl/elf3_crab/<run>/model_3000.pt \
        --out train/checkpoints/elf3_crab_residual.onnx

每次导出会同时写一份同名 `.json` 契约文件：观测项拼接顺序与总维度、
动作语义、参考表路径/帧数/控制周期、数值对拍结果。真机侧按它拼观测。
`--squat` 任务还会自动补写部署侧必需的 12 键 ONNX metadata（从 vendor 已验证
的 squat_down.onnx 取硬件参数，观测布局按本次 cfg 生成），无需再手工 stamp。

⚠️ 导出的 ONNX **输出是 29 维残差动作，不是关节目标**。
   蹲起/保持任务必须自己复现 `q_target = q_ref + scale * clip(a)`，
   并维护 20 ms 参考帧计数器 —— 详见 docs/squat_rl_training.md §6 / §7。

为什么有 torch 直出兜底
------------------------
rsl_rl 版本的 `runner.export_policy_to_onnx` 时有时无（方法名还从
`export_policy_as_onnx` 改过）。所以默认 `--engine auto` 先试 runner 自带导出，
失败就用 `runner.alg.actor` 走 `torch.onnx.export`。服务器上
`runner.alg.actor` 已经把 obs 归一化模块包在图里（见 diagnose_policy.py 的
「归一化统计量体检」），导它不会丢 running mean/var。
导出后用 onnxruntime 与「导出同源的模块」做一次数值对拍，
不一致直接报错 —— 一个能加载但输出错误的 ONNX 比没有 ONNX 更危险。
不对拍 `get_inference_policy()`：旧版 rsl_rl 的推理路径在 PyTorch 2.9 下会抛
`IndexError: too many indices for tensor of dimension 2`，详见 _verify_policy_module。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REF_TABLE = REPO / "train/assets/ref_tables/squat_ref_v1.npz"
CRAWL_OMNI_REF_TABLE = REPO / "train/assets/ref_tables/crawl_omni_ref_v1.npz"
ARMCRAWL_REF_TABLE = REPO / "train/assets/ref_tables/armcrawl_ref_v1.npz"

# mode -> (任务 ID, 实验目录, 参考表 key, 冻结帧)
# 与 scripts/export_squat_video.py 的 MODES 保持一致，别改出两份不同的映射。
SQUAT_MODES = {
    "down":       ("Elf3-Squat-Down-Play",   "elf3_squat_down",        "down", None),
    "up":         ("Elf3-Squat-Up-Play",     "elf3_squat_up",          "up",   None),
    "hold-squat": ("Elf3-Squat-Hold-Play",   "elf3_squat_hold_squat",  "down", -1),
    "hold-stand": ("Elf3-Stand-Hold-Play",   "elf3_squat_hold_stand",  "down", 0),
}

# OmniRetarget 爬行三段（独立任务）：mode -> (任务 ID, 实验目录, 参考表 key, 冻结帧)
# 三段都无冻结帧（1 s 冻结尾已烘焙进参考表）。
CRAWL_OMNI_MODES = {
    "stand2crawl": ("Elf3-Crawl-Omni-Stand2Crawl-Play", "elf3_crawl_omni_stand2crawl", "stand2crawl", None),
    "crawl":       ("Elf3-Crawl-Omni-Crawl-Play",       "elf3_crawl_omni_crawl",       "crawl",       None),
    "crawl2stand": ("Elf3-Crawl-Omni-Crawl2Stand-Play", "elf3_crawl_omni_crawl2stand", "crawl2stand", None),
}

# armcrawl（手工 IK，0.40 m/s 脚掌内侧支撑）：单任务，无冻结帧
ARMCRAWL_MODES = {
    "armcrawl": ("Elf3-Armcrawl-Play", "elf3_armcrawl", "armcrawl", None),
    "stand2prone": ("Elf3-Stand2Prone-Play", "elf3_stand2prone", "stand2prone", None),
    "prone2stand": ("Elf3-Prone2Stand-Play", "elf3_prone2stand", "prone2stand", None),
    # 匍匐转向三模式（obs 136 维，多 heading_err sincos）
    "turn_straight": ("Elf3-Armcrawl-Straight-Play", "elf3_armcrawl_straight", "armcrawl_straight", None),
    "turn_left": ("Elf3-Armcrawl-Left-Play", "elf3_armcrawl_left", "armcrawl_left", None),
    "turn_right": ("Elf3-Armcrawl-Right-Play", "elf3_armcrawl_right", "armcrawl_right", None),
}

ACTOR_OBS_TERMS_NOTE = (
    "观测按 cfg.observations['actor'].terms 的字典顺序拼接；"
    "实际维度以本文件 obs_dim 为准，不确定时用 train/export_onnx.py 导出的契约核对"
)


# ---------------------------------------------------------------- 参数解析
def _latest_checkpoint(exp: str) -> str:
    """找该实验目录下最新 run 里迭代数最大的完好 checkpoint。"""
    root = REPO / "logs" / "rsl_rl" / exp
    if not root.is_dir():
        raise FileNotFoundError(
            f"没有实验目录 {root}。先在仓库根目录跑训练，或用 --checkpoint 指定路径。")

    def _best_in(d: Path):
        pts = []
        for p in d.glob("model_*.pt"):
            m = re.search(r"model_(\d+)\.pt$", p.name)
            # 训练被 kill 时正在写盘的 checkpoint 是空/截断文件，必须跳过
            if m and p.stat().st_size > 4096:
                pts.append((int(m.group(1)), p))
        return max(pts, key=lambda t: t[0])[1] if pts else None

    runs = sorted((p for p in root.iterdir() if p.is_dir()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for r in runs:
        hit = _best_in(r)
        if hit is not None:
            return str(hit)
    hits = [p for p in root.rglob("model_*.pt") if p.stat().st_size > 4096]
    if hits:
        return str(max(hits, key=lambda p: p.stat().st_mtime))
    raise FileNotFoundError(f"{root} 下没有完好的 model_*.pt（>4096 B）")


def _ref_info(key: str, freeze, table=None):
    """从烘焙表读出时长/帧数，避免契约里写死数字。

    `table` 默认蹲起表；Omni 爬行传入 crawl_omni_ref_v1.npz。
    """
    import numpy as np

    table = Path(table) if table is not None else REF_TABLE
    with np.load(table, allow_pickle=True) as d:
        z = d[f"{key}/z"]
        T = int(d[f"{key}/q"].shape[0])
        dt = float(d[f"{key}/dt"])
        z0, z1 = float(z[0]), float(z[-1])
        f = None if freeze is None else int(freeze) % T
        z_hold = round(float(z[f]), 4) if f is not None else None
        xy = d[f"{key}/xy"] if f"{key}/xy" in d else None
        x0, x1 = ((round(float(xy[0, 0]), 4), round(float(xy[-1, 0]), 4))
                  if xy is not None else (None, None))
    return {
        "table": str(table.relative_to(REPO)).replace("\\", "/"),
        "traj_key": key,
        "frames": T,
        "dt": dt,
        "duration_s": round((T - 1) * dt, 4),
        "freeze_frame": f,
        "z_start": round(z0, 4),
        "z_end": round(z1, 4),
        # 冻结任务真正要保持的高度是这一帧，不是 z_end（末帧是极限蹲 0.523）
        "z_frozen": z_hold,
        # 爬行段有水平位移；蹲起表为 None（原地动作）
        "x_start": x0,
        "x_end": x1,
    }


def _resolve(args):
    if args.squat:
        task, exp, key, freeze = SQUAT_MODES[args.squat]
        tag = args.squat.replace("-", "_")
        out = Path(args.out) if args.out else REPO / "logs/export" / f"squat_{tag}.onnx"
        ckpt = args.checkpoint or _latest_checkpoint(exp)
        return task, out, ckpt, {"mode": args.squat, "exp": exp,
                                 "ref": _ref_info(key, freeze)}
    if args.crawl_omni:
        task, exp, key, freeze = CRAWL_OMNI_MODES[args.crawl_omni]
        out = (Path(args.out) if args.out
               else REPO / "logs/export" / f"crawl_omni_{args.crawl_omni}.onnx")
        ckpt = args.checkpoint or _latest_checkpoint(exp)
        return task, out, ckpt, {"mode": f"crawl_omni_{args.crawl_omni}",
                                 "exp": exp, "crawl_omni": True,
                                 "ref": _ref_info(key, freeze, CRAWL_OMNI_REF_TABLE)}
    if args.armcrawl_s2p and not args.armcrawl:
        args.armcrawl = "stand2prone"
    if args.armcrawl:
        task, exp, key, freeze = ARMCRAWL_MODES[args.armcrawl]
        out = (Path(args.out) if args.out
               else REPO / "logs/export" / f"armcrawl_{args.armcrawl}.onnx")
        ckpt = args.checkpoint or _latest_checkpoint(exp)
        return task, out, ckpt, {"mode": f"armcrawl_{args.armcrawl}",
                                 "exp": exp, "armcrawl": True,
                                 "s2p": (key == "stand2prone"),
                                 "p2s": (key == "prone2stand"),
                                 "turn_mode": (key.split("_", 1)[1]
                                               if key.startswith("armcrawl_") else None),
                                 "ref": _ref_info(key, freeze, ARMCRAWL_REF_TABLE)}
    out = Path(args.out) if args.out else REPO / "logs/export/elf3_crab_policy.onnx"
    if not args.checkpoint:
        raise ValueError("非 --squat/--crawl-omni 模式必须给 --checkpoint")
    return args.task, out, args.checkpoint, None


# ---------------------------------------------------------------- runner 兼容层
def _build_runner(runner_cls, wrapped, rl_cfg, out: Path, device: str):
    """服务器版 mjlab 用 3 参构造；旧 rsl_rl 用 (env, cfg, log_dir, device)。"""
    agent_cfg = asdict(rl_cfg)
    try:
        return runner_cls(wrapped, agent_cfg, device=device)
    except TypeError as e:
        print(f"[warn] runner 3 参构造失败（{e!r}），退回 rsl_rl 4 参签名")
        return runner_cls(wrapped, agent_cfg, str(out.parent), device)


def _load_ckpt(runner, ckpt: str, device: str) -> None:
    """三种 load 签名都见过：mjlab 自定义 / play.py 标准 / 最简。"""
    attempts = (
        ("load_cfg/strict", lambda: runner.load(
            str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)),
        ("map_location", lambda: runner.load(str(ckpt), map_location=device)),
        ("minimal", lambda: runner.load(str(ckpt))),
    )
    for label, call in attempts:
        try:
            call()
            print(f"[OK] 载入 checkpoint（{label}）：{ckpt}")
            return
        except Exception as e:                                  # noqa: BLE001
            print(f"[warn] load({label}) 失败：{e!r}")
    raise RuntimeError(f"三种 runner.load 签名都失败：{ckpt}")


def _find_actor(runner):
    """返回推理用的 nn.Module。服务器版是 runner.alg.actor（含 obs 归一化）。"""
    import torch

    cands = (
        getattr(getattr(runner, "alg", None), "actor", None),
        getattr(getattr(getattr(runner, "alg", None), "actor_critic", None), "actor", None),
        getattr(getattr(getattr(runner, "alg", None), "policy", None), "actor", None),
        getattr(getattr(runner, "alg", None), "actor_critic", None),
    )
    for m in cands:
        if isinstance(m, torch.nn.Module):
            return m
    return None


def _verify_policy_module(runner, obs_dim: int, device: str):
    """返回 (module, label)：与 ONNX 导出同源、且直接吃裸 tensor 的推理模块。

    ONNX 的输入契约是裸 tensor [1, obs_dim]，所以 reference 必须同时满足：
      ① 与导出用的是同一个模块 —— 否则对拍不过等于白做，甚至误报；
      ② 能吃裸 tensor —— 新版 rsl_rl 的 MLPModel.forward 吃 TensorDict，
         直接把 tensor 喂它会踩到 obs_group[seq] 那条索引路径。

    候选按导出路径的优先级排列：
      1. alg.get_policy().as_onnx() —— mjlab runner 自带导出用的就是它
      2. _find_actor(runner)        —— torch 直出兜底用的 actor

    明确弃用 runner.get_inference_policy()：
      旧版 rsl_rl 的推理包装在 PyTorch 2.9 下用 `obs_group[seq]`（list 索引）
      取观测维度，会抛 `IndexError: too many indices for tensor of dimension 2`；
      它和 ONNX 导出也不是同一个模块，拿它对拍本身就不可靠。
    """
    import torch

    alg = getattr(runner, "alg", None)

    def probe(mod, label):
        """试探模块能否吃裸 tensor；能吃就返回 (mod, label)，否则 None。"""
        if not isinstance(mod, torch.nn.Module):
            return None
        mod = mod.to(device).eval()
        with torch.no_grad():
            try:
                out = mod(torch.zeros(1, obs_dim, device=device))
            except Exception:                                   # noqa: BLE001
                return None
        if isinstance(out, (tuple, list)):
            out = out[0]
        if not hasattr(out, "shape"):
            return None
        return mod, label

    # 1. runner 自带导出路径：get_policy().as_onnx()（新版 mjlab/rsl_rl）
    get_policy = getattr(alg, "get_policy", None)
    if callable(get_policy):
        try:
            policy = get_policy()
            as_onnx = getattr(policy, "as_onnx", None)
            if callable(as_onnx):
                got = probe(as_onnx(), "alg.get_policy().as_onnx()")
                if got:
                    return got
        except Exception as e:                                  # noqa: BLE001
            print(f"[warn] get_policy().as_onnx() 探测失败：{e!r}")

    # 2. torch 直出路径：_find_actor()（导出时喂的就是裸 tensor）
    actor = _find_actor(runner)
    if actor is not None:
        got = probe(actor, "_find_actor()")
        if got:
            return got
    return None


# ---------------------------------------------------------------- 导出
def _export_runner(runner, out: Path) -> bool:
    """优先用 runner 自带导出；方法名/签名跨版本变过，逐个试。"""
    fn = None
    for name in ("export_policy_to_onnx", "export_policy_as_onnx"):
        cand = getattr(runner, name, None)
        if callable(cand):
            fn = cand
            print(f"[info] 使用 runner.{name}()")
            break
    if fn is None:
        have = [n for n in dir(runner) if "export" in n.lower() or "onnx" in n.lower()]
        print(f"[warn] runner 上没有导出方法；它有的是 {have} → 改走 torch 直出")
        return False

    for call in (
        lambda: fn(str(out.parent), filename=out.name),
        lambda: fn(str(out.parent), out.name),
        lambda: fn(str(out.parent)),
    ):
        try:
            call()
            if out.exists():
                return True
            alt = out.parent / "policy.onnx"
            if alt.exists():
                alt.rename(out)
                return True
        except Exception as e:                                  # noqa: BLE001
            print(f"[warn] runner 导出调用失败（{e!r}），试下一个签名")
    print("[warn] runner 导出没产出目标文件 → 改走 torch 直出")
    return False


def _export_torch(runner, obs_dim: int, out: Path, device: str) -> None:
    import torch

    actor = _find_actor(runner)
    if actor is None:
        raise RuntimeError("找不到 runner 里的 actor 模块，无法 torch.onnx.export；"
                           "可试 --engine runner 或检查 mjlab 版本")
    actor.eval()
    dummy = torch.zeros(1, obs_dim, device=device)
    with torch.no_grad():
        probe = actor(dummy)
    if isinstance(probe, (tuple, list)):
        class _First(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(x)[0]

        actor = _First(actor).eval()
        print("[info] actor 返回 tuple，导出时只取第 0 项（确定性动作均值）")

    torch.onnx.export(
        actor, dummy, str(out),
        input_names=["obs"], output_names=["actions"],
        opset=17, do_constant_folding=True,
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    )
    print(f"[OK] torch.onnx.export 完成：{out}")


def _verify(out: Path, obs_dim, runner, device: str) -> dict:
    """用 onnxruntime 与「导出同源模块」对拍，防止导出到错的模块/丢归一化。"""
    try:
        import numpy as np
        import onnxruntime as ort
        import torch
    except ImportError as e:
        print(f"[warn] 缺 {e.name}，跳过数值对拍；"
              f"建议 .venv/bin/pip install onnx onnxruntime")
        return {"verified": False, "reason": f"缺依赖：{e.name}"}

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = list(inp.shape)
    declared = shape[-1] if shape else None
    if obs_dim and isinstance(declared, int) and declared != obs_dim:
        return {"verified": False,
                "reason": f"ONNX 输入维度 {declared} != 训练观测 {obs_dim}"}
    print(f"[OK] ONNX 输入 {inp.name} {shape}，输出 "
          f"{[(o.name, list(o.shape)) for o in sess.get_outputs()]}")
    if not isinstance(obs_dim, int) and not isinstance(declared, int):
        return {"verified": False, "reason": "对拍异常：拿不到确定的观测维度"}

    try:
        # reference 必须与 ONNX 同源：旧版用 get_inference_policy() 在 torch 2.9
        # 下会抛 too many indices（obs_group[seq]），且与导出模块不一致。
        ref = _verify_policy_module(runner, obs_dim or declared, device)
        if ref is None:
            return {"verified": False,
                    "reason": "对拍异常：找不到能吃裸 tensor 的同源推理模块"
                              "（get_policy().as_onnx() 与 _find_actor() 都不可用）"}
        policy, label = ref
        print(f"[info] 对拍 reference = {label}")
        rng = np.random.default_rng(0)
        x_np = rng.normal(0, 1, (1, obs_dim or declared)).astype("float32")
        x = torch.as_tensor(x_np, device=device)
        with torch.no_grad():
            ref_out = policy(x)
        if isinstance(ref_out, (tuple, list)):
            ref_out = ref_out[0]
        ref_np = ref_out.detach().float().cpu().numpy()
        got_np = np.asarray(sess.run(None, {inp.name: x_np})[0], dtype="float32")
        err = float(np.max(np.abs(ref_np - got_np)))
        print(f"[info] 数值对拍 max|Δ| = {err:.3e}")
        return {"verified": err <= 1e-4, "max_abs_err": err,
                "reason": None if err <= 1e-4 else
                "输出对不上：多半是导到了不含 obs 归一化的模块，或 actor 选错"}
    except Exception as e:                                      # noqa: BLE001
        print(f"[warn] 数值对拍没跑成（{e!r}），只做了维度检查")
        return {"verified": False, "reason": f"对拍异常：{e!r}"}


# ---------------------------------------------------------------- 部署 metadata
# 部署侧 mods/com.bxi.squat_actions/squat_residual_policy.py 构造期就要读 12 键
# metadata（joint_names / default / kp / kd / action_scale / observation_*），
# 缺任何一个都直接 ValueError。runner 与 torch 两条导出路径都不带 metadata，必须补写。
#
# ⚠️ 硬件参数必须从 vendor 里已验证的 ONNX 模板复制，不能用 robot_cfg.py 的常量生成：
#    metadata 的 default_joint_pos 踝关节是 -0.3（部署基准，与 squat_ref_v1 一致），
#    而 robot_cfg.DEFAULT_JOINT_POS 是 0.0（训练 reset 基准），两者不是同一个量。
#    模板指向 squat_down.onnx（不会被重导覆盖）；只取硬件键，观测键按本次导出动态生成。
DEPLOY_META_TEMPLATE = (
    REPO / "sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/mods/"
    "com.bxi.squat_actions/assets/squat_down.onnx"
)
# 从模板复制的硬件键（值必须与已验证的部署资产逐字节一致）
META_HARDWARE_KEYS = (
    "joint_names", "default_joint_pos", "joint_stiffness", "joint_damping",
    "action_scale", "command_names", "run_path",
)
# 与部署侧 squat_residual_policy.py 的 _TERM_SIZES 保持一致
OBS_TERM_SIZES = {
    "base_lin_vel": 3, "base_ang_vel": 3, "projected_gravity": 3,
    "joint_pos": 31, "joint_vel": 31, "actions": 29,
    "traj_joint_err": 29, "traj_height_err": 1, "traj_progress": 2,
    # Omni 爬行新增：基座水平位置误差 [B,2]（蹲起/保持任务不用）
    "traj_xy_err": 2,
    # 匍匐转向新增：机体航向 vs 参考航向误差 sincos [B,2]（转向任务 obs 136 维）
    "heading_err": 2,
}


def _stamp_deploy_metadata(out: Path, obs_terms: list[str], mode: str) -> None:
    """把部署侧需要的 12 键 metadata 写进蹲起 ONNX（只补元数据，图本身不动）。"""
    try:
        import onnx
    except ImportError as e:
        raise RuntimeError("蹲起 ONNX 必须带 metadata，但缺 onnx 库：.venv/bin/pip install onnx") from e
    if not DEPLOY_META_TEMPLATE.exists():
        raise RuntimeError(f"metadata 模板不存在：{DEPLOY_META_TEMPLATE}")
    if not obs_terms:
        raise RuntimeError("拿不到 actor 观测顺序，无法写 metadata；"
                           "检查 env_cfg.observations['actor'].terms")
    unknown = [t for t in obs_terms if t not in OBS_TERM_SIZES]
    if unknown:
        raise RuntimeError(f"观测项不在部署侧 _TERM_SIZES 里：{unknown}")

    tpl = {p.key: p.value for p in onnx.load(str(DEPLOY_META_TEMPLATE)).metadata_props}
    missing = [k for k in META_HARDWARE_KEYS if k not in tpl]
    if missing:
        raise RuntimeError(f"metadata 模板缺键：{missing}")

    # 观测相关 5 键按本次训练的实际观测项生成（hold 重训后是 6 项 126 维，
    # down/up 仍是 9 项 132 维），不再依赖模板里的旧观测布局。
    n = len(obs_terms)
    md = {k: tpl[k] for k in META_HARDWARE_KEYS}
    md.update({
        "observation_names": ",".join(obs_terms),
        "observation_terms_clip": ",".join(["-inf;inf"] * n),
        "observation_terms_flatten_history_dim": ",".join(["1.000"] * n),
        "observation_terms_history_length": ",".join(["0.000"] * n),
        "observation_terms_scale": ",".join(["1.000"] * n),
    })

    model = onnx.load(str(out))
    inp = model.graph.input[0]
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    expect = sum(OBS_TERM_SIZES[t] for t in obs_terms)
    if inp.name != "obs" or len(dims) != 2 or dims[1] != expect:
        raise RuntimeError(f"ONNX 输入 {inp.name} {dims} 与观测项 {obs_terms} "
                           f"(期望 {expect} 维) 不匹配")
    model.ClearField("metadata_props")
    for k, v in md.items():
        p = model.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(model, str(out))
    print(f"[OK] 写入部署 metadata：{len(md)} 键，观测 {n} 项 ({mode})")


def _override_default_joint_pos(out: Path, env) -> None:
    """用 env 里 entity 的真实 default 覆盖 metadata 的 default_joint_pos。

    模板里的 default_joint_pos 是 robot_cfg.DEFAULT_JOINT_POS（站立默认姿态），但
    armcrawl 三段的 `_set_init_pose` 把 `init_state.joint_pos` 覆盖成了**参考首帧**
    （俯卧姿态），mjlab 的 `joint_pos_rel(biased=True)` 减的是 entity 的 default，
    也就是参考首帧。两者相差约 2 rad —— 部署侧照 metadata 拼 joint_pos 会让策略
    完全失效（2026-12-12 本机闭环验证实测：只有用参考首帧做 default 才能站起）。
    """
    try:
        import onnx
        ent = env.scene["robot"]
        dj = ent.data.default_joint_pos[0].detach().float().cpu().numpy()
        names = list(getattr(ent, "joint_names", []) or [])
        model = onnx.load(str(out))
        for p in model.metadata_props:
            if p.key == "default_joint_pos":
                old = p.value
                p.value = ",".join(f"{float(v):.3f}" for v in dj)
                onnx.save(model, str(out))
                print(f"[OK] default_joint_pos 已改为 entity 实际 default（{len(dj)} 维，"
                      f"关节顺序 {len(names)} 个）")
                print(f"     旧值前 6：{', '.join(old.split(',')[:6])}")
                print(f"     新值前 6：{', '.join(f'{float(v):.3f}' for v in dj[:6])}")
                return
        print("[warn] metadata 里没有 default_joint_pos，跳过覆盖")
    except Exception as e:                                      # noqa: BLE001
        print(f"[warn] default_joint_pos 覆盖失败（{e!r}）；部署侧请改用参考首帧做 default")


def _write_contract(out: Path, task: str, ckpt, obs_dim, obs_terms,
                    engine: str, squat, verify: dict,
                    crawl_omni=None, armcrawl=None) -> Path:
    d = {
        "task": task,
        "checkpoint": str(ckpt),
        "onnx": str(out),
        "engine": engine,
        "obs_dim": obs_dim,
        "obs_terms_order": obs_terms,
        "obs_note": ACTOR_OBS_TERMS_NOTE,
        "action_dim": 29,
        "verify": verify,
    }
    if armcrawl is not None:
        d["action_semantics"] = (
            "ONNX 输出是 29 维**残差**，不是关节角。"
            "部署侧：raw = clip(a, -clip_rad/scale, +clip_rad/scale) * residual_scale; "
            "q_target = q_ref(frame) + ACTION_SCALE_MAP * raw。"
            "clip_rad：腿 0.40 / 腰 0.20 / 臂 0.45 rad，顺序与 ACTION_SCALE_MAP 一致")
        d["reference"] = armcrawl["ref"]
        d["control_dt"] = armcrawl["ref"]["dt"]
        _turn = armcrawl.get("turn_mode")
        d["phase"] = (
            "站立→俯卧首帧过渡（prone2stand 逆运动，243 帧/4.86s）"
            if armcrawl.get("s2p") else
            "匍匐→站立两阶段过渡（2×提速，243 帧/4.86s）"
            if armcrawl.get("p2s") else
            f"匍匐转向-{_turn}（100 帧/1.98s，heading 观测 136 维）"
            if _turn else "匍匐爬行周期（100 帧/1.98s）")
        d["deploy_notes"] = [
            "单周期 100 帧 / 2.0 s，参考每周期前进 0.80 m（0.40 m/s）；"
            "每 20 ms 推进 1 帧，到 frames-1 停止推进",
            "脚掌内侧支撑：左 foot1/2/3、右 foot5/6/7；"
            "足底胶囊轴 |R22|≈0.40（脚尖顶地≈0.9）",
            "观测 134 维 = squat 的 132 维 + traj_xy_err(2)；"
            "拼接顺序必须按 observation_names metadata",
            "真机无 odom 时 traj_xy_err / base_lin_vel / traj_height_err 先填 0；"
            "但本任务靠 xy_track 学习推进，缺 odom 会退化成原地比划",
            "开环 mj_step rollout 实测训练增益后退 -0.066m/周期、"
            "增益×8 才 +0.237m/周期；该 checkpoint 必须配残差闭环使用",
            "触发摔倒不要 reset：冻结当前关节目标 + 阻尼下电（zero_torque, force=True）",
            "真机首跑 gain_scale=1.0（勿 0.3：策略在训练增益下学）",
        ]
        # 转向任务多 2 维 heading_err sincos → 136；其余 134。按实际观测项算。
        d["observation_dim"] = int(obs_dim)
        if _turn:
            d["turn_mode"] = _turn
            d["deploy_notes"].append(
                f"转向模式={_turn}：参考弧线半径 2m，一周期航向变化约 ±22.7°；"
                "部署侧须按 observation_names 拼 136 维（末尾 2 维 = heading_err sincos，"
                "由 IMU 航向 vs 参考 heading 算得，缺 IMU 航向时转向不成立）")
    elif crawl_omni is not None:
        d["action_semantics"] = (
            "ONNX 输出是 29 维**残差**，不是关节角。"
            "部署侧：raw = clip(a, -clip_rad/scale, +clip_rad/scale) * residual_scale; "
            "q_target = q_ref(frame) + ACTION_SCALE_MAP * raw。"
            "clip_rad：腿 0.40 / 腰 0.20 / 臂 0.45 rad（趴姿靠手撑起，臂余量必须放大），"
            "顺序与 ACTION_SCALE_MAP 一致")
        d["reference"] = crawl_omni["ref"]
        d["control_dt"] = crawl_omni["ref"]["dt"]
        d["deploy_notes"] = [
            "三段状态机：stand2crawl -> crawl -> crawl2stand -> normal（走路），"
            "段间帧计数清零、段间 x 已在参考表对齐",
            "每 20 ms 推进 1 帧，到 frames-1 停止推进；1 s 冻结尾已烘焙进参考表",
            "观测 134 维 = squat 的 132 维 + traj_xy_err(2)；"
            "拼接顺序必须按 observation_names metadata",
            "真机无 odom 时 traj_xy_err / base_lin_vel / traj_height_err 先填 0；"
            "若长回合漂移 > 0.5 m 需补 odom 或重训",
            "触发摔倒不要 reset：冻结当前关节目标 + 阻尼下电（zero_torque, force=True）",
            "真机首跑 gain_scale=1.0（勿 0.3：策略在训练增益下学，降增益是分布外）",
        ]
        d["observation_dim"] = 134
    elif squat:
        d["action_semantics"] = (
            "ONNX 输出是 29 维**残差**，不是关节角。"
            "部署侧：raw = clip(a, -clip_rad/scale, +clip_rad/scale) * residual_scale; "
            "q_target = q_ref(frame) + ACTION_SCALE_MAP * raw。"
            "clip_rad：腿 0.35 / 腰 0.15 / 臂 0.12 rad，顺序与 ACTION_SCALE_MAP 一致")
        d["reference"] = squat["ref"]
        d["control_dt"] = squat["ref"]["dt"]
        d["deploy_notes"] = [
            "切模式时把参考帧计数器清零，每 20 ms 推进 1 帧，到 frames-1 停止推进",
            "拼接 actor 观测时 traj_joint_err / traj_height_err / traj_progress "
            "都从参考表当前帧算",
            "freeze_frame 非 null 时全程用该帧，不推进，也不给 traj_progress",
            "触发摔倒终止不要 reset：冻结当前关节目标 + 阻尼下电",
        ]
    else:
        d["action_semantics"] = (
            "ONNX 输出是 29 维动作；按该任务的 action 项做 scale + default_offset "
            "后才得到关节目标（见 crab_replay.py 的残差模式）")
    p = out.with_suffix(".json")
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="导出 mjlab 策略为 ONNX + 观测契约")
    ap.add_argument("--task", default="Elf3-Crab-Stairs", help="任务 ID")
    ap.add_argument("--squat", choices=sorted(SQUAT_MODES), default=None,
                    help="蹲起/保持任务快捷方式（自动找最新 checkpoint）")
    ap.add_argument("--crawl-omni", choices=sorted(CRAWL_OMNI_MODES), default=None,
                    help="OmniRetarget 爬行三段快捷方式（自动找最新 checkpoint）")
    ap.add_argument("--armcrawl", choices=sorted(ARMCRAWL_MODES), default=None,
                    help="armcrawl 快捷导出：armcrawl=0.40m/s 爬行 / "
                         "stand2prone=站立→俯卧过渡（自动找最新 checkpoint）")
    ap.add_argument("--armcrawl-s2p", action="store_true",
                    help="等价于 --armcrawl stand2prone（向后兼容显式开关）")
    ap.add_argument("--checkpoint", default=None, help="model_XXXX.pt")
    ap.add_argument("--out", default=None, help="输出 .onnx 路径")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--engine", choices=("auto", "runner", "torch"), default="auto")
    ap.add_argument("--obs-dim", type=int, default=None,
                    help="拿不到 env.reset() 时手工给观测维度")
    ap.add_argument("--skip-verify", action="store_true", help="跳过数值对拍")
    ap.add_argument("--no-contract", action="store_true", help="不写 .json 契约")
    args = ap.parse_args()

    try:
        task, out, ckpt, squat = _resolve(args)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERR] {e}", file=sys.stderr)
        return 1
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        prev = out.with_name(out.stem + ".prev.onnx")
        out.replace(prev)                      # 防止导出失败却把旧文件当成新产物
        print(f"[info] 旧产物已挪到 {prev.name}")

    import mjlab.tasks.crab  # noqa: F401  触发任务注册
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(task, play=True)
    obs_terms = []
    try:
        obs_terms = list(env_cfg.observations["actor"].terms.keys())
    except Exception:                                          # noqa: BLE001
        pass
    base = ManagerBasedRlEnv(env_cfg, device=args.device)
    obs_dim = args.obs_dim
    if obs_dim is None:
        try:
            r = base.reset()
            o = r[0] if isinstance(r, tuple) else r
            obs_dim = int(o.shape[-1])
        except Exception as e:                                  # noqa: BLE001
            print(f"[warn] env.reset() 拿不到观测维度（{e!r}）；"
                  f"runner 导出不受影响，torch 导出需要 --obs-dim")
    print(f"[info] task={task}  obs_dim={obs_dim}  观测顺序={obs_terms}")

    rl_cfg = load_rl_cfg(task)
    wrapped = RslRlVecEnvWrapper(
        base, clip_actions=getattr(rl_cfg, "clip_actions", None))
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = _build_runner(runner_cls, wrapped, rl_cfg, out, args.device)
    _load_ckpt(runner, ckpt, args.device)

    engine = None
    if args.engine in ("auto", "runner"):
        if _export_runner(runner, out):
            engine = "runner"
        elif args.engine == "runner":
            print("[ERR] runner 导出失败（--engine runner 不允许回退）", file=sys.stderr)
            return 3
    if engine is None:
        if obs_dim is None:
            print("[ERR] torch 直出需要观测维度：加 --obs-dim <N>", file=sys.stderr)
            return 4
        try:
            _export_torch(runner, obs_dim, out, args.device)
        except Exception as e:                                  # noqa: BLE001
            print(f"[ERR] torch.onnx.export 失败：{e!r}", file=sys.stderr)
            return 4
        engine = "torch"

    if not out.exists():
        print(f"[ERR] 导出后没找到 {out}", file=sys.stderr)
        return 2
    print(f"[OK] 导出 {out} ({out.stat().st_size / 1024:.1f} KB)，engine={engine}")

    # 蹲起/保持 / Omni 爬行任务：runner/torch 导出都不带 metadata，
    # 补写部署侧必需的 12 键。必须在对拍前做，保证对拍的就是最终交付文件。
    if squat or args.crawl_omni or args.armcrawl:
        try:
            _stamp_deploy_metadata(out, obs_terms,
                                   (squat or {}).get("mode") or "generic")
        except Exception as e:                                  # noqa: BLE001
            print(f"[ERR] 部署 metadata 写入失败：{e}", file=sys.stderr)
            return 6
        # armcrawl 三段的 entity default 被 _set_init_pose 覆盖成参考首帧，
        # 模板里的 robot_cfg 常量不再适用（差约 2 rad），必须改写。
        if args.armcrawl:
            _override_default_joint_pos(out, base)

    verify = {"verified": None, "reason": "--skip-verify"}
    if not args.skip_verify:
        verify = _verify(out, obs_dim, runner, args.device)
        if verify.get("verified") is False and "缺依赖" not in str(verify.get("reason")) \
                and "对拍异常" not in str(verify.get("reason")):
            print(f"[ERR] 数值对拍没通过：{verify.get('reason')}；"
                  f"确认是误报可加 --skip-verify", file=sys.stderr)
            return 5

    # _resolve 在 crawl-omni 模式下把信息放在 squat 同名返回槽里（带 crawl_omni 标记）
    crawl_omni = squat if (squat and squat.get("crawl_omni")) else None
    armcrawl = squat if (squat and squat.get("armcrawl")) else None
    if obs_dim is None:
        # env.reset() 拿不到观测维度（armcrawl play env 在 --device cpu 下实测会失败）
        # 但 runner 导出已成功时，用 ONNX 声明的输入维度兜底，否则 _write_contract
        # 里 int(obs_dim) 直接 TypeError（2026-12-12 实测踩坑）。
        try:
            import onnxruntime as _ort
            _s = _ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            _sh = list(_s.get_inputs()[0].shape)
            if _sh and isinstance(_sh[-1], int):
                obs_dim = _sh[-1]
                print(f"[info] obs_dim 由 ONNX 输入维度兜底 = {obs_dim}")
        except Exception as e:                                  # noqa: BLE001
            print(f"[warn] ONNX 维度兜底失败（{e!r}）；契约 observation_dim 可能缺失")
    if not args.no_contract:
        cj = _write_contract(out, task, ckpt, obs_dim, obs_terms, engine,
                             None if (crawl_omni or armcrawl) else squat, verify,
                             crawl_omni=crawl_omni, armcrawl=armcrawl)
        print(f"[OK] 观测契约：{cj}")
    if armcrawl:
        if armcrawl.get("s2p"):
            print("[next] 过渡策略：按契约拼 134 维观测，174 帧/3.46s，"
                  "20 ms 帧计数；末端与 armcrawl 爬行参考首帧衔接，"
                  "真机切到爬行 checkpoint 继续")
        elif armcrawl.get("p2s"):
            print("[next] 起立策略：按契约拼 134 维观测，199 帧/3.98s，"
                  "两阶段（俯卧→预备→站立）；开环站不起来，必须配残差闭环")
        else:
            print("[next] 按契约拼 134 维观测（含 traj_xy_err），单周期 100 帧、"
                  " 20 ms 帧计数；真机必须配残差闭环，勿用开环直接下地")
    elif crawl_omni:
        print("[next] 按契约拼 134 维观测（含 traj_xy_err），三段状态机与"
              " 20 ms 帧计数见 docs/crawl_omni_hw_deploy.md")
    else:
        print("[next] 真机侧按契约拼观测；蹲起任务还要复现参考帧计数器与"
              " q_target = q_ref + scale * clip(a)，见 docs/squat_rl_training.md §7")
    return 0


if __name__ == "__main__":
    sys.exit(main())
