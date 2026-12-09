"""把 elf3 注册进 Holosoma 的 retargeting 配置（幂等，可反复运行）。

用途：OmniRetarget（amazon-far/holosoma）原生只认 g1/t1。本脚本按 2026-12-09
从 upstream main 读到的真实源码，最小改动注册 `robot_type="elf3"`：

  1. config_types/robot.py
     - `_ROBOT_DEFAULTS` 加 elf3（robot_dof=29, robot_height=1.03）
     - `_foot_sticking_links()` 加 elf3 分支（脚端 link）
  2. config_types/data_type.py
     - `JOINTS_MAPPINGS` 加 ("lafan","elf3")（Spine1 单锚点，22 键）

只改这两处；`_manual_lb/ub/cost`、`_nominal_tracking_indices` 对未知 robot_type
已有安全默认（空 dict / 空 array），无需改。

用法：
    python scripts/patch_holosoma_elf3.py --holosoma ~/holosoma
    # 或只指向 config_types 目录（便于没 clone 全仓库时先验证补丁）：
    python scripts/patch_holosoma_elf3.py --config-types ~/holosoma_config_types

默认 dry-run 只打印将要改什么；加 --apply 才真正写文件（写前自动备份 .bak）。
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

# 与 upstream robot.py:19-22 / data_type.py:177 的真实源码逐字匹配
_DEFAULTS_ANCHOR = '''    "t1": {"robot_dof": 23, "robot_height": 1.2, "object_name": "ground"},
}'''
_DEFAULTS_NEW = '''    "t1": {"robot_dof": 23, "robot_height": 1.2, "object_name": "ground"},
    "elf3": {"robot_dof": 29, "robot_height": 1.03, "object_name": "ground"},
}'''

_FOOT_ANCHOR = '''        raise ValueError(f"Invalid robot type: {self.robot_type}")

    FOOT_STICKING_LINKS = property('''
_FOOT_NEW = '''        if self.robot_type == "elf3":
            return ["l_ankle_x_link", "r_ankle_x_link"]
        raise ValueError(f"Invalid robot type: {self.robot_type}")

    FOOT_STICKING_LINKS = property('''

_MAP_ANCHOR = '''    ("lafan", "g1"): {'''
_MAP_NEW = '''    ("lafan", "elf3"): {
        # Spine1 作骨盆/躯干基准；勿加 Hips（官方 g1/t1 映射均无 Hips 键）
        "Spine1": "torso_link",
        "LeftUpLeg": "l_hip_y_link",
        "RightUpLeg": "r_hip_y_link",
        # 2026-12-09 核 raw URDF：膝/肘 link 带 _y 轴后缀（不是 l_knee_link）
        "LeftLeg": "l_knee_y_link",
        "RightLeg": "r_knee_y_link",
        "LeftFoot": "l_ankle_y_link",
        "RightFoot": "r_ankle_y_link",
        "LeftToeBase": "l_ankle_x_link",
        "RightToeBase": "r_ankle_x_link",
        "LeftArm": "l_shoulder_x_link",
        "RightArm": "r_shoulder_x_link",
        "LeftForeArm": "l_elbow_y_link",
        "RightForeArm": "r_elbow_y_link",
        "LeftHand": "l_wrist_z_link",
        "RightHand": "r_wrist_z_link",
    },
    ("lafan", "g1"): {'''

ELF3_LINKS = (
    "torso_link", "l_hip_y_link", "r_hip_y_link", "l_knee_y_link", "r_knee_y_link",
    "l_ankle_y_link", "r_ankle_y_link", "l_ankle_x_link", "r_ankle_x_link",
    "l_shoulder_x_link", "r_shoulder_x_link", "l_elbow_y_link", "r_elbow_y_link",
    "l_wrist_z_link", "r_wrist_z_link",
)


def _resolve_dir(args) -> Path:
    if args.config_types:
        return Path(args.config_types).expanduser().resolve()
    root = Path(args.holosoma).expanduser().resolve()
    return root / "src/holosoma_retargeting/holosoma_retargeting/config_types"


def _patch_one(path: Path, anchor: str, new: str, tag: str, apply: bool) -> bool:
    if not path.is_file():
        print(f"[ERR] 找不到 {path}")
        return False
    # 注意换行符：以读到的原文为准，避免把 LF 写成 CRLF
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    a = anchor.replace("\n", nl)
    n = new.replace("\n", nl)
    if '"elf3"' in text and ("elf3_29dof" not in text):
        # 粗略判断已打过补丁：robot.py 有 elf3 defaults，data_type.py 有 elf3 mapping
        if tag in text:
            print(f"[skip] {path.name}: 已有 elf3 注册（{tag}）")
            return True
    cnt = text.count(a)
    if cnt != 1:
        print(f"[ERR] {path.name}: 锚点出现 {cnt} 次（应为 1），拒绝盲改")
        return False
    print(f"[dry-run] {path.name}: 将插入 {tag}（锚点唯一）")
    if not apply:
        return True
    shutil.copy2(path, str(path) + ".bak")
    path.write_bytes(text.replace(a, n, 1).encode("utf-8"))
    print(f"[OK] {path.name} 已修改，备份 {path.name}.bak")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="注册 elf3 到 Holosoma retargeting 配置")
    ap.add_argument("--holosoma", default="~/holosoma", help="Holosoma 仓库根目录")
    ap.add_argument("--config-types", default=None, help="直接指向 config_types 目录")
    ap.add_argument("--apply", action="store_true", help="真正写文件（默认只 dry-run）")
    ap.add_argument("--check-urdf", default=None,
                    help="给一个 elf3 URDF 路径，先校验映射用到的 link 都存在")
    args = ap.parse_args()

    if args.check_urdf:
        urdf = Path(args.check_urdf).expanduser().read_text(encoding="utf-8")
        missing = [k for k in ELF3_LINKS if f'name="{k}"' not in urdf]
        if missing:
            print(f"[ERR] URDF 缺 link: {missing}")
            return 1
        print(f"[OK] URDF 含全部 {len(ELF3_LINKS)} 个映射目标 link")

    d = _resolve_dir(args)
    print(f"config_types: {d}")
    ok = True
    ok &= _patch_one(d / "robot.py", _DEFAULTS_ANCHOR, _DEFAULTS_NEW,
                     '"elf3": {"robot_dof": 29', args.apply)
    ok &= _patch_one(d / "robot.py", _FOOT_ANCHOR, _FOOT_NEW,
                     'if self.robot_type == "elf3"', args.apply)
    ok &= _patch_one(d / "data_type.py", _MAP_ANCHOR, _MAP_NEW,
                     '("lafan", "elf3")', args.apply)
    if not args.apply:
        print("\n[dry-run] 未写任何文件；确认后加 --apply")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
