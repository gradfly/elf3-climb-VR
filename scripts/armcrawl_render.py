"""前臂 + 膝盖四点支撑匍匐：渲染静态核对表与周期 GIF。

    python scripts/armcrawl_render.py                # 静态表 + GIF
    python scripts/armcrawl_render.py --sheet-only
    python scripts/armcrawl_render.py --contact-scale 0.05   # 接触力箭头缩放

## 必须避开的坑（逐条）

1. **必须 `mujoco.mj_forward(m, d)`**，不能用 `mj_kinematics`+`mj_comPos` ——
   否则定位光 `d.light_xpos` 不更新、**画面暗一半**（实测整帧 mean 79 vs 222）。
   `squat_replay.py:206-208` 已注释此坑；**`render_prone_preview.py:87-88,110-111` 踩了它**。
   IK 内部用 mj_kinematics 即可（快），渲染前调一次 mj_forward。

2. **`m.site_rgba[:, 3] = 0.0`** —— 出生点 site 不透明会渲染成纯黑椭圆
   （实测差异 3295 px）。所有现成脚本都这么做。

3. **`make_cam` 的 `el` 负值 = 俯视**（el=+30 相机钻到地下，整帧 mean 90）。
   `campos = lookat + d·(−cos az, −sin az, sin el)`：
   az=180 站在 +x（机器人正前方/头侧），az=90 站在 −y（右侧）。

4. **`mujoco.Renderer(m, height, width)`** —— 顺序是 (高, 宽)，写反不报错但画面拉伸。

5. **`d.ncon` 只有 `mj_forward`/`mj_step` 后有效** —— 接触点/接触力渲染前必须 forward。

6. 接触力箭头长度由 `m.vis.scale.contactwidth / contactheight`（默认 0.3）控制，
   100 N 量级可能过长或过短，**先出单帧目视再调**。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armcrawl_pose import ArmKin, OUT, LAUNCH  # noqa: E402

sys.path.insert(0, str(LAUNCH))
import crab_replay as CR  # noqa: E402

# 4 视角：(az, el, 标签, 看什么)
VIEWS = [
    (115.0, -30.0, "3/4", "整体姿态"),
    (90.0, -16.0, "正侧", "前臂贴地 / 躯干离地"),
    (90.0, -75.0, "俯视", "四点支撑矩形"),
    (180.0, -20.0, "正面", "左右对称 / 间距"),
]


def _font(size: int):
    for p in (r"C:\Windows\Fonts\msyh.ttc",
              "/System/Library/Fonts/PingFang.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def make_options() -> mujoco.MjvOption:
    """渲染选项全开：碰撞胶囊 + 接触点 + 接触力。"""
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    opt.geomgroup[3] = 1        # 碰撞胶囊（group 3，实测 scene.ngeom 36 -> 73）
    opt.sitegroup[:] = 0        # site 全关（出生点）
    opt.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTPOINT)] = 1
    opt.flags[int(mujoco.mjtVisFlag.mjVIS_CONTACTFORCE)] = 1
    opt.flags[int(mujoco.mjtVisFlag.mjVIS_JOINT)] = 0
    opt.flags[int(mujoco.mjtVisFlag.mjVIS_ACTUATOR)] = 0
    return opt


def contact_summary(kin: ArmKin) -> tuple[str, dict]:
    """按部位汇总接触法向力。"""
    rows = kin.contact_table()
    agg = {"前臂": 0.0, "脚掌内侧": 0.0, "膝": 0.0, "躯干": 0.0, "其它": 0.0}
    for c in rows:
        nm = c["geom"]
        if "elbow_y" in nm:
            agg["前臂"] += c["Fn_N"]
        elif "_foot" in nm:
            agg["脚掌内侧"] += c["Fn_N"]
        elif "hip_z_2" in nm:
            agg["膝"] += c["Fn_N"]
        elif "torso" in nm or "waist" in nm:
            agg["躯干"] += c["Fn_N"]
        else:
            agg["其它"] += c["Fn_N"]
    txt = "  ".join(f"{k}={v:.0f}N" for k, v in agg.items() if v > 0)
    return (txt or "无接触"), agg


def render_sheet(kin: ArmKin, qpos: np.ndarray, out: Path,
                 W: int = 640, H: int = 400, dist: float = 1.9) -> Path:
    """4 视角 × 1 姿态的 2x2 核对表。"""
    opt = make_options()
    r = mujoco.Renderer(kin.m, H, W)          # 注意 (height, width)
    rows, cols = 2, 2
    lab_h = 56
    sheet = Image.new("RGB", (cols * W, rows * (H + lab_h)), "white")
    dr = ImageDraw.Draw(sheet)
    f1, f2 = _font(16), _font(13)

    kin.d.qpos[:] = qpos
    kin.full_fwd()                            # 必须 forward（光 + 接触）
    zf = kin.zmin("l_elbow_y_collision")
    zw = kin.zmin("l_wrist_z_collision")
    z2 = kin.zmin("l_shoulder_z_2_collision")
    ztoe = kin.foot_inner_contact("l")[0][2]
    zk = kin.zmin("l_hip_z_2_collision")
    zt = kin.zmin("torso_collision")
    tilt = np.degrees(np.arcsin(min(1.0, kin.axis_z("l_elbow_y_collision"))))
    ctxt, _ = contact_summary(kin)

    for i, (az, el, tag, what) in enumerate(VIEWS):
        cam = CR.make_cam(lookat=kin.d.xpos[kin.torso], dist=dist, az=az, el=el)
        r.update_scene(kin.d, camera=cam, scene_option=opt)
        img = Image.fromarray(r.render())
        x0, y0 = (i % cols) * W, (i // rows) * (H + lab_h)
        sheet.paste(img, (x0, y0 + lab_h))
        dr.text((x0 + 8, y0 + 4), f"[{tag}] {what}   az={az:.0f} el={el:.0f}",
                fill="black", font=f1)
        dr.text((x0 + 8, y0 + 26),
                f"前臂{zf * 1000:+.1f} θ{tilt:.1f}° 腕球{zw * 1000:+.1f} "
                f"上臂2{z2 * 1000:+.1f} 脚掌内侧{ztoe * 1000:+.1f} 膝{zk * 1000:+.1f} "
                f"躯干{zt * 1000:+.1f}mm",
                fill="black", font=f2)
        dr.text((x0 + 8, y0 + 42), f"接触力(软接触伪影): {ctxt}",
                fill=(120, 60, 0), font=f2)
    r.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def render_gif(kin: ArmKin, qpos: np.ndarray, dt: float, out: Path,
               every: int = 2, W: int = 640, H: int = 360,
               az: float = 115.0, el: float = -30.0, dist: float = 1.9) -> Path:
    """跟随基座的周期 GIF。"""
    opt = make_options()
    r = mujoco.Renderer(kin.m, H, W)
    frames = []
    for i in range(0, len(qpos), every):
        kin.d.qpos[:] = qpos[i]
        kin.full_fwd()                        # 必须 forward
        cam = CR.make_cam(lookat=kin.d.xpos[kin.torso], dist=dist, az=az, el=el)
        cam.lookat[2] -= 0.05                 # 照 squat_replay.py:210-211
        r.update_scene(kin.d, camera=cam, scene_option=opt)
        frames.append(Image.fromarray(r.render()).convert(
            "P", palette=Image.ADAPTIVE, colors=128))
    r.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=int(dt * every * 1000), loop=0, optimize=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="四点支撑匍匐：渲染核对表与 GIF")
    ap.add_argument("--pose", default=str(OUT / "p2_pose.npz"))
    ap.add_argument("--cycle", default=str(OUT / "p2_cycle.npz"))
    ap.add_argument("--sheet-only", action="store_true")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--contact-scale", type=float, default=None,
                    help="接触力箭头缩放（写 m.vis.scale.contactheight/contactwidth）")
    args = ap.parse_args()

    kin = ArmKin()
    kin.m.site_rgba[:, 3] = 0.0               # 出生点黑椭圆
    if args.contact_scale is not None:
        kin.m.vis.scale.contactheight = args.contact_scale
        kin.m.vis.scale.contactwidth = args.contact_scale
        print(f"[接触力箭头] contactheight/contactwidth = {args.contact_scale}")

    OUT.mkdir(parents=True, exist_ok=True)

    pp = Path(args.pose)
    if pp.is_file():
        q = np.load(pp, allow_pickle=True)["qpos"]
        p = render_sheet(kin, q, OUT / "p2_static_sheet.png")
        print(f"-> {p}")
    else:
        print(f"[跳过] 找不到 {pp}，先跑 scripts/armcrawl_cycle.py")

    if args.sheet_only:
        return 0

    cp = Path(args.cycle)
    if cp.is_file():
        z = np.load(cp, allow_pickle=True)
        p = render_gif(kin, z["qpos"], float(z["dt"]), OUT / "p2_cycle.gif",
                       every=args.every)
        print(f"-> {p}  {len(range(0, len(z['qpos']), args.every))} 帧")
        # 俯视版：四支撑点与交替推进一眼可见
        p2 = render_gif(kin, z["qpos"], float(z["dt"]), OUT / "p2_cycle_top.gif",
                        every=args.every, az=90.0, el=-78.0, dist=2.4)
        print(f"-> {p2}  俯视")
        # 正侧版：看上臂垂直 + 摆动相小臂上翘越过支撑臂
        p3 = render_gif(kin, z["qpos"], float(z["dt"]), OUT / "p2_cycle_side.gif",
                        every=args.every, az=90.0, el=-12.0, dist=1.7)
        print(f"-> {p3}  正侧（看小臂上翘）")
    else:
        print(f"[跳过] 找不到 {cp}，先跑 scripts/armcrawl_cycle.py 生成 p2_cycle.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
