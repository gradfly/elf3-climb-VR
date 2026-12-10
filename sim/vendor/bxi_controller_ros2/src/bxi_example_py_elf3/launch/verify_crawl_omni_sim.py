"""本机 MuJoCo 闭环验证三份 OmniRetarget 爬行 ONNX（stand2crawl / crawl / crawl2stand）。

与 `verify_squat_sim.py` 的关系：结构照搬（同一 elf3_play.build_model <position> 执行器
路径 + CrawlOmniResidualPolicy.step() 残差后处理），但**摔倒判据完全重写**——趴姿不适用
蹲起的「躯干竖直倾角 > 60° / z < z_ref-0.15」，改为训练侧同款：

  * up 夹角：躯干 up = R^T·e_z（与参考表 up 同一约定），arccos(up·up_ref) > --angle-fall
  * 高度偏差：|z - z_ref| > --z-fall（参考高度本身很低，掉下去/飞起来都要抓）
  * 水平偏差：|xy - xy_ref| > --xy-fall（爬行段进度跟踪，对应训练 traj_xy_far）
  * 关节误差：qerr 只做诊断，不单独判摔倒（趴姿初始 q 误差天然较大）

用法（在 FW 目录下，或任意目录均可，脚本用 __file__ 定位）：
    python launch/verify_crawl_omni_sim.py                       # 三段连续 all（默认）
    python launch/verify_crawl_omni_sim.py --policy crawl        # 只跑爬行段
    python launch/verify_crawl_omni_sim.py --policy stand2crawl  # 只跑站立->趴姿
    python launch/verify_crawl_omni_sim.py --policy crawl2stand  # 只跑趴姿->站立
    python launch/verify_crawl_omni_sim.py --obs-mode train      # 喂仿真真值 odom/z/xy
    python launch/verify_crawl_omni_sim.py --viewer native       # 原生窗口看
    python launch/verify_crawl_omni_sim.py --record --gif out.gif

前置条件（缺一不可，脚本会明确报错）：
  1. mods/com.bxi.crawl_omni_actions/assets/ 下已有三份 ONNX + crawl_omni_ref_v1.npz
     （训练导出后由 export_onnx.py / build_crawl_omni_ref.py 产出）
  2. logs/export/crawl_omni_{stand2crawl,crawl,crawl2stand}.npz 存在（含完整 38 维 qpos）
     由 scripts/build_crawl_omni_parts.py 产出
  3. data/mujoco_simulation/elf3_prone.xml 含 torso_* 传感器（已核对）

关键一致性措施（与 verify_squat_sim.py 相同）：
  1. 用 elf3_prone.xml 平地场景，通过 elf3_play.build_model 换成 mjlab 训练同款内置
     <position kp kd>（kp/kd/action_scale/default 取 ONNX metadata）。
  2. 初始姿态用 build_crawl_omni_parts.py 输出的三段首帧 38 维 qpos——不要用
     q_ref+z 拼姿态（四元数符号/根节点位置错误会让趴姿开局就翻）。
  3. 残差后处理复用 CrawlOmniResidualPolicy.step()，不重写。
  4. 观测模式：
       --obs-mode deploy : 真机近似（base_lin_vel / traj_height_err / traj_xy_err 填 0）
       --obs-mode train  : 用仿真 torso_lin_vel / 基座 z / 基座 xy 覆盖那三项，
                           检验策略本身在训练分布下是否成立（真机无 odom 时这是上界）。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import mujoco

_FW = Path(__file__).resolve().parents[1]
_REPO = _FW.parents[4]
sys.path.insert(0, str(_FW))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # elf3_play 在 launch/

DATA = _FW / "data" / "mujoco_simulation"
ASSETS = _FW / "mods" / "com.bxi.crawl_omni_actions" / "assets"
REF = ASSETS / "crawl_omni_ref_v1.npz"
XML = DATA / "elf3_prone.xml"
SRC_DIR = _REPO / "logs" / "export"
MODES = ("stand2crawl", "crawl", "crawl2stand")


# ------------------------------------------------------------------ mod 加载
def _load_policy_module():
    """以合成包方式加载新 Mod 的适配层（不依赖 colcon / ROS）。"""
    def ensure(name):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m
        return sys.modules[name]

    for n in ("com", "com.bxi"):
        ensure(n)
    pkg = ensure("com.bxi.crawl_omni_actions")
    pkg.__path__ = [str(ASSETS.parent)]
    spec = importlib.util.spec_from_file_location(
        "com.bxi.crawl_omni_actions.crawl_omni_residual_policy",
        str(ASSETS.parent / "crawl_omni_residual_policy.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ 模型
def build_crawl_model(kp: np.ndarray, kd: np.ndarray, action_scale: np.ndarray,
                      default_pos: np.ndarray) -> mujoco.MjModel:
    """复用 elf3_play.build_model 生成 mjlab 等价模型（已验证的 <position> 执行器路径）。

    elf3_prone.xml 本就带 <include terrains/universal_test/prone_flat.xml>，用
    scene="plane" 让 build_model 把地形 include 换成一块纯平面（训练侧 _flat_terrain）。
    """
    import elf3_play as ep

    p = ep.TrainParams()
    p.stiffness = np.asarray(kp, dtype=np.float64)
    p.damping = np.asarray(kd, dtype=np.float64)
    p.action_scale = np.asarray(action_scale, dtype=np.float64)
    p.default_joint_pos = np.asarray(default_pos[:29], dtype=np.float64)
    p.source = "crawl-omni ONNX metadata"
    return ep.build_model(p, scene="plane", xml_path=XML, effort="derived")


# ------------------------------------------------------------------ 工具
def _up_body_world(data: mujoco.MjData, torso_bid: int) -> np.ndarray:
    """躯干 up = R^T·e_z，与参考表 up / 训练 _up_body 完全同一约定。

    data.xmat[bid] 是 world<-body 的 3x3（行主序），其第三行 = R^T·e_z。
    注意不要用第三列（R·e_z，body z 轴在世界指向）——蹲起脚本用的是第三列配合
    「竖直倾角」判据，趴姿不能沿用。
    """
    R = data.xmat[torso_bid].reshape(3, 3)
    return R[2, :].copy()


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    cos = float(np.clip(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9),
                        -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


# ------------------------------------------------------------------ 主逻辑
def main() -> int:
    ap = argparse.ArgumentParser(description="ELF3 三份爬行 ONNX 本机闭环验证")
    ap.add_argument("--policy", choices=[*MODES, "all"], default="all",
                    help="all=按 stand2crawl→crawl→crawl2stand 顺序连跑（默认）")
    ap.add_argument("--obs-mode", choices=["deploy", "train"], default="deploy",
                    help="deploy=真机近似(lin_vel/z/xy 填0)；train=仿真真值")
    ap.add_argument("--viewer", choices=["headless", "native"], default="headless")
    ap.add_argument("--record", action="store_true", help="离屏渲染 PNG 序列")
    ap.add_argument("--record-dir", default=None)
    ap.add_argument("--gif", default=None, help="输出 GIF（需 pillow）")
    ap.add_argument("--gain-scale", type=float, default=1.0,
                    help="kp/kd 统一缩放；真机首跑必须 1.0（默认），不要 0.3")
    ap.add_argument("--render-every", type=int, default=5)
    ap.add_argument("--diag-every", type=int, default=0,
                    help=">0 时每 N 步打印 z/up/xy/q 误差（调试用）")
    ap.add_argument("--angle-fall", type=float, default=45.0,
                    help="躯干 up 相对参考 up 夹角摔倒阈值（度）；999 可关闭")
    ap.add_argument("--z-fall", type=float, default=0.30,
                    help="基座 z 偏离参考的摔倒阈值（米）")
    ap.add_argument("--xy-fall", type=float, default=0.50,
                    help="基座 xy 偏离参考的摔倒阈值（米）；设 999 或 --no-xy-fall 可关闭")
    ap.add_argument("--no-xy-fall", action="store_true",
                    help="关闭 xy 摔倒判据（deploy 无 odom 长回合会漂，仅看姿态时用）")
    ap.add_argument("--src-dir", default=str(SRC_DIR),
                    help=f"三段源 qpos npz 目录（默认 {SRC_DIR}）")
    ap.add_argument("--ref", default=str(REF), help="参考表 npz 路径")
    ap.add_argument("--segmented", action="store_true",
                    help="all 模式下每段 reset 到源轨迹首帧；"
                         "默认连续——段间保留末态，复现真机状态机切换")
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    ref_path = Path(args.ref)

    # 前置检查
    missing = []
    for fname in (f"crawl_omni_{m}.onnx" for m in MODES):
        if not (ASSETS / fname).exists():
            missing.append(str(ASSETS / fname))
    if not ref_path.exists():
        missing.append(str(ref_path))
    for m in MODES:
        if not (src_dir / f"crawl_omni_{m}.npz").exists():
            missing.append(str(src_dir / f"crawl_omni_{m}.npz"))
    if not XML.exists():
        missing.append(str(XML))
    if missing:
        print("[FAIL] 缺少前置文件（请先完成训练导出 / retarget 烘焙）：")
        for p in missing:
            print("  -", p)
        return 2

    sp = _load_policy_module()
    from bxi_example_py_elf3.framework.inference.api import InferenceFrame
    from bxi_example_py_elf3.framework.joints import JointStateView
    from bxi_example_py_elf3.policies.joints import ELF3_POLICY_JOINTS

    layout = ELF3_POLICY_JOINTS
    names = list(layout.names)
    dof = layout.dof_num

    # 三段完整 38 维 qpos（根节点 xyz/quat + 29 关节 + 2 头关节），
    # 训练 reset 出生姿态 = 参考第 0 帧，这里用分段脚本产物精确对齐。
    src_qpos = {}
    for m in MODES:
        d = np.load(src_dir / f"crawl_omni_{m}.npz", allow_pickle=False)
        qpos = np.asarray(d["qpos"], dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] < 36:
            raise ValueError(f"{m}: qpos 形状 {qpos.shape}，期望 [T,>=36]")
        src_qpos[m] = qpos

    # 策略实例（三段都建，all 模式依次切换）
    policies = {
        m: sp.CrawlOmniResidualPolicy(str(ASSETS / f"crawl_omni_{m}.onnx"),
                                      str(ref_path), mode=m, gain_scale=args.gain_scale)
        for m in MODES
    }
    kp_train = np.asarray(policies["crawl"]._parameters.kp, dtype=np.float64)
    kd_train = np.asarray(policies["crawl"]._parameters.kd, dtype=np.float64)
    scale_train = np.asarray(policies["crawl"]._parameters.action_scale, dtype=np.float64)
    default_train = np.asarray(policies["crawl"]._parameters.default_position, dtype=np.float64)
    if args.gain_scale != 1.0:
        kp_train = kp_train * args.gain_scale
        kd_train = kd_train * args.gain_scale
    model = build_crawl_model(kp_train, kd_train, scale_train, default_train)
    data = mujoco.MjData(model)
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    qadr = np.array([model.jnt_qposadr[mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names])
    vadr = np.array([model.jnt_dofadr[mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names])

    gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "torso_ang_vel")
    quat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "torso_quat")
    linvel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "torso_lin_vel")
    if min(gyro_id, quat_id, linvel_id) < 0:
        raise RuntimeError("elf3_prone.xml 缺少 torso_* 传感器")
    gyro_sl = slice(model.sensor_adr[gyro_id], model.sensor_adr[gyro_id] + 3)
    quat_sl = slice(model.sensor_adr[quat_id], model.sensor_adr[quat_id] + 4)
    lin_sl = slice(model.sensor_adr[linvel_id], model.sensor_adr[linvel_id] + 3)

    dt = sp.DT  # 0.02 s，50 Hz
    substeps = max(1, round(dt / model.opt.timestep))

    # 录制
    viewer = None
    renderer = None
    rec_dir = Path(args.record_dir) if args.record_dir else (
        Path("render/crawl_omni_verify") if args.record else None)
    frames = []
    if args.viewer == "native":
        from mujoco import viewer as _mjv
        viewer = _mjv.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.0, 0.0, 0.4]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.2, 270.0, -5.0
    elif rec_dir or args.gif:
        renderer = mujoco.Renderer(model, height=480, width=640)
        rec_cam = mujoco.MjvCamera()
        rec_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        rec_cam.distance, rec_cam.azimuth, rec_cam.elevation = 1.8, 200.0, -8.0

    seq = list(MODES) if args.policy == "all" else [args.policy]
    continuous = args.policy == "all" and not args.segmented
    xy_fall = args.xy_fall if not args.no_xy_fall else float("inf")

    results = {}
    for seg_i, mode in enumerate(seq):
        pol = policies[mode]
        pol.reset_to_start()
        if continuous and seg_i > 0:
            print(f"\n---- 连续切换 [{seq[seg_i-1]}] → [{mode}]：保留末态，"
                  f"z={float(data.qpos[2]):.3f} ----")
        else:
            qpos0 = src_qpos[mode][0]
            mujoco.mj_resetData(model, data)
            data.qpos[:] = qpos0
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

        seg_z0 = float(data.qpos[2])
        seg_xy0 = data.qpos[:2].copy()
        n_steps = pol.frames
        z_hist, xy_hist, upang_hist, qerr_hist, sat_hist = [], [], [], [], []
        fell_at = None
        fall_reason = None

        for k in range(n_steps):
            joints = JointStateView(layout, data.qpos[qadr].astype(np.float32),
                                    data.qvel[vadr].astype(np.float32), 0)
            frame = InferenceFrame(
                joints=joints,
                quat_wxyz=data.sensordata[quat_sl].astype(np.float32),
                angular_velocity=data.sensordata[gyro_sl].astype(np.float32),
                command=np.zeros(3, dtype=np.float32),
            )
            ref_idx = pol.frame  # step() 内部先算 q_target 再 advance，记下推进前帧号
            out = pol.step(frame, dt, advance=True)
            target = np.asarray(out.joints.position, dtype=np.float64).copy()

            # train 模式：用仿真真值覆盖 deploy 填 0 的三项，重新推一次。
            # 偏移按 metadata observation_names 逐项查（适配层已算好 _obs_offsets）。
            if args.obs_mode == "train":
                off = pol._obs_offsets
                if "base_lin_vel" in off:
                    s, n = off["base_lin_vel"]
                    pol._obs[0, s:s + n] = data.sensordata[lin_sl]
                if "traj_height_err" in off:
                    s, _ = off["traj_height_err"]
                    pol._obs[0, s] = float(data.qpos[2]) - float(pol._z_ref[ref_idx])
                if "traj_xy_err" in off:
                    s, n = off["traj_xy_err"]
                    # 与训练 base_xy_err 一致：两边都按各自首帧归零后比较。
                    # root 侧减本段出生 xy（seg_xy0），ref 侧减参考首帧 xy[0]。
                    # 直接 qpos - xy_ref 会带参考起点的世界常量偏移（crawl 段 ≈1m），
                    # 喂给策略分布外观测导致行为发散。
                    pol._obs[0, s:s + n] = ((data.qpos[:2] - seg_xy0)
                                            - (pol._xy_ref[ref_idx] - pol._xy_ref[0]))
                outputs = pol._backend.run(pol._inputs)
                raw = np.asarray(outputs["actions"]).reshape(-1)
                a = np.clip(raw, -pol._clip_rad / pol._scale, pol._clip_rad / pol._scale)
                np.add(pol._q_ref[ref_idx], pol._scale * a, out=target)
                np.copyto(pol._previous_action, raw)

            # 关节限位
            for i, n in enumerate(names):
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
                if model.jnt_limited[j]:
                    target[i] = float(np.clip(target[i], *model.jnt_range[j]))
            # 头关节保持 0（不在 29 维策略里）
            data.ctrl[:29] = target
            data.ctrl[29:31] = 0.0
            for _ in range(substeps):
                mujoco.mj_step(model, data)

            z_now = float(data.qpos[2])
            xy_now = data.qpos[:2].copy()
            idx = min(pol.frame, pol.frames - 1)
            up_now = _up_body_world(data, torso_bid)
            upang = _angle_deg(up_now, pol._up_ref[idx])
            z_ref_now = float(pol._z_ref[idx])
            xy_ref_now = pol._xy_ref[idx]
            qerr = float(np.max(np.abs(data.qpos[qadr] - pol._q_ref[idx])))
            dz = z_now - z_ref_now
            # 与训练 traj_xy_far 一致：相对各自起点的位移偏差（不是世界坐标差）
            dxy = float(np.linalg.norm(
                (xy_now - seg_xy0) - (xy_ref_now - pol._xy_ref[0])))

            z_hist.append(z_now)
            xy_hist.append(xy_now.copy())
            upang_hist.append(upang)
            qerr_hist.append(qerr)
            sat_hist.append(float(np.mean(np.abs(target - pol._q_ref[idx]) > 0.01)))

            if viewer is not None:
                viewer.cam.lookat[:] = [float(xy_now[0]), float(xy_now[1]), max(0.2, z_now - 0.1)]
                viewer.sync()
                if not viewer.is_running():
                    break
            elif renderer is not None and k % args.render_every == 0:
                rec_cam.lookat[:] = [float(xy_now[0]), float(xy_now[1]), max(0.2, z_now - 0.05)]
                renderer.update_scene(data, camera=rec_cam)
                img = renderer.render()
                if rec_dir:
                    rec_dir.mkdir(parents=True, exist_ok=True)
                    from PIL import Image
                    Image.fromarray(img).save(rec_dir / f"crawl_{mode}_{k:04d}.png")
                frames.append(img)

            if args.diag_every and k % args.diag_every == 0:
                print(f"    k={k:3d} z={z_now:.3f}(ref {z_ref_now:.3f}) "
                      f"xy={xy_now[0]:+.2f},{xy_now[1]:+.2f}(ref "
                      f"{xy_ref_now[0]:+.2f},{xy_ref_now[1]:+.2f}) "
                      f"upang={upang:5.1f}° qerr={np.degrees(qerr):.1f}°")

            # 摔倒判据（趴姿专用，不用 squat 的竖直倾角 / 固定 z）：
            #   1) up 相对参考 up 夹角 > 阈值（训练 up_track 同款约定）
            #   2) 基座高度偏离参考 > 阈值
            #   3) 基座水平位置偏离参考 > 阈值（爬行进度；deploy 可 --no-xy-fall 关）
            #   4) 非有限值 / 贴地（z<0.03，躯干穿地）
            if not (np.isfinite(z_now) and np.isfinite(upang) and np.isfinite(dxy)):
                fell_at, fall_reason = k, "非有限状态"
            elif z_now < 0.03:
                fell_at, fall_reason = k, f"躯干贴地 z={z_now:.3f}"
            elif upang > args.angle_fall:
                fell_at, fall_reason = k, f"up夹角 {upang:.1f}°"
            elif abs(dz) > args.z_fall:
                fell_at, fall_reason = k, f"高度偏差 {dz:+.3f} m"
            elif dxy > xy_fall:
                fell_at, fall_reason = k, f"水平偏差 {dxy:.3f} m"
            if fell_at is not None:
                break

        xy_arr = np.asarray(xy_hist)
        z_arr = np.asarray(z_hist)
        up_arr = np.asarray(upang_hist)
        err_arr = np.asarray(qerr_hist)
        z_end = float(z_arr[-1]) if len(z_arr) else seg_z0
        xy_end = xy_arr[-1] if len(xy_arr) else seg_xy0
        results[mode] = dict(
            z0=seg_z0, z_end=z_end, z_delta=z_end - seg_z0,
            z_ref_end=float(pol._z_ref[min(pol.frame, pol.frames - 1)]),
            xy0=seg_xy0, xy_end=xy_end,
            xy_dist=float(np.linalg.norm(xy_end - seg_xy0)),
            xy_ref_dist=float(np.linalg.norm(
                pol._xy_ref[min(pol.frame, pol.frames - 1)] - pol._xy_ref[0])),
            upang_max=float(up_arr.max()) if len(up_arr) else 0.0,
            upang_end=float(up_arr[-1]) if len(up_arr) else 0.0,
            qerr_max=float(err_arr.max()) if len(err_arr) else 0.0,
            qerr_mean=float(err_arr.mean()) if len(err_arr) else 0.0,
            sat_mean=float(np.mean(sat_hist)) if sat_hist else 0.0,
            steps=len(z_hist), fell_at=fell_at, fall_reason=fall_reason,
            finished=pol.finished(),
        )
        if fell_at is not None and continuous:
            print(f"[{mode}] 连续模式下摔倒（{fall_reason}），终止后续段")
            break

    if viewer is not None:
        viewer.close()

    if args.gif and frames:
        from PIL import Image
        dur = int(round(1000 * dt * args.render_every))
        pil_frames = [Image.fromarray(f) for f in frames]
        pil_frames[0].save(args.gif, save_all=True, append_images=pil_frames[1:],
                           duration=dur, loop=0, disposal=2)
        print(f"[GIF] {args.gif}  ({len(frames)} 帧)")

    print("\n" + "=" * 72)
    print(f"观测模式: {args.obs_mode}  kp/kd 缩放: {args.gain_scale}  "
          f"摔倒阈值: up>{args.angle_fall}° / |Δz|>{args.z_fall}m / "
          f"xy>{'∞' if args.no_xy_fall else args.xy_fall}m")
    print("=" * 72)
    for mode, r in results.items():
        status = "摔倒" if r["fell_at"] is not None else ("完成" if r["finished"] else "未完成")
        print(f"[{mode:12s}] {status:4s} 步数 {r['steps']:3d}  "
              f"z {r['z0']:.3f}→{r['z_end']:.3f} m (Δz {r['z_delta']*100:+.1f} cm, "
              f"参考末 {r['z_ref_end']:.3f})  "
              f"xy 前进 {r['xy_dist']:.3f} m (参考 {r['xy_ref_dist']:.3f})  "
              f"up夹角 max {r['upang_max']:.1f}°  "
              f"q误差 mean/max {np.degrees(r['qerr_mean']):.1f}°/{np.degrees(r['qerr_max']):.1f}°"
              + (f"  摔倒@{r['fell_at']}: {r['fall_reason']}" if r["fell_at"] is not None else ""))

    # 判定：各段末态贴合参考（z 以实测参考末值为准，不硬编码手搓的 0.10/0.90 m）
    print("\n---- 判定 ----")
    def reached(mode, r):
        if r["fell_at"] is not None or not r["finished"]:
            return False
        if r["upang_end"] >= 25.0:
            return False
        z_to_ref = abs(r["z_end"] - r["z_ref_end"])
        if mode == "stand2crawl":
            return r["z_delta"] < -0.15 and z_to_ref < 0.12
        if mode == "crawl2stand":
            return r["z_delta"] > 0.15 and z_to_ref < 0.12
        # crawl：前进里程达到参考的 70% 以上（参考段里程以实测为准，不硬编码 0.30 m）
        return (r["xy_dist"] >= max(0.20, 0.7 * r["xy_ref_dist"])
                and z_to_ref < 0.12)

    if args.policy == "all":
        oks = []
        for m in MODES:
            if m not in results:
                print(f"{m:12s}: 未执行（前序段摔倒）")
                oks.append(False)
                continue
            ok = reached(m, results[m])
            oks.append(ok)
            print(f"{m:12s}: {'OK' if ok else '未达标'}")
        if all(oks):
            print("结论: 三段闭环成立（可上真机进一步验证）")
        elif args.obs_mode == "deploy":
            print("建议: deploy 近似未达标，用 --obs-mode train 复测；"
                  "若 train 成立说明真机需补 odom/基座估计或改观测重训")
        else:
            print("建议: train 真值仍未达标，先排查增益/初始姿态/参考表再考虑重训")
    else:
        r = results[args.policy]
        print("通过" if reached(args.policy, r) else "未达标")

    # 关闭策略后端
    for pol in policies.values():
        try:
            pol.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
