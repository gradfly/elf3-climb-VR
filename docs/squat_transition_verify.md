# 三策略连续切换验证（2026-12-09，含 hold 5 s 与过渡修正）

> 实测环境：本机 Windows · mujoco 3.17 · onnxruntime · 三份 vendor ONNX（hold 已换成 126 维重训版）
> 验证脚本：`sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/launch/verify_squat_sim.py`
> 本报告记录 `DOWN → HOLD(5 s) → UP → normal` 的完整闭环与切换瞬态结论。

## 1. 结论（一句话）

三策略闭环**全部成立**，但**必须关闭两处 `dual_running_blend` 过渡**：
`state.py` 里 down→hold 与 up→normal 的 0.3 s running blend 会抹平蹲姿前倾 / 打断起立流形，
导致前翻摔倒。关闭后（默认 soft_switch），同一初始态下 down→hold(5 s)→up 全程 COM 裕度为正，
up 站起到 z=1.032 m / tilt 2.9°，可上真机。

## 2. 推荐验证命令（修正配置）

```bash
cd sim/vendor/bxi_controller_ros2/src/bxi_example_py_elf3/launch
python verify_squat_sim.py --policy all \
    --hold-seconds 5 --hold-mode open_loop \
    --blend-frames 0 --up-trim 8 --diag-every 50
```

`--blend-frames 0` 已是脚本默认值（复现修正后真机行为）；设 15 可复现旧 blend 的问题。
`--hold-mode open_loop` 已是默认值 —— 与真机 `plugin.py:52` 一致：固定 q_ref 末帧 + kp/kd×8。
`--hold-seconds 5` 固定保持 5 s（250 控制步 @50 Hz）。

## 3. 实测数据（deploy 观测，增益 1.0）

| 段 | 配置 | 结果 | 判据 |
| --- | --- | --- | --- |
| down | 124 帧 | z 1.034→0.525 m（−50.8 cm），qerr 12.4°/18.4°，末态 tilt 27.5° | OK |
| hold | open_loop ×8，5 s | z 0.525→0.510 m，tilt 稳在 26–27°，COM 裕度 +6 cm，qerr 3.9° | OK |
| up | end_frame_trim=8 | z 0.510→1.032 m（+52.1 cm），切走点 frame=93 tilt 2.9°、裕度 +6.7 cm | OK |

判定输出：`三策略闭环成立（可上真机进一步验证）`。

## 4. 过渡问题的定位过程（重要踩坑）

1. **ONNX hold 慢发散**：`--hold-mode onnx` 时 hold 5 s 漂到 tilt 50°、裕度 −3.4 cm，
   up 从 50° 起步必摔。这是真机默认改用 open_loop hold 的原因，非本次新问题。
2. **down→hold blend 有害**：open_loop hold 单独从源轨迹末帧（tilt 18.5°）起步能稳在 26°；
   但连续模式下 down 末态（tilt 27.5°）经 0.3 s blend 后反而前翻到 53°。
   根因：blend 把 down 末态腰关节前倾 `waist_y≈−0.18 rad` 插值抹到 0（q_ref 的 waist_y=0），
   破坏蹲姿 COM 平衡，一旦前移就拉不回。**关闭 blend 后同一初始态稳在 26°。**
3. **hold→up blend 也有害**：只关 down→hold、保留 up→normal 的 blend 时，up 从稳住的
   tilt 26° 蹲姿起步仍在第 50 步摔倒；两处全关后 up 完成。
4. **仿真步长**：物理 timestep=0.005 s，每控制步（0.02 s）必须跑 4 个 substeps；
   只跑 1 步（等效 200 Hz 控制）会得出“blend 无害”的假结论。

## 5. 已落地的代码改动

- `state.py`：删除 `SquatDownState` / `SquatUpState` 的 `end_transition`（dual_running_blend），
  改为默认过渡（soft_switch），注释记录实测依据。
- `verify_squat_sim.py`：新增 `--hold-seconds`（默认 5）、`--hold-mode`（默认 open_loop）、
  `--blend-frames`（默认 0）、`--down-freeze-seconds`（实验用，默认 0）；open_loop 模式在 hold 段
  固定下发 q_ref 并把执行器 kp/kd ×8，与真机 `state.py` 的 `_OPEN_LOOP_GAIN` 一致。

## 6. 复现旧问题的命令（对照用）

```bash
# 旧真机配置：两处 blend 都在 → up 摔倒
python verify_squat_sim.py --policy all --hold-seconds 5 --hold-mode open_loop \
    --blend-frames 15 --up-trim 8
```
