/**
 * retarget.js —— 人体 24 关节骨架 → ELF3 的 36 维 qpos（纯方向重定向）
 *
 * 为什么不用 IK：机器人腿长 0.64 m、人腿 ~0.87 m，臂长 0.512 m vs 人臂 ~0.60 m，
 * 追末端位置的 IK 会长期不可达、贴满关节限位；而 mj_jacBody 的 embind 包装与
 * 数值雅可比在 72/90 Hz 下也不划算。**只比骨骼方向、不比末端位置**，零迭代、
 * 每帧零 WASM 调用（只在初始化 buildRobotSpec 时跑一次 mj_kinematics）。
 *
 * 数据驱动：机器人每条链的「默认方向」和每个关节的轴/限位都在
 * buildRobotSpec() 里从编译后的 MuJoCo 模型实测（data.xpos / data.xmat /
 * model.jnt_axis / model.jnt_qposadr / model.jnt_range），不硬编码 XML 几何，
 * 改模型不会让重定向符号悄悄错位。
 *
 * 坐标系：WebXR local-floor 是 Y-up、米；MuJoCo 是 Z-up。
 *   T(V) = (-V_Z, -V_X, V_Y)                 three → mj
 *   机器人本体 = R_z(-θ)·T(V)，θ 是基座 yaw；mirror 时再乘 S=diag(1,-1,1)
 */
import {
  HUMAN_SEGMENTS, segDir, vsub, vadd, vscale, vnorm, vdot, vcross, vlen, clamp,
} from './body.js';

// ---------------------------------------------------------------- 常量
/** 29 个可控关节，顺序 = elf3.xml 声明顺序 = qpos[7..35] */
export const JOINT_NAMES = [
  'waist_y_joint', 'waist_x_joint', 'waist_z_joint',
  'l_hip_y_joint', 'l_hip_x_joint', 'l_hip_z_joint', 'l_knee_y_joint',
  'l_ankle_y_joint', 'l_ankle_x_joint',
  'r_hip_y_joint', 'r_hip_x_joint', 'r_hip_z_joint', 'r_knee_y_joint',
  'r_ankle_y_joint', 'r_ankle_x_joint',
  'l_shoulder_y_joint', 'l_shoulder_x_joint', 'l_shoulder_z_joint',
  'l_elbow_y_joint', 'l_wrist_x_joint', 'l_wrist_y_joint', 'l_wrist_z_joint',
  'r_shoulder_y_joint', 'r_shoulder_x_joint', 'r_shoulder_z_joint',
  'r_elbow_y_joint', 'r_wrist_x_joint', 'r_wrist_y_joint', 'r_wrist_z_joint',
];
export const N_JOINTS = JOINT_NAMES.length;
export const NQ = 36;

/** 机器人默认姿态（微蹲、手臂略外张）—— train/mjlab_tasks/crab/robot_cfg.py:44-51 */
export const DEFAULT_JOINT_POS = [
  0.0, 0.0, 0.0,
  -0.3, 0.0, 0.0, 0.6, 0.0, 0.0,
  -0.3, 0.0, 0.0, 0.6, 0.0, 0.0,
  0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
  0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
];

/** 限位兜底（XML 里 jnt_range 无效时才用；弧度） */
const FALLBACK_LIMITS = [
  [-0.5236, 0.5236], [-0.2618, 0.2618], [-2.8798, 2.8798],
  [-2.8798, 2.8798], [-0.4887, 3.0543], [-2.8798, 2.8798],
  [-0.0873, 2.618], [-0.8727, 0.7854], [-0.3491, 0.3491],
  [-2.8798, 2.8798], [-3.0543, 0.4887], [-2.8798, 2.8798],
  [-0.0873, 2.618], [-0.8727, 0.7854], [-0.3491, 0.3491],
  [-2.8798, 2.8798], [-0.3491, 3.0543], [-2.8798, 2.8798],
  [-0.9599, 1.6581], [-2.8798, 2.8798], [-1.309, 1.309], [-0.7854, 0.7854],
  [-2.8798, 2.8798], [-3.0543, 0.3491], [-2.8798, 2.8798],
  [-0.9599, 1.6581], [-2.8798, 2.8798], [-1.309, 1.309], [-0.7854, 0.7854],
];

/**
 * 机器人骨骼链：一条链 = 一段骨骼方向 + 影响它的关节（按声明顺序）。
 *   dir.pos      —— 两 body 的世界位置差（运行时实测）
 *   dir.axis     —— 某 body 局部轴在世界坐标的方向，comp 0/1/2 = x/y/z 轴
 *   dir.farGeom  —— 从该 body 原点指向「最远的那个 geom 中心」。**只适合手掌**：
 *                   模型里没有指尖 body，旧版拿局部轴猜手掌方向，实测与前臂差 ~90°
 *                   （那个轴其实是掌面法向）。脚掌不能用 —— 它是一排横向铺开的
 *                   扁平碰撞盒（7 个 box 中心几乎等距），「最远」会随机落到侧向，
 *                   左右脚算出来一模一样；脚掌仍用 dir.axis（踝关节 x 轴 = 朝前）。
 *   parent       —— 父链 id（null = 直接挂在浮动基座 torso_link 上）。
 *                   声明顺序必须「父在前」，retarget() 依赖这一点做拓扑遍历。
 * human 指向 HUMAN_SEGMENTS 的 id；mirror=true 时 left/right 互换。
 *
 * ⚠️ parent 必须与模型的真实 body 树一致（buildRobotSpec 会用 body_parentid 校验）：
 *   world → torso_link（浮动基座 = 胸腔）
 *            ├─ waist_y → waist_x → waist_z（骨盆）→ 髋 → 膝 → 踝
 *            └─ 肩 → 肘 → 腕                     ← 手臂直接挂在 torso_link 上
 * 所以腿的父链是 torso（不是 null），手臂的父链是 null（不是 torso）。
 *
 * ⚠️ parent 是**必须**的：没有它，每条链都会被当成「挂在标定姿态的固定基座上」
 * 独立求解，1-DoF 的膝/肘会被要求复现整段世界旋转（大腿摆 30° 就已经不可能），
 * 限位截断后还没有补偿 —— 这正是旧版 p95 高达 45~55° 的根因。
 */
export const ROBOT_CHAINS = [
  { id: 'torso', human: 'torso', joints: [0, 1, 2], dir: { pos: ['waist_z_link', 'torso_link'] }, parent: null },
  { id: 'l-thigh', human: 'l-thigh', joints: [3, 4, 5], dir: { pos: ['l_hip_z_link', 'l_knee_y_link'] }, parent: 'torso', twistTo: 'l-shank' },
  { id: 'l-shank', human: 'l-shank', joints: [6], dir: { pos: ['l_knee_y_link', 'l_ankle_y_link'] }, parent: 'l-thigh', twistTo: 'l-foot' },
  { id: 'l-foot', human: 'l-foot', joints: [7, 8], dir: { axis: 'l_ankle_x_link', comp: 0 }, parent: 'l-shank' },
  { id: 'r-thigh', human: 'r-thigh', joints: [9, 10, 11], dir: { pos: ['r_hip_z_link', 'r_knee_y_link'] }, parent: 'torso', twistTo: 'r-shank' },
  { id: 'r-shank', human: 'r-shank', joints: [12], dir: { pos: ['r_knee_y_link', 'r_ankle_y_link'] }, parent: 'r-thigh', twistTo: 'r-foot' },
  { id: 'r-foot', human: 'r-foot', joints: [13, 14], dir: { axis: 'r_ankle_x_link', comp: 0 }, parent: 'r-shank' },
  { id: 'l-upperarm', human: 'l-upperarm', joints: [15, 16, 17], dir: { pos: ['l_shoulder_z_link', 'l_elbow_y_link'] }, parent: null, twistTo: 'l-forearm' },
  { id: 'l-forearm', human: 'l-forearm', joints: [18], dir: { pos: ['l_elbow_y_link', 'l_wrist_x_link'] }, parent: 'l-upperarm', twistTo: 'l-hand' },
  { id: 'l-hand', human: 'l-hand', joints: [19, 20, 21], dir: { farGeom: 'l_wrist_z_link' }, parent: 'l-forearm' },
  { id: 'r-upperarm', human: 'r-upperarm', joints: [22, 23, 24], dir: { pos: ['r_shoulder_z_link', 'r_elbow_y_link'] }, parent: null, twistTo: 'r-forearm' },
  { id: 'r-forearm', human: 'r-forearm', joints: [25], dir: { pos: ['r_elbow_y_link', 'r_wrist_x_link'] }, parent: 'r-upperarm', twistTo: 'r-hand' },
  { id: 'r-hand', human: 'r-hand', joints: [26, 27, 28], dir: { farGeom: 'r_wrist_z_link' }, parent: 'r-forearm' },
];

const HUMAN_BY_ID = Object.fromEntries(HUMAN_SEGMENTS.map((s) => [s.id, s]));

// ---------------------------------------------------------------- 向量/旋转
/** three Y-up → MuJoCo Z-up（mjscene.js:4-7 的逆变换） */
export const threeToMj = (v) => [-v[2], -v[0], v[1]];

/** 绕 mj +Z 转 -θ */
function rotZminus(v, theta) {
  const c = Math.cos(theta), s = Math.sin(theta);
  return [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]];
}

/** 任意轴旋转（Rodrigues） */
function rotateAxis(v, axis, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  const k = vdot(axis, v) * (1 - c);
  const cr = vcross(axis, v);
  return [
    v[0] * c + cr[0] * s + axis[0] * k,
    v[1] * c + cr[1] * s + axis[1] * k,
    v[2] * c + cr[2] * s + axis[2] * k,
  ];
}

/** 由两个单位向量求最短弧旋转（轴角形式），作用在 v 上 */
function swingFromTo(a, b, v) {
  const aa = vnorm(a), bb = vnorm(b);
  const d = clamp(vdot(aa, bb), -1, 1);
  if (d > 0.99999) return v.slice();
  const axis = vnorm(vcross(aa, bb));
  if (vlen(axis) < 1e-6) {
    // 反向：取任一条垂直轴转 π
    const alt = vnorm(vcross(aa, Math.abs(aa[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]));
    return rotateAxis(v, alt, Math.PI);
  }
  return rotateAxis(v, axis, Math.acos(d));
}

/** A = (mirror ? S : I) · R_z(-θ) · T，把 three 方向映射到机器人本体 */
function toBodyFrame(dThree, theta, mirror) {
  const dm = rotZminus(threeToMj(dThree), theta);
  return mirror ? [dm[0], -dm[1], dm[2]] : dm;
}

/** 用户朝向：双肩连线决定右手方向，up × right = 前方 */
export function userForward(frame, fallback = [0, 0, -1]) {
  const ls = frame?.joints?.['left-shoulder'];
  const rs = frame?.joints?.['right-shoulder'];
  if (!ls?.valid || !rs?.valid) return fallback.slice();
  const r = vnorm(vsub(rs.p, ls.p));
  const f = vnorm(vcross([0, 1, 0], r));
  return vlen(f) > 0.5 ? f : fallback.slice();
}

/** ψ = atan2(-f_X, -f_Z)，满足 R_z(-ψ)·T(f) = +X（机器人前方） */
export const solveYaw = (f) => Math.atan2(-f[0], -f[2]);

// ---------------------------------------------------------------- 机器人规格
/**
 * 从编译后的模型实测：关节轴/限位、每条链在 qCalib 下的默认方向。
 * 只跑一次 mj_kinematics，随后把 data.qpos 恢复成调用前的值。
 *
 * @returns {{axes:Array, limits:Array, dirs:Object, bodyIds:Object, warnings:Array}}
 */
export function buildRobotSpec({ mujoco, model, data, kinematics, qCalib }) {
  const warnings = [];
  const saved = Float64Array.from(data.qpos);
  const axes = [], limits = [];

  // 关节轴 / 限位：按 qposadr 7..35 取（free joint 占 0..6）
  const qadr = Array.from(model.jnt_qposadr || []);
  const axisArr = Array.from(model.jnt_axis || []);
  const rangeArr = Array.from(model.jnt_range || []);
  const limited = Array.from(model.jnt_limited || []);
  for (let j = 0; j < N_JOINTS; j++) {
    const jid = qadr.indexOf(7 + j);
    if (jid < 0) {
      axes.push([0, 1, 0]);
      limits.push(FALLBACK_LIMITS[j]);
      warnings.push(`关节 ${JOINT_NAMES[j]} 找不到 qposadr`);
      continue;
    }
    const a = vnorm([axisArr[jid * 3], axisArr[jid * 3 + 1], axisArr[jid * 3 + 2]]);
    axes.push(vlen(a) > 0.5 ? a : [0, 1, 0]);
    const lo = rangeArr[jid * 2], hi = rangeArr[jid * 2 + 1];
    const useRange = (!limited.length || limited[jid]) && Number.isFinite(lo)
      && Number.isFinite(hi) && hi - lo > 1e-4;
    limits.push(useRange ? [lo + 0.01, hi - 0.01] : FALLBACK_LIMITS[j]);
  }

  // body 名 → id（mjOBJ_BODY = 1）
  const bodyIds = {};
  const need = new Set();
  for (const c of ROBOT_CHAINS) {
    if (c.dir.pos) for (const b of c.dir.pos) need.add(b);
    if (c.dir.axis) need.add(c.dir.axis);
    if (c.dir.farGeom) need.add(c.dir.farGeom);
  }
  for (const name of need) {
    let id = -1;
    try { id = mujoco.mj_name2id(model, 1, name); } catch { /* ignore */ }
    bodyIds[name] = id;
    if (id < 0) warnings.push(`找不到 body ${name}`);
  }

  // 在 qCalib 下算一次运动学，读 body 位姿
  data.qpos.set(qCalib);
  try { kinematics(model, data); } catch (e) { warnings.push(`kinematics 失败：${e?.message ?? e}`); }
  const xp = data.xpos, xm = data.xmat;
  const posOf = (name) => {
    const id = bodyIds[name];
    if (id == null || id < 0 || !xp) return null;
    return [xp[id * 3], xp[id * 3 + 1], xp[id * 3 + 2]];
  };
  const axisOf = (name, comp) => {
    const id = bodyIds[name];
    if (id == null || id < 0 || !xm) return null;
    return vnorm([xm[id * 9 + comp * 3], xm[id * 9 + comp * 3 + 1], xm[id * 9 + comp * 3 + 2]]);
  };
  // 手掌 / 脚掌的指向：模型里没有指尖 / 脚尖 body，用「该 body 原点 → 最远 geom 中心」
  // 量出来。旧版拿 body 局部轴去猜，实测手掌与前臂差 ~90°（局部轴其实是掌面法向）。
  const gp = data.geom_xpos;
  const geomBody = model.geom_bodyid ? Array.from(model.geom_bodyid) : null;
  const farGeomDir = (name) => {
    const id = bodyIds[name];
    if (id == null || id < 0 || !gp || !geomBody) return null;
    const o = posOf(name);
    if (!o) return null;
    let best = null, bestL = 0;
    for (let g = 0; g < geomBody.length; g++) {
      if (geomBody[g] !== id) continue;
      const d = vsub([gp[g * 3], gp[g * 3 + 1], gp[g * 3 + 2]], o);
      const L = vlen(d);
      if (L > bestL) { bestL = L; best = d; }
    }
    return best && bestL > 0.02 ? vnorm(best) : null;
  };

  const dirs = {};
  for (const c of ROBOT_CHAINS) {
    let d = null;
    if (c.dir.pos) {
      const a = posOf(c.dir.pos[0]), b = posOf(c.dir.pos[1]);
      if (a && b) d = vnorm(vsub(b, a));
    } else if (c.dir.farGeom) {
      d = farGeomDir(c.dir.farGeom);
    } else {
      d = axisOf(c.dir.axis, c.dir.comp);
    }
    if (!d || vlen(d) < 0.5) {
      d = [0, 0, -1];
      warnings.push(`链 ${c.id} 默认方向实测失败，用 -Z 兜底`);
    }
    dirs[c.id] = d;
  }

  // 父链结构校验：父链的远端 body 必须是本链远端 body 的祖先。
  // 否则 retarget() 把父链旋转传下来就是在给一个不相干的刚体加旋转，方向会悄悄错，
  // 而且不会触发任何其它告警 —— 这是数据驱动最容易踩的坑，必须在这里堵住。
  const parentArr = model.body_parentid ? Array.from(model.body_parentid) : null;
  if (parentArr) {
    const distal = (c) => (c.dir.pos
      ? c.dir.pos[c.dir.pos.length - 1]
      : (c.dir.axis || c.dir.farGeom));
    const isAncestor = (anc, id) => {
      let cur = id;
      for (let g = 0; g < 64 && cur > 0; g++) {
        cur = parentArr[cur];
        if (cur === anc) return true;
      }
      return false;
    };
    for (const c of ROBOT_CHAINS) {
      if (!c.parent) continue;
      const pc = ROBOT_CHAINS.find((x) => x.id === c.parent);
      if (!pc) { warnings.push(`链 ${c.id} 的 parent=${c.parent} 不在 ROBOT_CHAINS 里`); continue; }
      const a = bodyIds[distal(pc)], b = bodyIds[distal(c)];
      if (a == null || b == null || a < 0 || b < 0) continue;
      if (!isAncestor(a, b)) {
        warnings.push(`链 ${c.id} 的父链 ${c.parent} 不是其祖先（${distal(pc)} → ${distal(c)}）`);
      }
    }
  }

  data.qpos.set(saved);
  try { kinematics(model, data); } catch { /* ignore */ }
  return { axes, limits, dirs, bodyIds, warnings };
}

// ---------------------------------------------------------------- 逐铰链求解
/** 3×3 行优先矩阵 × 向量；m 为 null 时按单位阵处理 */
function mulMV(m, v) {
  if (!m) return v.slice();
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

/** 3×3 行优先矩阵 × 矩阵（a·b）；任一方为 null 时按单位阵处理 */
function mulMM(a, b) {
  if (!a) return b ? b.slice() : null;
  if (!b) return a.slice();
  const c = new Array(9);
  for (let r = 0; r < 3; r++) {
    for (let k = 0; k < 3; k++) {
      c[r * 3 + k] = a[r * 3] * b[k] + a[r * 3 + 1] * b[3 + k] + a[r * 3 + 2] * b[6 + k];
    }
  }
  return c;
}

/** 绕 axis 转 angle 的旋转矩阵（行优先），与 rotateAxis 同一约定 */
function rotMat(axis, angle) {
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  const [x, y, z] = axis;
  return [
    t * x * x + c, t * x * y - s * z, t * x * z + s * y,
    t * x * y + s * z, t * y * y + c, t * y * z - s * x,
    t * x * z - s * y, t * y * z + s * x, t * z * z + c,
  ];
}

/**
 * 把 u 绕 axis 转到 v 的有符号角（只处理垂直于轴的 swing 分量，忽略 twist）。
 *
 * 退化保护：骨方向几乎平行于关节轴时，垂直分量只剩数值噪声，归一化后的方向
 * 完全不可信 —— 旧版用 vnorm（阈值 1e-9）会拿噪声算出垃圾角度。这里先看**原始**
 * 投影长度，< 0.12 就让该轴不贡献（返回 0）。
 */
function signedAngleAbout(u0, v0, axis) {
  const a = vnorm(axis);
  if (vlen(a) < 0.5) return 0;
  const ku = vdot(u0, a), kv = vdot(v0, a);
  const ur = [u0[0] - ku * a[0], u0[1] - ku * a[1], u0[2] - ku * a[2]];
  const vr = [v0[0] - kv * a[0], v0[1] - kv * a[1], v0[2] - kv * a[2]];
  const lu = vlen(ur), lv = vlen(vr);
  if (lu < 0.12 || lv < 0.12) return 0;
  const u = vscale(ur, 1 / lu), v = vscale(vr, 1 / lv);
  return Math.atan2(vdot(a, vcross(u, v)), vdot(u, v));
}

/**
 * 按当前关节增量 dq 展开一条链：返回每个关节的世界轴、该关节之前的骨方向、
 * 最终骨方向与累积旋转（子链当 parentRot 用）。
 */
function chainState(chain, d0, spec, dq, parentRot) {
  let acc = parentRot ? parentRot.slice() : null;
  let dCur = vnorm(mulMV(acc, d0));
  const axes = [], dirs = [];
  for (let i = 0; i < chain.joints.length; i++) {
    const j = chain.joints[i];
    const a = mulMV(acc, spec.axes[j]);
    axes.push(a);
    dirs.push(dCur.slice());
    if (Math.abs(dq[i]) > 1e-9) {
      dCur = rotateAxis(dCur, a, dq[i]);
      // accum·R(局部轴,θ) ≡ R(世界轴,θ)·accum —— 与旧版 mulAccum 同一恒等式，
      // 所以把 acc 预置成 parentRot 之后，applyAccum(axes[j]) 依然是正确的世界轴。
      acc = mulMM(acc, rotMat(spec.axes[j], dq[i]));
    }
  }
  return { axes, dirs, dFinal: dCur, acc };
}

/** CCD 精修轮数（首轮顺序贪心之后） */
const REFINE_PASSES = 3;

/** 扭转精修的候选角：[-π, π] 上 25 个采样（含 0 = 不扭转） */
const TWIST_CANDS = Array.from({ length: 25 }, (_, i) => -Math.PI + (i * 2 * Math.PI) / 24);
// 扭转搜索的代价权重：本链方向（之后 ccdPass 会修，只做轻微惩罚）、子链、孙链。
// 子链是 1-DoF 铰链（膝/肘），必须优先；孙链（踝/腕）自由度更少，权重放低，
// 但不能为 0 —— 否则大腿会把唯一的扭转自由度全花在膝盖上，脚掌被带偏到 90°。
const TWIST_W_SELF = 0.3;
const TWIST_W_CHILD = 1.0;
const TWIST_W_GRAND = 0.15;

/** v 在垂直于 n 的平面上的投影 */
function projPlane(v, n) {
  const k = vdot(v, n);
  return [v[0] - k * n[0], v[1] - k * n[1], v[2] - k * n[2]];
}

/**
 * 把一条链的骨方向从「父链旋转后的默认方向」转到目标方向 dTgt，解出各铰链角。
 *
 * 三段式：
 *   1) 顺序贪心：从 parentRot·d0 出发，逐关节吃掉它能贡献的 swing 角；
 *   2) CCD 精修：旋转关节 i 会把整条下游子链**刚性**地绕 a_i 转 δ，所以
 *      「当前最终方向绕 a_i 转到 target 的有符号角」就是该关节该补的量 ——
 *      被限位卡住的关节由后续关节补齐残差（旧版截断后无人补偿）；
 *   3) 扭转精修（可选）：绕骨方向转，让**子链的起始方向**尽量贴近子链的目标方向。
 *      只比方向的话，骨链绕自身骨轴的扭转是自由的，而它恰恰决定 1-DoF 的膝/肘
 *      铰链轴落在哪 —— 上臂方向解得再准（实测 0°），前臂也可能差 47°。
 *      绕骨方向旋转**不改变骨方向**，所以方向解仍然成立。
 *
 * @param {Array|null} parentRot 父链累积旋转（3×3 行优先），null = 单位阵
 * @param {{childDir0:number[], childTarget:number[]}|null} twist 子链默认方向 + 子链目标方向
 * @returns {{out:Object, accum:Array|null, dFinal:number[]}}
 */
function solveChain(chain, d0, dTgt, spec, qCalib, parentRot, twist = null) {
  const joints = chain.joints;
  const n = joints.length;
  const target = vnorm(dTgt);
  const dq = new Array(n).fill(0);

  // —— 1) 顺序贪心 ——
  {
    let acc = parentRot ? parentRot.slice() : null;
    let dCur = vnorm(mulMV(acc, d0));
    for (let i = 0; i < n; i++) {
      const j = joints[i];
      const a = mulMV(acc, spec.axes[j]);
      const alpha = signedAngleAbout(dCur, target, a);
      const [lo, hi] = spec.limits[j];
      dq[i] = clamp(qCalib[j] + alpha, lo, hi) - qCalib[j];
      if (Math.abs(dq[i]) > 1e-9) {
        dCur = rotateAxis(dCur, a, dq[i]);
        acc = mulMM(acc, rotMat(spec.axes[j], dq[i]));
      }
    }
  }

  // —— 2) CCD 精修 ——
  const ccdPass = () => {
    for (let i = 0; i < n; i++) {
      const st = chainState(chain, d0, spec, dq, parentRot);
      const delta = signedAngleAbout(st.dFinal, target, st.axes[i]);
      if (Math.abs(delta) < 1e-4) continue;
      const j = joints[i];
      const [lo, hi] = spec.limits[j];
      dq[i] = clamp(qCalib[j] + dq[i] + delta, lo, hi) - qCalib[j];
    }
  };
  for (let pass = 0; pass < REFINE_PASSES; pass++) ccdPass();

  // —— 3) 扭转精修 ——
  // 骨链绕自身骨轴的扭转是自由的（方向匹配不管它），但它决定子链（1-DoF 铰链）
  // 的起始方向落在哪。这里做一次 1 维搜索：候选 δ 里挑加权代价最小的，
  // 代价 = 本链方向误差（重权，保住方向解）+ 子链起始方向误差 + 孙链起始方向误差（轻权）。
  // 不加孙链项的话，大腿会把扭转全花在膝盖上，脚掌被带偏到 90°。
  if (twist) {
    const st0 = chainState(chain, d0, spec, dq, parentRot);
    const dBone = vnorm(st0.dFinal);
    // 只有「世界轴在骨方向上分量足够大」的关节才能绕骨轴转（纯铰链关节会被跳过）
    let bi = -1, bc = 0.2;
    for (let i = 0; i < n; i++) {
      const c = Math.abs(vdot(st0.axes[i], dBone));
      if (c > bc) { bc = c; bi = i; }
    }
    if (bi >= 0) {
      const j = joints[bi];
      const [lo, hi] = spec.limits[j];
      const base = dq.slice();
      const ang = (a, b) => Math.acos(clamp(vdot(vnorm(a), vnorm(b)), -1, 1));
      let bestDq = base, bestCost = Infinity;
      for (const delta of TWIST_CANDS) {
        const trial = base.slice();
        trial[bi] = clamp(qCalib[j] + trial[bi] + delta, lo, hi) - qCalib[j];
        const s2 = chainState(chain, d0, spec, trial, parentRot);
        let cost = TWIST_W_SELF * ang(s2.dFinal, target);
        cost += TWIST_W_CHILD * ang(mulMV(s2.acc, twist.childDir0), twist.childTarget);
        if (twist.grandDir0) {
          cost += TWIST_W_GRAND * ang(mulMV(s2.acc, twist.grandDir0), twist.grandTarget);
        }
        if (cost < bestCost) { bestCost = cost; bestDq = trial; }
      }
      for (let i = 0; i < n; i++) dq[i] = bestDq[i];
      ccdPass();   // 限位可能扰动了方向，补一轮
    }
  }

  // —— 收尾：统一 clamp 一次，展开成最终状态 ——
  const out = {};
  for (let i = 0; i < n; i++) {
    const j = joints[i];
    const [lo, hi] = spec.limits[j];
    out[j] = clamp(qCalib[j] + dq[i], lo, hi);
    dq[i] = out[j] - qCalib[j];
  }
  const fin = chainState(chain, d0, spec, dq, parentRot);
  return { out, accum: fin.acc, dFinal: fin.dFinal };
}

// ---------------------------------------------------------------- 主入口
/**
 * @param {object} calib BodyCalibrator.finish() 的结果（含 p0/f0/psi0/restDir/floorY）
 * @param {object} frame 当前 BodyFrame
 * @param {object} spec  buildRobotSpec() 的结果
 * @param {object} opts  { mirror, distance, qCalib, base0, zCalib, groundCorr, prevQpos, slew }
 * @returns {{qpos:Float64Array, diag:object}}
 */
export function retarget(calib, frame, spec, opts = {}) {
  const mirror = opts.mirror !== false;
  const D = opts.distance ?? 2.6;
  const qCalib = opts.qCalib || DEFAULT_JOINT_POS;
  const base0 = opts.base0 || [0, 0, 0];
  const zCalib = opts.zCalib ?? base0[2];
  const q = new Float64Array(NQ);
  for (let j = 0; j < N_JOINTS; j++) q[7 + j] = qCalib[j];

  const f = userForward(frame, calib.f0);
  const psi = solveYaw(f);
  const theta = psi + (mirror ? Math.PI : 0);

  // ---- 基座：平移 1:1（不随 yaw 旋转、不镜像）+ 转身 1:1 ----
  const hips = frame.joints.hips;
  const p = hips?.valid ? hips.p : calib.p0;
  const d3 = vsub(p, calib.p0);
  const dm = threeToMj(d3);
  const off = threeToMj(vscale(calib.f0, D));
  q[0] = base0[0] + dm[0] + off[0];
  q[1] = base0[1] + dm[1] + off[1];

  // 基座高度跟「脚踝」而不是髋：下蹲时髋下降但脚不动，机器人不该整体沉进地面。
  // 抬脚 / 跳起时脚踝升高，才让基座跟着抬。
  const ankles = ['left-ankle', 'right-ankle']
    .map((n) => frame.joints[n]).filter((j) => j?.valid && Number.isFinite(j.p?.[1]));
  const footY = ankles.length
    ? ankles.reduce((s, j) => s + j.p[1], 0) / ankles.length : (calib.ankleY ?? 0);
  const dFootY = footY - (calib.ankleY ?? footY);
  q[2] = clamp(zCalib + clamp(dFootY, -0.30, 0.20) + (opts.groundCorr || 0),
    zCalib - 0.32, zCalib + 0.22);
  q[3] = Math.cos(theta / 2); q[4] = 0; q[5] = 0; q[6] = Math.sin(theta / 2);

  // ---- 13 条骨链：人体方向 → 机器人关节角（按 parent 拓扑序，父链旋转向下传播）----
  const diag = { clipped: 0, boneAngle: {}, saturated: {}, ownSaturated: {}, missing: [], yaw: psi, theta };
  const pairs = new Map();
  for (const c of ROBOT_CHAINS) {
    let human = c.human;
    if (mirror) {
      human = human.replace(/^l-/, 'L-').replace(/^r-/, 'l-').replace(/^L-/, 'r-');
    }
    pairs.set(c.id, human);
  }

  // chain.id → 累积旋转（3×3 行优先），子链当 parentRot 用。
  // ROBOT_CHAINS 的声明顺序已满足「父在前」，所以一遍线性遍历就是拓扑序。
  const accums = {};

  // 先把 13 条链的人体方向（当前 / 标定）统一映射到机器人本体坐标系，并算出每条链的
  // 目标方向：方向求解和「扭转精修」都要用到子链的目标，不能边解边算。
  const humanDirs = {};
  const dTgts = {};
  for (const chain of ROBOT_CHAINS) {
    const hid = pairs.get(chain.id);
    const seg = HUMAN_BY_ID[hid];
    if (!seg) { diag.missing.push(chain.id); continue; }
    const d = segDir(frame, seg);
    const rest = calib.restDir?.[hid];
    if (!d || !rest) { diag.missing.push(chain.id); continue; }
    const cur = toBodyFrame(d, theta, mirror);
    const rst = toBodyFrame(rest, theta, mirror);
    humanDirs[chain.id] = { cur, rest: rst };
    dTgts[chain.id] = swingFromTo(rst, cur, spec.dirs[chain.id]);
  }

  for (const chain of ROBOT_CHAINS) {
    if (!humanDirs[chain.id]) continue;
    const dTgt = dTgts[chain.id];
    // 父链缺失（人体对应骨段无效）时退化成「挂在标定基座上」，安全但精度差
    const parentRot = (chain.parent && accums[chain.parent]) || null;

    // 扭转精修：绕本链骨方向转，让子链（1-DoF 铰链）的起始方向贴近它的目标方向，
    // 同时用轻权重照顾孙链（否则大腿把扭转全花在膝盖上，脚掌被带偏）。
    // 子链 / 孙链目标必须**先**算出来，所以 dTgts 在第一遍里就全部填好。
    let twist = null;
    if (chain.twistTo && dTgts[chain.twistTo]) {
      const child = ROBOT_CHAINS.find((x) => x.id === chain.twistTo);
      const grandId = child?.twistTo;
      const grand = grandId ? ROBOT_CHAINS.find((x) => x.id === grandId) : null;
      twist = {
        childDir0: spec.dirs[chain.twistTo],
        childTarget: dTgts[chain.twistTo],
        wChild: 1.0,
        grandDir0: grand && dTgts[grand.id] ? spec.dirs[grand.id] : null,
        grandTarget: grand ? dTgts[grand.id] : null,
        wGrand: 0.35,
      };
    }

    const solved = solveChain(chain, spec.dirs[chain.id], dTgt, spec, qCalib, parentRot, twist);
    accums[chain.id] = solved.accum;
    // saturated = 这条链有关节顶到限位。此时残差是**硬件**给的，不是算法给的：
    // ELF3 肩关节在 117° 侧向上举时会顶死（实测 l_shoulder_x 贴 -0.34），
    // 验证脚本据此把「算法残差」和「关节饱和」分开统计。
    let sat = false;
    for (const [j, val] of Object.entries(solved.out)) {
      q[7 + Number(j)] = val;
      const [lo, hi] = spec.limits[Number(j)];
      if (val <= lo + 1e-6 || val >= hi - 1e-6) { diag.clipped++; sat = true; }
    }
    diag.ownSaturated[chain.id] = sat;
    // 饱和要**沿链向上传播**：父链顶限位时子链的起始方向本身就是错的，子链残差是
    // 继承来的硬件误差，不能算成算法误差（验证脚本按这个字段分统计）。
    diag.saturated[chain.id] = sat || (chain.parent ? !!diag.saturated[chain.parent] : false);
    // 诊断：机器人实际骨方向（含父链旋转 + 各关节世界轴）与人体目标的夹角（deg）。
    // ⚠️ 旧版这里用「未旋转的关节轴 + 不乘父链旋转」重算预测方向，指标本身就是错的。
    const cos = clamp(vdot(vnorm(solved.dFinal), vnorm(dTgt)), -1, 1);
    diag.boneAngle[chain.id] = +(Math.acos(cos) * 180 / Math.PI).toFixed(1);
  }

  // ---- 平滑 / slew：限幅防甩 ----
  const prev = opts.prevQpos;
  if (prev) {
    const slew = opts.slew ?? 0.15;
    const a = 1 - Math.exp(-(opts.dt ?? 1 / 72) / 0.06);
    for (let j = 0; j < N_JOINTS; j++) {
      const cur = prev[7 + j] + (q[7 + j] - prev[7 + j]) * a;
      q[7 + j] = clamp(cur, prev[7 + j] - slew, prev[7 + j] + slew);
    }
    // 基座位置同样限幅，追踪跳变时不会瞬移
    for (const k of [0, 1, 2]) {
      q[k] = clamp(q[k], prev[k] - 0.05, prev[k] + 0.05);
    }
    // yaw 解缠绕后限幅
    let dTheta = theta - (opts.prevTheta ?? theta);
    while (dTheta > Math.PI) dTheta -= 2 * Math.PI;
    while (dTheta < -Math.PI) dTheta += 2 * Math.PI;
    const th = (opts.prevTheta ?? theta) + clamp(dTheta, -0.12, 0.12);
    q[3] = Math.cos(th / 2); q[6] = Math.sin(th / 2);
    diag.theta = th;
  }
  return { qpos: q, diag };
}

/** 29 个关节的限位表（导出给 verify_live.mjs 用） */
export function limitTable(spec) {
  return spec?.limits || FALLBACK_LIMITS;
}
