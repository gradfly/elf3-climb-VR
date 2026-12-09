/**
 * make_live_fixture.mjs —— 生成桌面回归用的合成人体骨架
 *
 * 用法：
 *   node tools/make_live_fixture.mjs                  # 生成全部 5 份
 *   node tools/make_live_fixture.mjs --only wave --frames 250
 *
 * 输出：web/assets/live_<name>.json + live_<name>.bin
 *   bin = float32-le，(nframes, 24, 8) 行优先；每个关节 = p[3] + q[4] + valid[1]
 *   24 个关节的顺序直接 import 自 js/body.js，绝不手写第二份。
 *
 * 坐标系：WebXR local-floor，Y-up，米，用户面朝 three -Z（右手方向 +X）。
 * 关节位置按成年人近似骨长构造，微蹲 A-pose 与 ELF3 的默认姿态语义对齐。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CANON } from '../js/body.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ASSETS = path.resolve(__dirname, '../assets');
const FPS = 50;
const STRIDE = 8;

function arg(name, def) {
  const i = process.argv.indexOf(`--${name}`);
  if (i === -1) return def;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : v;
}
const ONLY = arg('only', null);
const FRAMES = Number(arg('frames', 250));

// ---------------------------------------------------------------- 人体几何
/** 静态 A-pose（微蹲）：key = canonical 名，value = [x,y,z] */
function apose() {
  const p = {
    'hips': [0, 0.95, 0],
    'left-hip': [-0.09, 0.92, 0], 'right-hip': [0.09, 0.92, 0],
    'spine1': [0, 1.10, 0], 'spine2': [0, 1.28, 0], 'spine3': [0, 1.42, 0],
    'neck': [0, 1.55, 0], 'head': [0, 1.70, 0],
    'left-collar': [-0.10, 1.42, 0], 'right-collar': [0.10, 1.42, 0],
    'left-shoulder': [-0.20, 1.40, 0], 'right-shoulder': [0.20, 1.40, 0],
  };
  // 两连杆 IK 保证大腿/小腿骨长守恒
  const L1 = 0.42, L2 = 0.42;
  for (const side of ['left', 'right']) {
    const s = side === 'left' ? -1 : 1;
    const hip = [s * 0.10, 0.92, 0];
    const ankle = [s * 0.10, 0.08, 0.0];
    const knee = twoLink(hip, ankle, L1, L2, 1);
    p[`${side}-knee`] = knee;
    p[`${side}-ankle`] = ankle;
    p[`${side}-foot`] = [s * 0.10, 0.05, -0.14];
    const sh = p[`${side}-shoulder`];
    p[`${side}-elbow`] = [sh[0] + s * 0.04, sh[1] - 0.24, sh[2] + 0.02];
    p[`${side}-wrist`] = [sh[0] + s * 0.05, sh[1] - 0.48, sh[2] + 0.03];
    p[`${side}-hand`] = [sh[0] + s * 0.05, sh[1] - 0.55, sh[2] + 0.04];
  }
  return p;
}

/** 两连杆 IK：髋 → 膝 → 踝，膝朝 +Z（前）弯 */
function twoLink(hip, ankle, L1, L2, bend = 1) {
  const d = [ankle[0] - hip[0], ankle[1] - hip[1], ankle[2] - hip[2]];
  const D = Math.hypot(...d) || 1e-6;
  const u = d.map((x) => x / D);
  const a = (L1 * L1 - L2 * L2 + D * D) / (2 * D);
  const h = Math.sqrt(Math.max(0, L1 * L1 - a * a));
  // 垂直于 u、在 YZ 平面里朝 +Z 的方向
  let perp = [0, -u[2], u[1]];
  const pl = Math.hypot(...perp) || 1e-6;
  perp = perp.map((x) => (x / pl) * bend);
  return [
    hip[0] + u[0] * a + perp[0] * h,
    hip[1] + u[1] * a + perp[1] * h,
    hip[2] + u[2] * a + perp[2] * h,
  ];
}

/** 绕 hips 做 yaw 旋转 + 整体平移（用于 walk） */
function transformPose(p, yaw, shift) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  const o = p.hips;
  const out = {};
  for (const [k, v] of Object.entries(p)) {
    const dx = v[0] - o[0], dz = v[2] - o[2];
    out[k] = [
      o[0] + dx * c + dz * s + shift[0],
      v[1] + shift[1],
      o[2] - dx * s + dz * c + shift[2],
    ];
  }
  return out;
}

// ---------------------------------------------------------------- 动作生成
function poseAt(kind, i, n) {
  const t = i / (n - 1 || 1);          // 0..1
  const p = apose();

  if (kind === 'wave') {
    // 用户右臂（+X 侧）从下垂摆到侧上举再回来，验左右镜像
    const phi = 2.05 * (0.5 - 0.5 * Math.cos(2 * Math.PI * t));
    const sh = p['right-shoulder'];
    const dir = [Math.sin(phi), -Math.cos(phi), 0.08];
    p['right-elbow'] = [sh[0] + 0.24 * dir[0], sh[1] + 0.24 * dir[1], sh[2] + 0.24 * dir[2]];
    p['right-wrist'] = [sh[0] + 0.48 * dir[0], sh[1] + 0.48 * dir[1], sh[2] + 0.48 * dir[2]];
    p['right-hand'] = [sh[0] + 0.55 * dir[0], sh[1] + 0.55 * dir[1], sh[2] + 0.55 * dir[2]];
    return { pose: p, valid: null };
  }

  if (kind === 'squat') {
    const s = 0.5 - 0.5 * Math.cos(2 * Math.PI * t);   // 0..1..0
    const hipY = 0.95 - 0.30 * s;
    const shift = [0, hipY - 0.95, 0];
    const moved = transformPose(p, 0, shift);
    for (const side of ['left', 'right']) {
      const sg = side === 'left' ? -1 : 1;
      const hip = [sg * 0.10, 0.92 + shift[1], 0];
      const ankle = [sg * 0.10, 0.08, 0];
      moved[`${side}-knee`] = twoLink(hip, ankle, 0.42, 0.42, 1);
    }
    return { pose: moved, valid: null };
  }

  if (kind === 'walk') {
    // 1 m 前进（three -Z）+ 原地转身 90°，验基座 1:1
    const yaw = (Math.PI / 2) * t;
    const shift = [0, 0, -1.0 * t];
    // 双腿交替抬（步态），只动膝/踝/脚，不动肩（保证 f 只由 yaw 决定）
    for (const side of ['left', 'right']) {
      const sg = side === 'left' ? -1 : 1;
      const ph = 2 * Math.PI * t * 2 + (side === 'left' ? 0 : Math.PI);
      const lift = Math.max(0, Math.sin(ph)) * 0.12;
      p[`${side}-ankle`][1] += lift;
      p[`${side}-foot`][1] += lift;
      p[`${side}-foot`][2] += Math.sin(ph) * 0.08;
      const hip = p[`${side}-hip`];
      p[`${side}-knee`] = twoLink(hip, p[`${side}-ankle`], 0.42, 0.42, 1);
    }
    return { pose: transformPose(p, yaw, shift), valid: null };
  }

  if (kind === 'lost') {
    // 基于 wave，但每 2 帧重复（≈30 Hz），且第 100~150 帧丢左臂 3 个关节
    const phi = 1.4 * (0.5 - 0.5 * Math.cos(2 * Math.PI * t));
    const sh = p['left-shoulder'];
    const dir = [-Math.sin(phi), -Math.cos(phi), 0.08];
    p['left-elbow'] = [sh[0] + 0.24 * dir[0], sh[1] + 0.24 * dir[1], sh[2] + 0.24 * dir[2]];
    p['left-wrist'] = [sh[0] + 0.48 * dir[0], sh[1] + 0.48 * dir[1], sh[2] + 0.48 * dir[2]];
    p['left-hand'] = [sh[0] + 0.55 * dir[0], sh[1] + 0.55 * dir[1], sh[2] + 0.55 * dir[2]];
    const invalid = (i >= 100 && i < 150)
      ? new Set(['left-elbow', 'left-wrist', 'left-hand']) : null;
    return { pose: p, valid: invalid };
  }

  return { pose: p, valid: null };   // apose
}

// ---------------------------------------------------------------- 写文件
function write(kind, n) {
  const buf = new Float32Array(n * CANON.length * STRIDE);
  for (let i = 0; i < n; i++) {
    const srcIdx = kind === 'lost' ? Math.floor(i / 2) : i;   // 30 Hz：两帧用同一姿态
    const { pose, valid } = poseAt(kind, srcIdx, n);
    for (let ci = 0; ci < CANON.length; ci++) {
      const name = CANON[ci];
      const o = (i * CANON.length + ci) * STRIDE;
      const p = pose[name] || [0, 0, 0];
      buf[o] = p[0]; buf[o + 1] = p[1]; buf[o + 2] = p[2];
      buf[o + 3] = 0; buf[o + 4] = 0; buf[o + 5] = 0; buf[o + 6] = 1;   // q = identity
      buf[o + 7] = valid && valid.has(name) ? 0 : 1;                      // valid
    }
  }
  const binName = `live_${kind}.bin`;
  fs.mkdirSync(ASSETS, { recursive: true });
  fs.writeFileSync(path.join(ASSETS, binName), Buffer.from(buf.buffer));
  const meta = {
    bin: binName,
    name: kind,
    fps: FPS,
    nframes: n,
    joints: CANON,
    jointStride: STRIDE,
    qposFormat: 'float32-le, row-major, (nframes, 24, 8) = p[3]+q[4]+valid[1]',
    kind,
    note: {
      apose: '静态微蹲 A-pose，供标定',
      wave: '用户右臂上举，验左右镜像',
      squat: '下蹲起立，两连杆 IK 守恒骨长',
      walk: '前进 1 m + 转身 90°，验基座 1:1',
      lost: '30 Hz + 第 100~150 帧丢左臂 3 关节，验降级',
    }[kind] || '',
  };
  fs.writeFileSync(path.join(ASSETS, `live_${kind}.json`),
    JSON.stringify(meta, null, 2) + '\n');
  console.log(`  ${binName}: ${n} 帧 × ${CANON.length} 关节 × ${STRIDE} = ${buf.byteLength} B`);
}

const KINDS = ['apose', 'wave', 'squat', 'walk', 'lost'];
console.log('生成合成人体骨架 fixture：');
for (const k of (ONLY ? [ONLY] : KINDS)) {
  if (!KINDS.includes(k)) { console.error(`未知 fixture: ${k}`); process.exit(1); }
  write(k, FRAMES);
}
console.log('完成（这些文件不进 manifest.json，浏览器按名字直接 fetch）。');
