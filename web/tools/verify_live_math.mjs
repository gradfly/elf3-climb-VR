/**
 * verify_live_math.mjs —— 纯 Node 数值自检（不需要浏览器 / 头显）
 *
 * 用真实的 web/assets/elf3.xml 编译 MuJoCo 模型，验证：
 *   1) buildRobotSpec 能从 data.xpos/xmat 实测出 13 条链的默认方向、29 个关节轴与限位；
 *   2) BodyCalibrator 能用 live_apose.bin 完成 1 s 标定；
 *   3) retarget 在 wave / squat / walk / lost 四份 fixture 上：
 *      - 关节零越界、单帧跳变 ≤0.15 rad
 *      - 基座 1:1（walk 前进 1 m、转身 90°）
 *      - 镜像左右正确（wave 只动机器人 l_shoulder_x）
 *      - 骨骼方向夹角均值 ≤12°
 *      - 全程无 NaN
 *
 * 用法：node tools/verify_live_math.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '../vendor/mujoco.js';
import {
  CANON, BodyCalibrator, FixtureBodySource, REQUIRED,
} from '../js/body.js';
import {
  JOINT_NAMES, N_JOINTS, NQ, DEFAULT_JOINT_POS, ROBOT_CHAINS,
  buildRobotSpec, retarget,
} from '../js/retarget.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ASSETS = path.resolve(__dirname, '../assets');
let failed = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? '  [OK]  ' : '  [FAIL]'} ${name}${detail ? ' — ' + detail : ''}`);
  if (!ok) failed++;
};

function loadFixture(kind) {
  const meta = JSON.parse(fs.readFileSync(path.join(ASSETS, `live_${kind}.json`), 'utf8'));
  const buf = fs.readFileSync(path.join(ASSETS, meta.bin));
  return new FixtureBodySource({ meta, frames: new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4), stride: meta.jointStride });
}

function compileModel(mujoco) {
  const manifest = JSON.parse(fs.readFileSync(path.join(ASSETS, 'manifest.json'), 'utf8'));
  const vfs = new mujoco.MjVFS();
  for (const f of manifest.files) {
    vfs.addBuffer(f.path, new Uint8Array(fs.readFileSync(path.join(ASSETS, f.path))));
  }
  const xml = fs.readFileSync(path.join(ASSETS, manifest.entry), 'utf8');
  const model = mujoco.MjModel.from_xml_string(xml, vfs);
  const data = new mujoco.MjData(model);
  mujoco.mj_forward(model, data);
  return { model, data };
}

const mujoco = await loadMujoco();
const { model, data } = compileModel(mujoco);
check('模型 nq = 36', model.nq === NQ, `nq=${model.nq}`);

// 落地对齐后的基准（与 main.js:471-482 同义）
const base0 = [0, 0, 1.1];
const qCalib = new Float64Array(NQ);
qCalib.set([0, 0, 0, 1, 0, 0, 0]);
qCalib[2] = base0[2];
for (let j = 0; j < N_JOINTS; j++) qCalib[7 + j] = DEFAULT_JOINT_POS[j];

const spec = buildRobotSpec({
  mujoco, model, data, kinematics: mujoco.mj_forward, qCalib,
});
check('13 条链默认方向全部实测成功',
  spec.warnings.filter((w) => w.includes('兜底')).length === 0,
  spec.warnings.length ? spec.warnings.join(' | ') : '无告警');
// 父链层级必须与模型 body 树一致：retarget() 把父链旋转往下传，传错就是在给
// 一个不相干的刚体加旋转，方向会悄悄错而且不触发任何其它告警。
check('父链层级与模型 body 树一致（无结构告警）',
  spec.warnings.filter((w) => w.includes('祖先') || w.includes('parent=')).length === 0,
  spec.warnings.join(' | ') || '无告警');
check('29 个关节限位有效（hi > lo）',
  spec.limits.every(([lo, hi]) => hi - lo > 0.05),
  `范围样例 waist=${spec.limits[0].map((v) => v.toFixed(2))}`);
console.log('  链默认方向（mj 本体）：');
for (const c of ROBOT_CHAINS) {
  console.log(`    ${c.id.padEnd(12)} ${spec.dirs[c.id].map((v) => v.toFixed(3)).join(', ')}`
    + `   parent=${c.parent ?? '-'}`);
}

// ---- R5：默认方向合理性 ----
// dir.axis / dir.farGeom 取错轴会引入恒定偏置，而且不会触发 spec.warnings，
// 只能靠这里的几何断言兜住。
const deg = (a, b) => Math.acos(Math.max(-1, Math.min(1,
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) * 180 / Math.PI;
const D = (id) => spec.dirs[id];
check('R5 默认方向：躯干（骨盆→胸腔）≈ +Z', D('torso')[2] > 0.9,
  `torso=${D('torso').map((v) => v.toFixed(2))}`);
for (const id of ['l-thigh', 'r-thigh', 'l-shank', 'r-shank',
  'l-upperarm', 'r-upperarm', 'l-forearm', 'r-forearm']) {
  check(`R5 默认方向：${id} 朝下（z < 0）`, D(id)[2] < 0,
    `${id}=${D(id).map((v) => v.toFixed(2))}`);
}
{
  const a = deg(D('l-hand'), D('l-forearm')), b = deg(D('r-hand'), D('r-forearm'));
  check('R5 默认方向：手掌与前臂夹角 < 75°（手掌应顺着前臂）', a < 75 && b < 75,
    `l=${a.toFixed(1)}° r=${b.toFixed(1)}°`);
}
{
  const a = deg(D('l-foot'), D('l-shank')), b = deg(D('r-foot'), D('r-shank'));
  check('R5 默认方向：脚掌与小腿夹角 ∈ [50°, 140°]（脚掌大致垂直于小腿）',
    a >= 50 && a <= 140 && b >= 50 && b <= 140, `l=${a.toFixed(1)}° r=${b.toFixed(1)}°`);
}

// 标定
const apose = loadFixture('apose');
const cal = new BodyCalibrator({ durationMs: 1000, minFrames: 25 });
for (let i = 0; i < 50; i++) cal.push(apose.frameAt(i));
const cr = cal.finish();
check('apose 标定成功', cr.ok, cr.ok ? `p0=${cr.calib.p0.map((v) => v.toFixed(2))} psi0=${cr.calib.psi0.toFixed(3)}` : cr.reason);
if (!cr.ok) process.exit(1);
const calib = cr.calib;

// 工具：跑一段 fixture
function run(kind, mirror = true) {
  const fx = loadFixture(kind);
  const rows = [];
  let prev = null, prevTheta = null;
  for (let i = 0; i < fx.meta.nframes; i++) {
    const frame = fx.frameAt(i);
    const r = retarget(calib, frame, spec, {
      mirror, distance: 2.6, qCalib: DEFAULT_JOINT_POS,
      base0, zCalib: base0[2], dt: 1 / fx.meta.fps,
      prevQpos: prev, prevTheta, slew: 0.15,
    });
    rows.push(r);
    prev = r.qpos; prevTheta = r.diag.theta ?? r.diag.yaw + (mirror ? Math.PI : 0);
  }
  return rows;
}

function stats(rows) {
  let clipped = 0, maxJump = 0, nan = 0, maxBase = 0;
  const per = {};      // chainId -> 逐帧夹角（deg），含饱和帧
  const free = {};     // chainId -> 仅「未顶限位」的帧
  const satN = {};     // chainId -> 顶限位的帧数
  for (let i = 0; i < rows.length; i++) {
    const q = rows[i].qpos;
    for (let k = 0; k < NQ; k++) if (!Number.isFinite(q[k])) nan++;
    for (let j = 0; j < N_JOINTS; j++) {
      const [lo, hi] = spec.limits[j];
      if (q[7 + j] < lo - 1e-6 || q[7 + j] > hi + 1e-6) clipped++;
      if (i > 0) maxJump = Math.max(maxJump, Math.abs(q[7 + j] - rows[i - 1].qpos[7 + j]));
    }
    for (const [id, v] of Object.entries(rows[i].diag.boneAngle)) {
      (per[id] ||= []).push(v);
      if (rows[i].diag.saturated?.[id]) satN[id] = (satN[id] || 0) + 1;
      else (free[id] ||= []).push(v);
    }
    if (i > 0) {
      for (const k of [0, 1, 2]) maxBase = Math.max(maxBase, Math.abs(q[k] - rows[i - 1].qpos[k]));
    }
  }
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
  const pct = (a, p) => {
    const s = a.slice().sort((x, y) => x - y);
    return s.length ? s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))] : 0;
  };
  const chains = {};
  for (const [id, arr] of Object.entries(per)) {
    const fr = free[id] || [];
    chains[id] = {
      mean: +mean(arr).toFixed(1), p95: +pct(arr, 0.95).toFixed(1), n: arr.length,
      // 关节未顶限位时的残差 = 纯算法误差；顶限位的帧单独统计（硬件极限）
      freeMean: +mean(fr).toFixed(1), freeP95: +pct(fr, 0.95).toFixed(1), freeN: fr.length,
      sat: satN[id] || 0,
    };
  }
  const all = Object.values(per).flat();
  return {
    clipped, nan, maxJump: +maxJump.toFixed(4), maxBase: +maxBase.toFixed(4),
    meanAngle: +mean(all).toFixed(1), p95Angle: +pct(all, 0.95).toFixed(1),
    chains,
  };
}

// 8 条主肢链：p95 ≤25°、均值 ≤12°（计划 §8，不允许放宽）
const MAJOR = ['l-thigh', 'r-thigh', 'l-shank', 'r-shank',
  'l-upperarm', 'r-upperarm', 'l-forearm', 'r-forearm'];
// 手（腕 3 DoF）/ 脚（踝 2 DoF，且踝俯仰限位只有 ±20°）：单独统计，不套 25°
const MINOR = ['l-hand', 'r-hand', 'l-foot', 'r-foot'];

const results = {};
for (const kind of ['wave', 'squat', 'walk', 'lost']) {
  const rows = run(kind);
  const s = stats(rows);
  results[kind] = { rows, s };
  check(`${kind}: 无 NaN`, s.nan === 0, `nan=${s.nan}`);
  check(`${kind}: 关节零越界`, s.clipped === 0, `clipped=${s.clipped}`);
  check(`${kind}: 单帧跳变 ≤0.15 rad`, s.maxJump <= 0.1501, `max=${s.maxJump}`);
  console.log(`  ${kind} 逐链骨骼方向夹角（deg）  整体 mean=${s.meanAngle}° p95=${s.p95Angle}°`);
  for (const id of [...MAJOR, 'torso', ...MINOR]) {
    const c = s.chains[id];
    if (!c) { console.log(`    ${id.padEnd(12)} （无数据）`); continue; }
    const tag = MAJOR.includes(id) ? '主肢' : (id === 'torso' ? '躯干' : '手/脚');
    console.log(`    ${id.padEnd(12)} ${tag}  全部 mean=${String(c.mean).padStart(5)}° p95=${String(c.p95).padStart(5)}°`
      + `  | 未饱和 ${String(c.freeN).padStart(3)} 帧 mean=${String(c.freeMean).padStart(5)}° p95=${String(c.freeP95).padStart(5)}°`
      + `  | 顶限位 ${c.sat} 帧`);
  }
  // 验收只看「关节未顶限位」的帧：顶限位时的残差是硬件给的（ELF3 肩在 117° 侧举会顶死）
  const bad = MAJOR.filter((id) => !s.chains[id]
    || (s.chains[id].freeN > 0 && (s.chains[id].freeP95 > 25 || s.chains[id].freeMean > 12)));
  check(`${kind}: 8 条主肢链（未顶限位帧）p95 ≤25° 且均值 ≤12°`, bad.length === 0,
    bad.length ? `超标: ${bad.map((id) => `${id}(mean=${s.chains[id]?.freeMean} p95=${s.chains[id]?.freeP95})`).join(' ')}`
      : MAJOR.map((id) => `${id}=${s.chains[id]?.freeP95 ?? '-'}`).join(' '));
  check(`${kind}: 躯干均值 ≤8°`, !s.chains.torso || s.chains.torso.mean <= 8,
    `torso mean=${s.chains.torso?.mean}° p95=${s.chains.torso?.p95}°`);
  const minorBad = MINOR.filter((id) => s.chains[id] && s.chains[id].p95 > 120);
  check(`${kind}: 手/脚 p95 < 120°（仅作健全性下限，不套 25°）`, minorBad.length === 0,
    MINOR.map((id) => `${id}=${s.chains[id]?.p95 ?? '-'}`).join(' '));
}

// 基座 1:1：walk 前后
{
  const rows = results.walk.rows;
  const a = rows[0].qpos, b = rows.at(-1).qpos;
  const dx = b[0] - a[0];
  check('walk: 前进 1 m → qpos[0] +1.0 m ±5 cm', Math.abs(dx - 1.0) < 0.05, `Δx=${dx.toFixed(3)} m`);
  const q0 = a[3] !== undefined ? 2 * Math.atan2(a[6], a[3]) : 0;
  const q1 = 2 * Math.atan2(b[6], b[3]);
  let dth = q1 - q0; while (dth > Math.PI) dth -= 2 * Math.PI; while (dth < -Math.PI) dth += 2 * Math.PI;
  check('walk: 转身 90° → yaw 变化 90°±5°', Math.abs(Math.abs(dth) - Math.PI / 2) < 5 * Math.PI / 180,
    `Δyaw=${(dth * 180 / Math.PI).toFixed(1)}°`);
}

// 镜像正确性：mirror=1 时右臂上举应只动机器人 l_shoulder_x
{
  const m1 = run('wave', true), m0 = run('wave', false);
  const idxL = JOINT_NAMES.indexOf('l_shoulder_x_joint') + 7;
  const idxR = JOINT_NAMES.indexOf('r_shoulder_x_joint') + 7;
  const amp = (rows, k) => {
    const v = rows.map((r) => r.qpos[k]);
    return Math.max(...v) - Math.min(...v);
  };
  const l1 = amp(m1, idxL), r1 = amp(m1, idxR);
  const l0 = amp(m0, idxL), r0 = amp(m0, idxR);
  check('镜像: mirror=1 右臂上举 → 机器人左肩动、右肩基本不动',
    l1 > 0.15 && l1 > r1 * 3, `l=${l1.toFixed(3)} r=${r1.toFixed(3)} rad`);
  check('镜像: mirror=0 右臂上举 → 机器人右肩动、左肩基本不动',
    r0 > 0.15 && r0 > l0 * 3, `l=${l0.toFixed(3)} r=${r0.toFixed(3)} rad`);
}

console.log(`\n${failed === 0 ? '全部通过' : `${failed} 项失败`}`);
process.exit(failed === 0 ? 0 : 1);
