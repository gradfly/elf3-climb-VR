/**
 * body.js —— PICO WebXR Full Body Tracking 的人体骨架采样层
 *
 * 职责：把「设备实现不确定的 XRBody」统一成 24 个 canonical 关节的 BodyFrame，
 *      外加 One-Euro 平滑、丢失保持、1 s 标定、桌面 fixture 数据源。
 *
 * 硬件约定（见 docs/webxr_live_mirror.md）：
 *   PICO 4 Ultra + 头显 + 左右手柄 + 体感追踪器 ×3（2 脚踝 + 1 腰）。
 *   PICO 的多模态 AI 追踪算法把「头显 + 手柄 + 腿部/腰部追踪器」融合解算成
 *   24 个人体关节位姿，浏览器通过 XRFrame.body 拿到的是**融合后的骨架**，
 *   读不到单个追踪器的原始位姿。因此这里不需要、也不要去读手柄位姿做主链路。
 *
 * WebXR Body Tracking 的实现细节在公开文档里并不完整（84 关节草案 / PICO 24
 * 关节枚举 / 数字索引三种形态都有可能），所以本模块做三件事：
 *   1) 首次进入会话时 discover()，把设备暴露的关节名/索引自动映射到 canonical；
 *   2) 之后每帧只走探测到的那条路径，只取 20 个必需关节的 pose；
 *   3) 关节 pose 为 null / 刷新率只有 30 Hz 时，平滑层做保持与插值。
 */

// ---------------------------------------------------------------- 骨架定义
/** PICO BodyTrackerRole 0..23 的 canonical 名（顺序即索引） */
export const CANON = [
  'hips', 'left-hip', 'right-hip', 'spine1',
  'left-knee', 'right-knee', 'spine2',
  'left-ankle', 'right-ankle', 'spine3',
  'left-foot', 'right-foot', 'neck',
  'left-collar', 'right-collar', 'head',
  'left-shoulder', 'right-shoulder', 'left-elbow', 'right-elbow',
  'left-wrist', 'right-wrist', 'left-hand', 'right-hand',
];
export const N_CANON = CANON.length;

/**
 * WebXR Body Tracking 草案（84 关节）→ canonical。
 * 草案把「骨骼姿态存在近端关节」，例如 left-lower-leg = 左膝（小腿骨），
 * 所以 left-upper-leg 对应 LEFT_HIP、left-arm-upper 对应 LEFT_SHOULDER。
 */
const WEBXR_ALIAS = {
  'root': 'hips', 'hips': 'hips', 'pelvis': 'hips',
  'spine-lower': 'spine1', 'spine-middle': 'spine2',
  'spine-upper': 'spine3', 'chest': 'spine3',
  'neck': 'neck', 'head': 'head',
};
for (const side of ['left', 'right']) {
  const S = side === 'left' ? 'L' : 'R';
  Object.assign(WEBXR_ALIAS, {
    [`${side}-upper-leg`]: `${side}-hip`,
    [`${side}-lower-leg`]: `${side}-knee`,
    [`${side}-foot-ankle-twist`]: `${side}-ankle`,
    [`${side}-foot-ankle`]: `${side}-ankle`,
    [`${side}-foot-subtalar`]: `${side}-foot`,
    [`${side}-foot-transverse`]: `${side}-foot`,
    [`${side}-foot-ball`]: `${side}-foot`,
    [`${side}-scapula`]: `${side}-collar`,
    [`${side}-shoulder`]: `${side}-shoulder`,
    [`${side}-arm-upper`]: `${side}-shoulder`,
    [`${side}-arm-lower`]: `${side}-elbow`,
    [`${side}-hand-wrist-twist`]: `${side}-wrist`,
    [`${side}-hand-wrist`]: `${side}-wrist`,
    [`${side}-hand-palm`]: `${side}-hand`,
  });
  void S;
}

/** PICO SDK 枚举名（大小写不敏感）→ canonical */
const PICO_ALIAS = {};
for (let i = 0; i < N_CANON; i++) {
  const c = CANON[i];
  const up = c.replace(/-/g, '_').toUpperCase();
  PICO_ALIAS[up] = c;
  PICO_ALIAS[`ROLE_${up}`] = c;
  PICO_ALIAS[`BODY_${up}`] = c;
  PICO_ALIAS[c] = c;
}
// SDK 里的别名
Object.assign(PICO_ALIAS, {
  PELVIS: 'hips', SPINE1: 'spine1', SPINE2: 'spine2', SPINE3: 'spine3',
  NECK: 'neck', HEAD: 'head',
});

/** 只取这些关节做重定向 / 标定（20 个，够覆盖 29 个机器人关节） */
export const REQUIRED = [
  'hips', 'spine3', 'neck',
  'left-hip', 'left-knee', 'left-ankle', 'left-foot',
  'right-hip', 'right-knee', 'right-ankle', 'right-foot',
  'left-shoulder', 'left-elbow', 'left-wrist', 'left-hand',
  'right-shoulder', 'right-elbow', 'right-wrist', 'right-hand',
];
/** 关键关节：连续丢失超过 1 s 就判 LOST */
export const CRITICAL = ['hips', 'left-hip', 'right-hip', 'left-shoulder', 'right-shoulder'];

/** 人体骨骼段（近端 → 远端），方向 = normalize(p[b] - p[a]) */
export const HUMAN_SEGMENTS = [
  { id: 'torso', a: 'hips', b: 'spine3' },
  { id: 'l-thigh', a: 'left-hip', b: 'left-knee' },
  { id: 'l-shank', a: 'left-knee', b: 'left-ankle' },
  { id: 'l-foot', a: 'left-ankle', b: 'left-foot' },
  { id: 'r-thigh', a: 'right-hip', b: 'right-knee' },
  { id: 'r-shank', a: 'right-knee', b: 'right-ankle' },
  { id: 'r-foot', a: 'right-ankle', b: 'right-foot' },
  { id: 'l-upperarm', a: 'left-shoulder', b: 'left-elbow' },
  { id: 'l-forearm', a: 'left-elbow', b: 'left-wrist' },
  { id: 'l-hand', a: 'left-wrist', b: 'left-hand' },
  { id: 'r-upperarm', a: 'right-shoulder', b: 'right-elbow' },
  { id: 'r-forearm', a: 'right-elbow', b: 'right-wrist' },
  { id: 'r-hand', a: 'right-wrist', b: 'right-hand' },
];

// ---------------------------------------------------------------- 小工具
export const vsub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const vlen = (a) => Math.hypot(a[0], a[1], a[2]);
export function vnorm(a) {
  const n = vlen(a);
  return n > 1e-9 ? [a[0] / n, a[1] / n, a[2] / n] : [0, 0, 0];
}
export const vdot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const vcross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const vscale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const vadd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** 骨骼方向；缺任一关节返回 null */
export function segDir(frame, seg) {
  const a = frame?.joints?.[seg.a];
  const b = frame?.joints?.[seg.b];
  if (!a?.valid || !b?.valid) return null;
  const d = vnorm(vsub(b.p, a.p));
  return vlen(d) > 0.5 ? d : null;
}

/** 空白关节 */
function emptyJoint() { return { p: [0, 0, 0], q: [0, 0, 0, 1], valid: false }; }
export function emptyFrame(t = 0) {
  const joints = {};
  for (const n of CANON) joints[n] = emptyJoint();
  return { t, joints, source: 'none' };
}

/** 关节四元数符号对齐（相邻帧最短路径） */
function alignQuat(prev, cur) {
  if (vdot4(prev, cur) < 0) return [-cur[0], -cur[1], -cur[2], -cur[3]];
  return cur;
}
const vdot4 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
function nlerpQuat(a, b, k) {
  let q = alignQuat(a, b);
  const r = [
    a[0] + (q[0] - a[0]) * k, a[1] + (q[1] - a[1]) * k,
    a[2] + (q[2] - a[2]) * k, a[3] + (q[3] - a[3]) * k,
  ];
  const n = Math.hypot(r[0], r[1], r[2], r[3]) || 1;
  return [r[0] / n, r[1] / n, r[2] / n, r[3] / n];
}

// ---------------------------------------------------------------- One-Euro
/** 一维 One-Euro 滤波器（低延迟去抖，慢速时更狠、快速时自动放开） */
class OneEuro {
  constructor(minCutoff = 1.2, beta = 0.02, dCutoff = 1.0) {
    this.minCutoff = minCutoff; this.beta = beta; this.dCutoff = dCutoff;
    this.x = null; this.dx = 0; this.t = 0;
  }
  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / Math.max(dt, 1e-4));
  }
  push(v, tSec) {
    if (this.x === null) { this.x = v; this.t = tSec; return v; }
    const dt = Math.max(1e-4, Math.min(0.1, tSec - this.t));
    this.t = tSec;
    const dv = (v - this.x) / dt;
    const ad = OneEuro.alpha(this.dCutoff, dt);
    this.dx += ad * (dv - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    const a = OneEuro.alpha(cutoff, dt);
    this.x += a * (v - this.x);
    return this.x;
  }
  reset() { this.x = null; this.dx = 0; }
}

// ---------------------------------------------------------------- 设备采样
/**
 * 从 XRBody 里取出某个 canonical 关节的 XRSpace。
 * 兼容四种实现：
 *   a) WebXR 草案：body.get('left-upper-leg') 返回 XRBodySpace，size=84
 *   b) PICO SDK 风格：body.get('LEFT_HIP') / body['LEFT_HIP']
 *   c) 数字索引：body.get(1) / body[1] / body.joints[1]
 *   d) Map-like：可迭代 [name, space]
 */
export class BodySource {
  constructor({ log = () => {} } = {}) {
    this.log = log;
    this.scheme = null;       // 'name' | 'index' | 'array'
    this.lookup = null;       // canonical -> 传给 body.get() 的 key
    this.available = [];      // 设备实际暴露的 key 列表（探测报告用）
    this.filters = new Map(); // canonical -> OneEuro[3]
    this.prev = null;         // 上一帧平滑结果
    this.lastValid = new Map(); // canonical -> {p,q,t}
    this.holdMs = 250;
    this.minCutoff = 1.2;
    this.jointHz = 0;
    this._lastPoseT = 0;
    this._poseIntervals = [];
  }

  /** 列出 XRBody 暴露的所有 key（尽量不假设接口） */
  static keysOf(body) {
    const keys = [];
    if (body == null) return keys;
    if (typeof body.keys === 'function') {
      try { for (const k of body.keys()) keys.push(k); } catch { /* ignore */ }
    } else if (typeof body.forEach === 'function') {
      try { body.forEach((_sp, k) => keys.push(k)); } catch { /* ignore */ }
    } else if (body[Symbol.iterator]) {
      try {
        for (const item of body) keys.push(Array.isArray(item) ? item[0] : item);
      } catch { /* ignore */ }
    } else {
      for (const k of Object.keys(body)) keys.push(k);
    }
    return keys;
  }

  static spaceOf(body, key) {
    if (body == null || key === undefined) return null;
    try {
      if (typeof body.get === 'function') {
        const s = body.get(key);
        if (s) return s;
      }
    } catch { /* ignore */ }
    if (Array.isArray(body) && Number.isInteger(key)) return body[key] || null;
    try { return body[key] || null; } catch { return null; }
  }

  /** canonical 名的候选 key 列表（按优先级） */
  static candidates(canon, idx) {
    const out = [canon, idx];
    const up = canon.replace(/-/g, '_').toUpperCase();
    out.push(up, `ROLE_${up}`);
    for (const [k, v] of Object.entries(WEBXR_ALIAS)) if (v === canon) out.push(k);
    return out;
  }

  /**
   * 首次探测：确定 scheme / lookup，并生成 CapabilityReport 的关节部分。
   * @param {object} body XRFrame.body
   * @param {XRFrame} xrFrame
   * @param {XRSpace} refSpace
   */
  discover(body, xrFrame, refSpace) {
    const keys = BodySource.keysOf(body);
    this.available = keys.slice();
    if (!keys.length) return { ok: false, keys: [], scheme: null, mapped: 0 };

    // 优先名字方案：为每个 canonical 找一个能拿到有效 pose 的 key
    const nameLookup = {};
    let namedHits = 0;
    for (let i = 0; i < N_CANON; i++) {
      const c = CANON[i];
      for (const key of BodySource.candidates(c, i)) {
        const sp = BodySource.spaceOf(body, key);
        if (!sp) continue;
        let pose = null;
        try { pose = xrFrame.getPose(sp, refSpace); } catch { /* ignore */ }
        if (pose) { nameLookup[c] = key; namedHits++; break; }
      }
    }

    if (namedHits >= 12) {
      this.scheme = 'name';
      this.lookup = nameLookup;
      return { ok: true, keys, scheme: 'name', mapped: namedHits };
    }

    // 退化：纯数字索引 / 数组（PICO 24 关节枚举）
    const idxLookup = {};
    let idxHits = 0;
    for (let i = 0; i < N_CANON; i++) {
      for (const key of [i, String(i)]) {
        const sp = BodySource.spaceOf(body, key);
        if (!sp) continue;
        let pose = null;
        try { pose = xrFrame.getPose(sp, refSpace); } catch { /* ignore */ }
        if (pose) { idxLookup[CANON[i]] = key; idxHits++; break; }
      }
    }
    if (idxHits >= 12) {
      this.scheme = 'index';
      this.lookup = idxLookup;
      return { ok: true, keys, scheme: 'index', mapped: idxHits };
    }
    return { ok: false, keys, scheme: null, mapped: Math.max(namedHits, idxHits) };
  }

  /** 采样一帧 → BodyFrame（含平滑与丢失保持） */
  sample(xrFrame, refSpace, tMs) {
    const frame = emptyFrame(tMs);
    const body = xrFrame?.body;
    if (!body || !this.lookup) return null;
    frame.source = this.scheme;

    let any = false;
    let poseT = 0;
    for (const c of REQUIRED) {
      const key = this.lookup[c];
      if (key === undefined) continue;
      const sp = BodySource.spaceOf(body, key);
      if (!sp) continue;
      let pose = null;
      try { pose = xrFrame.getPose(sp, refSpace); } catch { /* ignore */ }
      if (!pose) continue;
      const tr = pose.transform;
      const p = [tr.position.x, tr.position.y, tr.position.z];
      const q = [tr.orientation.x, tr.orientation.y, tr.orientation.z, tr.orientation.w];
      if (!p.every(Number.isFinite) || !q.every(Number.isFinite)) continue;
      any = true;
      this.lastValid.set(c, { p, q, t: tMs });
      frame.joints[c] = { p: p.slice(), q: q.slice(), valid: true };
      // 刷新率统计：用 pose 自带的时间戳（拿不到就用 0，交给上层按帧计）
      if (Number.isFinite(pose.predictedDisplayTime)) poseT = pose.predictedDisplayTime;
    }
    if (!any) return null;

    this._trackHz(poseT, tMs);
    return this._smooth(frame, tMs);
  }

  _trackHz(poseT, tMs) {
    const t = poseT || tMs;
    if (this._lastPoseT && t > this._lastPoseT) {
      this._poseIntervals.push(t - this._lastPoseT);
      if (this._poseIntervals.length > 60) this._poseIntervals.shift();
      const sorted = this._poseIntervals.slice().sort((a, b) => a - b);
      const med = sorted[Math.floor(sorted.length / 2)] || 0;
      // tMs 是毫秒；若某实现给的是秒（med < 1），换算成 Hz 时用 1/med
      this.jointHz = med > 0 ? (med < 1 ? 1 / med : 1000 / med) : 0;
    }
    this._lastPoseT = t;
  }

  /** One-Euro 平滑 + 短时速度外推（超过 holdMs 就标记 invalid） */
  _smooth(frame, tMs) {
    const tSec = tMs / 1000;
    const out = emptyFrame(tMs);
    out.source = frame.source;
    for (const c of REQUIRED) {
      const j = frame.joints[c];
      if (!j.valid) {
        const last = this.lastValid.get(c);
        if (last && tMs - last.t <= this.holdMs) {
          out.joints[c] = { p: last.p.slice(), q: last.q.slice(), valid: true };
        }
        continue;
      }
      let f = this.filters.get(c);
      if (!f) {
        f = [new OneEuro(this.minCutoff), new OneEuro(this.minCutoff), new OneEuro(this.minCutoff)];
        this.filters.set(c, f);
      }
      const p = [f[0].push(j.p[0], tSec), f[1].push(j.p[1], tSec), f[2].push(j.p[2], tSec)];
      const prevQ = this.prev?.joints?.[c]?.q;
      const q = prevQ ? nlerpQuat(prevQ, j.q, 0.5) : j.q.slice();
      out.joints[c] = { p, q, valid: true };
    }
    this.prev = out;
    return out;
  }

  setTrackingHz(hz) {
    this.minCutoff = hz > 0 && hz < 45 ? 0.5 : 1.2;
    for (const fs of this.filters.values()) for (const f of fs) f.minCutoff = this.minCutoff;
  }

  reset() {
    this.filters.clear(); this.prev = null; this.lastValid.clear();
    this._poseIntervals.length = 0; this._lastPoseT = 0; this.jointHz = 0;
  }
}

/** 真机数据源（在 BodySource 上包一层会话绑定与探测） */
export class BodyTracker extends BodySource {
  constructor(o = {}) { super(o); this.session = null; this.refSpace = null; }
  bind(session, refSpace) { this.session = session; this.refSpace = refSpace; }
  read(xrFrame, tMs) {
    if (!this.refSpace) return null;
    return this.sample(xrFrame, this.refSpace, tMs);
  }
}

// ---------------------------------------------------------------- 标定
function median(a) {
  if (!a.length) return NaN;
  const s = a.slice().sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * 1 秒「微蹲 A-pose」标定：采中位数，出 p0 / f0 / restDir / 骨长 / 质量门。
 * 不用 T-pose —— 机器人默认姿态是微蹲 + 手臂略外张，T-pose 会在标定瞬间
 * 把 shoulder_x 顶到限位上界（见 docs/webxr_live_mirror.md）。
 */
export class BodyCalibrator {
  constructor({ durationMs = 1000, minFrames = 25 } = {}) {
    this.durationMs = durationMs; this.minFrames = minFrames;
    this.frames = []; this.t0 = null;
  }
  get progress() {
    if (this.t0 === null || !this.frames.length) return 0;
    return clamp((this.frames[this.frames.length - 1].t - this.t0) / this.durationMs, 0, 1);
  }
  reset() { this.frames = []; this.t0 = null; }
  push(frame) {
    if (!frame) return false;
    if (this.t0 === null) this.t0 = frame.t;
    this.frames.push(frame);
    return frame.t - this.t0 >= this.durationMs && this.frames.length >= this.minFrames;
  }

  /** @returns {{ok:boolean, reason?:string, calib?:object}} */
  finish(opts = {}) {
    const F = this.frames;
    if (F.length < this.minFrames) return { ok: false, reason: `标定帧数不足（${F.length}/${this.minFrames}）` };

    const p0 = [0, 1, 2].map((i) => median(F.map((f) => f.joints.hips?.p?.[i]).filter(Number.isFinite)));
    if (!p0.every(Number.isFinite)) return { ok: false, reason: 'hips 关节无效' };

    // 朝向：双肩连线决定「右手方向」，up × right = 前方（不依赖关节朝向约定）
    const ups = [0, 1, 0];
    const f0s = [];
    const psi0s = [];
    for (const f of F) {
      const ls = f.joints['left-shoulder'], rs = f.joints['right-shoulder'];
      if (!ls?.valid || !rs?.valid) continue;
      const r = vnorm(vsub(rs.p, ls.p));
      const fw = vnorm(vcross(ups, r));
      if (vlen(fw) < 0.5) continue;
      f0s.push(fw);
      psi0s.push(Math.atan2(-fw[0], -fw[2]));
    }
    if (f0s.length < F.length * 0.9) return { ok: false, reason: '双肩关节有效帧不足 90%' };
    const f0 = vnorm([0, 1, 2].map((i) => median(f0s.map((v) => v[i]))));
    const psi0 = Math.atan2(
      median(psi0s.map(Math.sin)), median(psi0s.map(Math.cos)),
    );

    // 地面：local-floor 下脚踝 ≈ 0.08 m；refSpace 退化为 local 时用脚底估计
    const footY = [];
    for (const f of F) {
      for (const n of ['left-ankle', 'right-ankle', 'left-foot', 'right-foot']) {
        const y = f.joints[n]?.p?.[1];
        if (Number.isFinite(y) && f.joints[n].valid) footY.push(y);
      }
    }
    const floorY = median(footY) - 0.06;
    const ankleYs = [];
    for (const f of F) {
      for (const n of ['left-ankle', 'right-ankle']) {
        const j = f.joints[n];
        if (j?.valid && Number.isFinite(j.p?.[1])) ankleYs.push(j.p[1]);
      }
    }
    // 基座 z 跟脚踝走而不是跟髋走：下蹲时髋下降但脚不动，机器人不该整体沉进地面。
    const ankleY = median(ankleYs);
    const floorSpread = footY.length
      ? Math.max(...footY.slice(-20)) - Math.min(...footY.slice(-20)) : 1;

    // 骨长 + 标定方向
    const boneLen = {}, restDir = {}, validRate = {};
    for (const seg of HUMAN_SEGMENTS) {
      const ds = [], ls = [];
      for (const f of F) {
        const a = f.joints[seg.a], b = f.joints[seg.b];
        if (!a?.valid || !b?.valid) continue;
        const d = vsub(b.p, a.p);
        const L = vlen(d);
        if (L < 0.02) continue;
        ls.push(L);
        ds.push(vnorm(d));
      }
      validRate[seg.id] = ds.length / F.length;
      boneLen[seg.id] = median(ls);
      restDir[seg.id] = ds.length
        ? vnorm([0, 1, 2].map((i) => median(ds.map((v) => v[i])))) : null;
    }

    // 质量门
    const crit = ['l-thigh', 'r-thigh', 'l-shank', 'r-shank', 'l-upperarm', 'r-upperarm'];
    for (const id of crit) {
      if (!(boneLen[id] > 0.05)) return { ok: false, reason: `骨长 ${id} 无效` };
      if (validRate[id] < 0.9) return { ok: false, reason: `${id} 有效帧不足 90%` };
    }
    const rel = (a, b) => Math.abs(a - b) / Math.max(a, b);
    if (rel(boneLen['l-thigh'], boneLen['r-thigh']) > 0.15) return { ok: false, reason: '左右大腿长度差 > 15%' };
    if (rel(boneLen['l-upperarm'], boneLen['r-upperarm']) > 0.15) return { ok: false, reason: '左右大臂长度差 > 15%' };
    if (floorSpread > 0.03 && opts.strictFloor !== false) {
      // 只警告，不拒绝：追踪器噪声下脚底抖动略大属正常
      opts.onWarn?.(`标定：脚底高度抖动 ${(floorSpread * 100).toFixed(1)} cm`);
    }
    const psiDrift = psi0s.length > 1
      ? Math.abs(psi0s[psi0s.length - 1] - psi0s[0]) / ((F.at(-1).t - F[0].t) / 1000 || 1) : 0;
    if (psiDrift > 10 * Math.PI / 180) return { ok: false, reason: '标定时朝向漂移 > 10°/s，请站定别动' };

    return {
      ok: true,
      calib: {
        p0, f0, psi0, floorY, ankleY, floorSpread,
        restDir, boneLen, validRate,
        frames: F.length,
        durationMs: F.at(-1).t - F[0].t,
        psiDrift,
      },
    };
  }
}

// ---------------------------------------------------------------- 桌面 fixture
/**
 * 与 BodyTracker 同接口的数据源，供没有头显时回归 / 调参。
 * 文件：live_<name>.json（meta）+ live_<name>.bin（float32，(nframes, 24*8)，
 *       每关节 p[3] + q[4] + valid[1]，顺序 = CANON）。由 tools/make_live_fixture.mjs 生成。
 */
export class FixtureBodySource extends BodySource {
  static async load(assetsBase, name) {
    const mres = await fetch(`${assetsBase}live_${name}.json`);
    if (!mres.ok) throw new Error(`live_${name}.json HTTP ${mres.status}`);
    const meta = await mres.json();
    // ⚠️ bin 的 URL 必须带查询串，否则本机会拿到 204 + 0 字节：
    // 实测 live_wave.bin → status=204 / arrayBuffer=0，而 live_wave.bin?x=1 → 200 / 192000 B
    // （motion_crab.bin 同样被吞）。motion.js 早就靠 `?v=<version>` 绕开了同一个问题，
    // 这里照做。fixture 每次进实时镜像只取一次，带版本串也顺便防了陈旧缓存。
    const ver = `${meta.nframes}-${meta.jointStride || 8}`;
    const res = await fetch(`${assetsBase}${meta.bin}?v=${encodeURIComponent(ver)}`);
    if (!res.ok) throw new Error(`${meta.bin} HTTP ${res.status}`);
    const buf = await res.arrayBuffer();
    const frames = new Float32Array(buf);
    const stride = meta.jointStride || 8;
    if (frames.length !== meta.nframes * N_CANON * stride) {
      throw new Error(`live_${name}.bin 长度不符：期望 ${meta.nframes * N_CANON * stride}，实际 ${frames.length}`);
    }
    return new FixtureBodySource({ meta, frames, stride });
  }

  constructor({ meta, frames, stride = 8 }) {
    super();
    this.meta = meta; this.frames = frames; this.stride = stride;
    this.scheme = 'fixture';
    this.t0 = null;
    this.timeMs = 0;
  }

  /** 按时间轴推进（桌面 rAF 驱动）；返回当前帧的 BodyFrame */
  read(_xrFrame, _refSpace, tMs) {
    if (this.t0 === null) this.t0 = tMs;
    this.timeMs = tMs - this.t0;
    const fps = this.meta.fps || 50;
    const fpos = (this.timeMs / 1000) * fps;
    const i0 = Math.floor(fpos) % this.meta.nframes;
    const i1 = (i0 + 1) % this.meta.nframes;
    const k = fpos - Math.floor(fpos);
    const out = emptyFrame(tMs);
    out.source = 'fixture';
    for (let ci = 0; ci < N_CANON; ci++) {
      const o0 = (i0 * N_CANON + ci) * this.stride;
      const o1 = (i1 * N_CANON + ci) * this.stride;
      const valid = this.frames[o0 + 7] > 0.5 && this.frames[o1 + 7] > 0.5;
      if (!valid) { out.joints[CANON[ci]] = emptyJoint(); continue; }
      const p = [0, 1, 2].map((d) => this.frames[o0 + d] + (this.frames[o1 + d] - this.frames[o0 + d]) * k);
      const q = nlerpQuat(
        [0, 1, 2, 3].map((d) => this.frames[o0 + 3 + d]),
        [0, 1, 2, 3].map((d) => this.frames[o1 + 3 + d]), k,
      );
      out.joints[CANON[ci]] = { p, q, valid: true };
    }
    return out;
  }

  /** 无头自检用：直接取第 n 帧，不推进时间 */
  frameAt(n) {
    const i = ((n % this.meta.nframes) + this.meta.nframes) % this.meta.nframes;
    const out = emptyFrame(n / (this.meta.fps || 50) * 1000);
    out.source = 'fixture';
    for (let ci = 0; ci < N_CANON; ci++) {
      const o = (i * N_CANON + ci) * this.stride;
      out.joints[CANON[ci]] = {
        p: [this.frames[o], this.frames[o + 1], this.frames[o + 2]],
        q: [this.frames[o + 3], this.frames[o + 4], this.frames[o + 5], this.frames[o + 6]],
        valid: this.frames[o + 7] > 0.5,
      };
    }
    return out;
  }
}
