/**
 * live.js —— PICO 体感追踪器实时镜像的驱动层
 *
 * 链路（全部在头显浏览器内，零外部实时通道）：
 *   XRFrame.body → BodyTracker → retarget() → data.qpos
 *     → mj_kinematics → mjScene.sync() → renderer.render（three XR 双目）
 *
 * 状态机：idle → probe → calibrating → live ⇄ lost；失败进 error。
 * 录制：50 Hz 固定步长，导出成与 motion_*.json/.bin 完全同构的文件，
 *       落盘后 ?motion=<name> 就能用现有 MotionPlayer 回放。
 */
import {
  CANON, REQUIRED, CRITICAL, BodyTracker, BodyCalibrator, FixtureBodySource,
  emptyFrame, segDir, HUMAN_SEGMENTS,
} from './body.js';
import {
  JOINT_NAMES, N_JOINTS, NQ, DEFAULT_JOINT_POS, ROBOT_CHAINS,
  buildRobotSpec, retarget,
} from './retarget.js';

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- 诊断上报
/** 沉浸态 DOM 不合成，console 也看不见 —— 统一 POST 到本机落盘再看 */
export function postLog(obj) {
  try {
    const line = JSON.stringify({ t: Date.now(), ...obj }) + '\n';
    const blob = new Blob([line], { type: 'application/x-ndjson' });
    if (navigator.sendBeacon) {
      if (navigator.sendBeacon('/__log', blob)) return;
    }
    fetch('/__log', { method: 'POST', body: line, keepalive: true }).catch(() => {});
  } catch { /* 诊断失败不能影响主流程 */ }
}

const b64 = (s) => btoa(unescape(encodeURIComponent(s)));

/**
 * 主路径：POST 到 server.mjs，直接写进 web/assets/，导出后立即可回放。
 *
 * ⚠️ raw jsonl 绝不能放 header：300 s × 50 Hz 的原始骨架有数 MB，而 Node 默认
 * --max-http-header-size 只有 16 KB，会直接 431 / 连接被拒。改为拼在 body 尾部，
 * 用 X-Live-Raw-Len 声明其字节数，server 从尾部切出来单独写 body_<name>.jsonl。
 * meta 很小（几百字节），继续走 base64 header 没问题。
 */
export async function uploadMotion(meta, bin, rawText = null) {
  const headers = {
    'Content-Type': 'application/octet-stream',
    'X-Live-Name': meta.name,
    'X-Live-Meta': b64(JSON.stringify(meta)),
  };
  let body = bin;
  if (rawText) {
    const raw = new TextEncoder().encode(rawText);
    const binBytes = new Uint8Array(bin);
    const out = new Uint8Array(binBytes.byteLength + raw.length);
    out.set(binBytes, 0);
    out.set(raw, binBytes.byteLength);
    headers['X-Live-Raw-Len'] = String(raw.length);
    body = out.buffer;
  }
  const res = await fetch('/__live_capture', { method: 'POST', headers, body });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

/** 回退：桌面 2D 页用 Blob 下载（PICO 沉浸态下载不可靠，不作主路径） */
export function downloadMotion(meta, bin) {
  const a = document.createElement('a');
  const url = URL.createObjectURL(new Blob([bin], { type: 'application/octet-stream' }));
  a.href = url; a.download = meta.bin;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
  const j = document.createElement('a');
  const jurl = URL.createObjectURL(new Blob([JSON.stringify(meta, null, 2)], { type: 'application/json' }));
  j.href = jurl; j.download = `motion_${meta.name}.json`;
  document.body.appendChild(j); j.click(); j.remove();
  setTimeout(() => URL.revokeObjectURL(jurl), 4000);
}

// ---------------------------------------------------------------- 录制
export class LiveRecorder {
  constructor({ fps = 50, nq = NQ, maxSeconds = 300, raw = true } = {}) {
    this.fps = fps; this.nq = nq; this.maxSeconds = maxSeconds; this.raw = raw;
    this.maxFrames = Math.floor(fps * maxSeconds);
    this.buf = new Float32Array(this.maxFrames * nq);
    this.rawLines = [];
    this.count = 0;
    this.acc = 0;
    this.lastT = null;
    this.prevQ = null;
    this.t0 = null;
    this.maxJump = 0;
    this.clipped = 0;
  }
  get seconds() { return this.count / this.fps; }

  /** @param {number} tMs @param {Float64Array} qpos @param {object} frame */
  push(tMs, qpos, frame, diag) {
    if (this.t0 === null) this.t0 = tMs;
    if (this.lastT === null) { this.lastT = tMs; this.prevQ = Float64Array.from(qpos); }
    let dt = (tMs - this.lastT) / 1000;
    if (!(dt > 0) || dt > 0.25) dt = 1 / this.fps;
    this.lastT = tMs;
    this.acc += dt;
    const step = 1 / this.fps;
    while (this.acc >= step && this.count < this.maxFrames) {
      const k = Math.min(1, this.acc / step);
      const o = this.count * this.nq;
      for (let c = 0; c < this.nq; c++) {
        const v = this.prevQ[c] + (qpos[c] - this.prevQ[c]) * k;
        this.buf[o + c] = v;
        if (!Number.isFinite(v)) this.buf[o + c] = 0;
      }
      if (this.count > 0) {
        const p = o - this.nq;
        for (let j = 7; j < this.nq; j++) {
          this.maxJump = Math.max(this.maxJump, Math.abs(this.buf[o + j] - this.buf[p + j]));
        }
      }
      if (this.raw) {
        this.rawLines.push(JSON.stringify({
          i: this.count, t: +(this.count * step).toFixed(3),
          qpos: Array.from(this.buf.subarray(o, o + this.nq), (v) => +v.toFixed(5)),
          joints: Object.fromEntries(REQUIRED.map((n) => [n, frame?.joints?.[n]?.p?.map((v) => +v.toFixed(4))])),
          clipped: diag?.clipped ?? 0,
        }));
      }
      this.clipped += diag?.clipped || 0;
      this.count++;
      this.acc -= step;
      this.prevQ = Float64Array.from(qpos);
    }
    return this.count >= this.maxFrames;   // true = 录满
  }

  finish(name, extra = {}) {
    const n = this.count;
    // 0 帧绝不能导出：nframes=0 会让 motion.js 的长度校验「0 === 0」放行，
    // 但 writeQpos 在 nframes=0 时 last=-1 / i1=-1 → _copyFrame(dst,-1) 读负索引，
    // 把整条 qpos 写成 NaN。调用方（stopRecord）见到 null 要直接放弃导出。
    if (n === 0) return null;
    const bin = this.buf.slice(0, n * this.nq).buffer;
    const stamp = new Date().toISOString().slice(0, 19);
    const meta = {
      bin: `motion_${name}.bin`,
      name,
      label: `实时镜像录制 ${name}`,
      generated: stamp,
      version: `${stamp}-${n}`,
      nframes: n,
      nq: this.nq,
      fps: this.fps,
      dt: +(1 / this.fps).toFixed(4),
      duration: +(n / this.fps).toFixed(3),
      qposFormat: 'float32-le, row-major, (nframes, nq)',
      model: 'elf3.xml',
      kind: 'live',
      source: 'PICO 4 Ultra WebXR Full Body Tracking',
      loop: false,
      jointNames: JOINT_NAMES,
      jointQposAdr: Array.from({ length: N_JOINTS }, (_, i) => 7 + i),
      ...extra,
      stats: {
        maxJointJumpRad: +this.maxJump.toFixed(4),
        clippedCount: this.clipped,
      },
    };
    return { meta, bin, raw: this.raw ? this.rawLines.join('\n') + '\n' : null };
  }
}

// ---------------------------------------------------------------- 头显 HUD
/** 独立的 512×256 CanvasTexture 平面，5 Hz 重绘；不复用 xrpanel 主画布 */
export class LiveHud {
  constructor({ THREE, scene, renderer, camera }) {
    this.THREE = THREE; this.scene = scene; this.renderer = renderer; this.camera = camera;
    this.lines = [];
    this.acc = 0;
    this.visible = false;
    this.cv = document.createElement('canvas');
    this.cv.width = 512; this.cv.height = 256;
    this.ctx = this.cv.getContext('2d');
    this.tex = new THREE.CanvasTexture(this.cv);
    this.tex.colorSpace = THREE.SRGBColorSpace;
    this.mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(0.46, 0.23),
      new THREE.MeshBasicMaterial({
        map: this.tex, transparent: true, opacity: 0.85,
        depthTest: false, depthWrite: false, fog: false, toneMapped: false,
      }),
    );
    this.mesh.name = 'live-hud';
    this.mesh.renderOrder = 999;
    this.mesh.visible = false;
    this.mesh.frustumCulled = false;
    scene.add(this.mesh);
    this._v = new THREE.Vector3();
    this._d = new THREE.Vector3();
    this._q = new THREE.Quaternion();
  }
  set(lines) { this.lines = lines.slice(0, 8); this._draw(); }
  show() { this.visible = true; this.mesh.visible = true; }
  hide() { this.visible = false; this.mesh.visible = false; }
  _draw() {
    const c = this.ctx;
    c.fillStyle = 'rgba(6,18,28,0.88)';
    c.fillRect(0, 0, 512, 256);
    c.strokeStyle = 'rgba(84,209,255,0.65)'; c.lineWidth = 3;
    c.strokeRect(3, 3, 506, 250);
    c.font = '24px monospace';
    this.lines.forEach((s, i) => {
      c.fillStyle = i === 0 ? '#54d1ff' : '#c9dcec';
      c.fillText(String(s).slice(0, 40), 18, 42 + i * 29);
    });
    this.tex.needsUpdate = true;
  }
  /** 每帧跟随头显（XR 用 getCamera，桌面用普通相机），重绘节流到 5 Hz */
  update(dt, tMs) {
    if (!this.visible) return;
    const cam = this.renderer.xr.isPresenting ? this.renderer.xr.getCamera() : this.camera;
    cam.getWorldPosition(this._v);
    cam.getWorldDirection(this._d);
    cam.getWorldQuaternion(this._q);
    const right = new this.THREE.Vector3(1, 0, 0).applyQuaternion(this._q);
    const up = new this.THREE.Vector3(0, 1, 0).applyQuaternion(this._q);
    this.mesh.position.copy(this._v)
      .addScaledVector(this._d, 1.1)
      .addScaledVector(right, -0.30)
      .addScaledVector(up, -0.22);
    this.mesh.quaternion.copy(this._q);
    this.acc += dt;
    if (this.acc >= 0.2) { this.acc = 0; this._draw(); }
  }
  dispose() {
    this.scene.remove(this.mesh);
    this.mesh.geometry.dispose(); this.mesh.material.dispose(); this.tex.dispose();
  }
}

// ---------------------------------------------------------------- 驱动
export class LiveDriver {
  /**
   * @param {object} o 见 main.js 的 createLiveDriver()
   *   hooks: { forceSingle, lockStage, restoreStand, onState, refreshHud }
   */
  constructor(o) {
    Object.assign(this, o);
    this.state = 'idle';
    this.active = false;
    this.opts = {};
    this.source = null;
    this.bodyTracker = new BodyTracker({ log: this.log });
    this.calibrator = new BodyCalibrator();
    this.recorder = null;
    this.hud = new LiveHud({
      THREE: this.THREE, scene: this.scene, renderer: this.renderer, camera: this.camera,
    });
    this.calib = null;
    this.spec = null;
    this.qCalib = null;
    this.zCalib = 0;
    this.base0 = [0, 0, 0];
    this.prevQ = null;
    this.prevTheta = null;
    this.probeFrames = 0;
    this.probeReport = null;
    this.lostSince = 0;
    this.lostBlend = 0;
    this.retry = 0;
    this.metrics_ = { clipped: 0, meanBoneAngle: 0, maxJump: 0, hz: 0, frames: 0, nan: 0 };
    this.lastNote = '';
    this.armFused = null;
    this.useGripFallback = false;
    this._lastLogT = 0;
  }

  // ------------------------------------------------------------ 模型准备
  /** 构造微蹲 A-pose 基准并实测机器人规格（只在 enter 时跑一次） */
  _prepareModel() {
    const tmp = Float64Array.from(this.standQpos);
    for (let j = 0; j < N_JOINTS; j++) tmp[7 + j] = DEFAULT_JOINT_POS[j];
    this.data.qpos.set(tmp);
    this.mujoco.mj_forward(this.model, this.data);
    const minZ = this.mjScene.robotMinZ();
    if (Number.isFinite(minZ) && Math.abs(minZ) > 1e-4) tmp[2] -= minZ;
    this.data.qpos.set(tmp);
    this.mujoco.mj_forward(this.model, this.data);
    this.mjScene.sync();
    this.qCalib = tmp;
    this.zCalib = tmp[2];
    this.base0 = [tmp[0], tmp[1], tmp[2]];

    this.spec = buildRobotSpec({
      mujoco: this.mujoco, model: this.model, data: this.data,
      kinematics: this.mujoco.mj_forward, qCalib: this.qCalib,
    });
    if (this.spec.warnings.length) {
      this.log(`· 实时镜像：机器人规格告警 ${this.spec.warnings.join(' | ')}`);
      postLog({ tag: 'spec-warnings', warnings: this.spec.warnings });
    }
  }

  // ------------------------------------------------------------ 进入 / 退出
  /**
   * @param {object} opts { fixture, mirror, distance, raw, maxSeconds, probeOnly }
   */
  async enter(opts = {}) {
    if (this.active) this.exit();
    this.opts = {
      mirror: opts.mirror !== false,
      distance: Number.isFinite(opts.distance) ? opts.distance : 2.6,
      raw: opts.raw !== false,
      maxSeconds: opts.maxSeconds || 300,
      fixture: opts.fixture || null,
      probeOnly: !!opts.probeOnly,
    };

    // —— 前置可用性检查：必须早于 _prepareModel() / forceSingle / lockStage ——
    // 否则桌面无头显时机器人已经被摆成微蹲 A-pose、场景已经被切成单人，而 enter()
    // 返回 false 之后没人还原（只有 exit() 才会 restoreStand）→ 页面状态被永久污染。
    const xrReady = this.renderer.xr.isPresenting && !!this.xr?.session;
    if (!this.opts.fixture && !xrReady) {
      this._note('实时镜像需要 VR 会话（PICO 4 Ultra 的 PICO 浏览器）；桌面调试用 ?live=1&pose=apose', true);
      this._setState('idle');
      this.hooks.refreshHud?.();
      return false;
    }

    this._prepareModel();
    this._setState('probe');
    this.active = true;
    this._probeDone = false;
    this.probeFrames = 0;
    this.probeReport = null;
    this.retry = 0;
    this.prevQ = null; this.prevTheta = null;
    this.metrics_ = { clipped: 0, meanBoneAngle: 0, maxJump: 0, hz: 0, frames: 0, nan: 0 };
    this.hooks.forceSingle?.();
    this.hooks.lockStage?.(true);
    this.hud.show();

    if (this.opts.fixture) {
      try {
        this.source = await FixtureBodySource.load(this.assetsBase, this.opts.fixture);
        this.probeReport = { fixture: this.opts.fixture, scheme: 'fixture', mapped: CANON.length };
        this._setState('calibrating');
        this._note(`桌面 fixture：${this.opts.fixture}，正在标定…`, true);
      } catch (e) {
        this._fail(`fixture 加载失败：${e.message}`);
        return false;
      }
    } else {
      const refSpace = this.renderer.xr.getReferenceSpace();
      this.bodyTracker.bind(this.xr.session, refSpace);
      this.bodyTracker.reset();
      this._note('探测全身追踪能力…（请举手、抬腿、原地转身 5 秒）', true);
    }
    this.hooks.refreshHud?.();
    return true;
  }

  exit() {
    if (!this.active && this.state === 'idle') return;
    this.active = false;
    if (this.recorder) { this.recorder = null; }
    this.hud.hide();
    this.hooks.lockStage?.(false);
    this.hooks.restoreStand?.();
    this.source = null;
    this.calib = null;
    this.prevQ = null;
    this._setState('idle');
    this._note('实时镜像已关闭', false);
    this.hooks.refreshHud?.();
  }

  _setState(s) {
    const prev = this.state;
    this.state = s;
    if (prev !== s) {
      postLog({ tag: 'state', from: prev, to: s });
      this.hooks.onState?.(s);
    }
  }
  _fail(msg, hudLines = null) {
    this._setState('error');
    this._note(`实时镜像不可用：${msg}`, true);
    this.toast(msg, 9000);
    postLog({ tag: 'error', msg, ua: navigator.userAgent });
    this.hud.set(hudLines || ['实时镜像 · 错误', msg.slice(0, 40), '按 X 重试 / 退出 VR 重试']);
  }
  _note(text, alsoToast = false) {
    if (text === this.lastNote) return;
    this.lastNote = text;
    const el = $('live-note');
    if (el) el.textContent = text;
    if (alsoToast) this.toast(text, 3200);
  }

  // ------------------------------------------------------------ 每帧
  /** @returns {boolean} 是否已写 qpos 并 sync */
  tick(dt, xrFrame) {
    if (!this.active) return false;
    const tMs = performance.now();
    this.hud.update(dt, tMs);

    if (this.state === 'probe') return this._tickProbe(dt, xrFrame, tMs);
    if (this.state === 'calibrating') return this._tickCalib(dt, xrFrame, tMs);
    if (this.state === 'live' || this.state === 'lost') return this._tickLive(dt, xrFrame, tMs);
    return false;
  }

  _tickProbe(dt, xrFrame, tMs) {
    // 探测已完成（probeOnly）：只让 HUD 继续跟随头显，**不再**重复 postLog。
    // 否则 state 仍是 probe、active 仍是 true，tick() 每帧都会再进这里，
    // logs/live-*.jsonl 会以每帧一条的速度无限增长（且 R.frames++ 让 payload 每帧不同）。
    if (this._probeDone) return false;
    if (this.source) { this._setState('calibrating'); return false; }
    const body = xrFrame?.body;
    const refSpace = this.bodyTracker.refSpace;
    this.probeFrames++;
    if (!this.probeReport) {
      this.probeReport = {
        sessionFeatures: (this.xr?.enabledFeatures?.length
          ? this.xr.enabledFeatures.slice()
          : Array.from(this.xr?.session?.enabledFeatures || [])),
        refSpaceType: this.xr?.refSpaceType || 'local-floor',
        bodyNonNull: 0, frames: 0, keys: [], scheme: null, mapped: 0,
        samples: {}, wristRangeM: 0,
      };
    }
    const R = this.probeReport;
    R.frames++;
    if (body) {
      R.bodyNonNull++;
      if (!R.keys.length) {
        R.keys = BodyTracker.keysOf(body).map(String).slice(0, 120);
        const d = this.bodyTracker.discover(body, xrFrame, refSpace);
        R.scheme = d.scheme; R.mapped = d.mapped; R.discoverOk = d.ok;
      }
      const f = this.bodyTracker.sample(xrFrame, refSpace, tMs);
      if (f) {
        for (const n of ['hips', 'left-ankle', 'right-ankle', 'left-wrist', 'right-wrist', 'head']) {
          const j = f.joints[n];
          if (j?.valid) R.samples[n] = j.p.map((v) => +v.toFixed(3));
        }
        const w = f.joints['left-wrist'];
        if (w?.valid) {
          R._w0 = R._w0 || w.p.slice();
          R.wristRangeM = Math.max(R.wristRangeM,
            Math.hypot(w.p[0] - R._w0[0], w.p[1] - R._w0[1], w.p[2] - R._w0[2]));
        }
      }
    }
    const total = this.opts.probeOnly ? 240 : 30;
    if (this.probeFrames >= total) {
      R.jointHz = +this.bodyTracker.jointHz.toFixed(1);
      delete R._w0;
      // 手臂关节若几乎不动，提示可能没融合手柄 → 启用 gripSpace 兜底
      R.armFusedLikely = R.wristRangeM > 0.05;
      this.useGripFallback = !R.armFusedLikely;
      postLog({ tag: 'probe', report: R });
      this.log(`· 全身追踪探测：body ${R.bodyNonNull}/${R.frames} 帧，关节 ${R.mapped} 个，`
        + `方案 ${R.scheme}，刷新率 ${R.jointHz} Hz，手腕位移 ${R.wristRangeM.toFixed(2)} m`
        + (this.useGripFallback ? '（手臂未融合 → 启用手柄兜底）' : ''));
      if (this.opts.probeOnly) {
        this._probeDone = true;
        this._note(`探测完成：${R.mapped} 关节 / ${R.scheme} / ${R.jointHz} Hz，报告已写入 logs/`, true);
        this.hud.set([
          '能力探测完成', `body ${R.bodyNonNull}/${R.frames}`,
          `关节 ${R.mapped}  ${R.scheme}`, `刷新 ${R.jointHz} Hz`,
          `手腕位移 ${R.wristRangeM.toFixed(2)} m`, `手柄融合 ${R.armFusedLikely ? '是' : '否'}`,
          '报告: logs/live-*.jsonl', '退出 VR 后查看',
        ]);
        return false;
      }
      if (R.bodyNonNull === 0 || !R.discoverOk) {
        // 三种完全不同的原因，不能笼统报「未检测到全身追踪数据」—— 那会把人引去
        // 反复检查追踪器，而真实原因往往是浏览器压根没授予 body-tracking 特性。
        const granted = (R.sessionFeatures || []).includes('body-tracking');
        const ua = navigator.userAgent;
        const browser = (ua.match(/PicoBrowser\/([\d.]+)/) || [])[1] || '未知';
        const os = (ua.match(/OS([\d.]+)/) || [])[1] || '未知';
        let msg, lines;
        if (!granted) {
          // 消费版 PICO 4 Ultra 默认不授予 body-tracking，但官方支持「企业服务激活」解锁：
          // 设置 → 通用 → 关于本机 → 企业服务激活（企业用户）。不要再把人引去反复检查追踪器。
          msg = `浏览器未授予 body-tracking 特性（PicoBrowser ${browser} / OS ${os}）。`
            + '这是 PICO 的企业功能，与追踪器无关：请在头显「设置 → 通用 → 关于本机 → 企业服务激活（企业用户）」'
            + '登录企业账号激活（或先在 PICO 企业服务官网绑定设备序列号，联网后弹窗激活），并把 PICO 浏览器升到最新。'
            + '激活后重开 ?probe=1，确认 logs/live-*.jsonl 的 enabledFeatures 里出现 body-tracking。';
          lines = ['实时镜像 · 错误', '未授予 body-tracking', `PicoBrowser ${browser}`,
            `OS ${os}`, '设置→通用→关于本机', '企业服务激活(企业用户)', '详见 logs/live-*.jsonl'];
        } else if (R.bodyNonNull === 0) {
          msg = 'body-tracking 已授予，但 XRFrame.body 恒为 null：'
            + '请确认 3 个追踪器已配对，并在「体感追踪器」App 里完成校准。';
          lines = ['实时镜像 · 错误', 'body 已授予但为 null', `PicoBrowser ${browser}`,
            '检查追踪器配对/校准', '按 X 重试 / 退出 VR'];
        } else {
          msg = `读到了 XRBody，但关节名映射失败（暴露 ${R.keys.length} 个 key，scheme=${R.scheme}）。`
            + '把 logs/live-*.jsonl 里 probe 段的 keys 发我，需要补关节名映射表。';
          lines = ['实时镜像 · 错误', '关节名映射失败', `keys=${R.keys.length}`,
            `scheme=${R.scheme}`, '见 logs/live-*.jsonl', '按 X 重试 / 退出 VR'];
        }
        this._fail(msg, lines);
        return false;
      }
      this.bodyTracker.setTrackingHz(R.jointHz);
      this._setState('calibrating');
      this.calibrator.reset();
      this._note('站好：微蹲 A-pose（膝微屈、双臂自然下垂略外张），保持 1 秒不动', true);
    }
    return false;
  }

  _tickCalib(dt, xrFrame, tMs) {
    const frame = this._readFrame(xrFrame, tMs);
    if (!frame) return false;
    // 标定期间机器人保持 qCalib 姿态（第一帧写一次即可）
    if (!this.prevQ) {
      this.data.qpos.set(this.qCalib);
      this.kinematics(this.model, this.data);
      this.mjScene.sync();
      this.prevQ = Float64Array.from(this.qCalib);
    }
    const done = this.calibrator.push(frame);
    const p = Math.round(this.calibrator.progress * 100);
    this.hud.set([
      '标定中', `${p}%`,
      '微蹲 A-pose 保持不动', `追踪 ${this.bodyTracker.jointHz.toFixed(0) || this.source?.meta?.fps || 50} Hz`,
    ]);
    if (p % 25 === 0) this._note(`标定中 ${p}%：保持微蹲 A-pose 不动`);
    if (!done) return true;
    const r = this.calibrator.finish({ onWarn: (w) => this.log(`· ${w}`) });
    if (!r.ok) {
      this.retry++;
      if (this.retry >= 3) {
        this._fail(`${r.reason}；请在「体感追踪器」App 完成配对与一眼校准（2 脚踝 + 1 腰），再按 X 重试`);
        return true;
      }
      this.calibrator.reset();
      this._note(`标定失败（${r.reason}），重试 ${this.retry}/3`, true);
      return true;
    }
    this.calib = r.calib;
    this._setState('live');
    this.lostSince = 0;
    this.prevQ = null; this.prevTheta = null;
    postLog({ tag: 'calibration', calib: this.calib });
    this._note(`标定完成（${r.calib.frames} 帧）· 开始实时模仿：你走它走、你转它转；摇杆漫游已关闭`, true);
    this.hud.set(['实时模仿 · LIVE', '右手 A = 开始录制', '右手 B = 停止并导出', '左手 X = 重标定', '左手 Y = 切镜像']);
    return true;
  }

  _tickLive(dt, xrFrame, tMs) {
    const frame = this._readFrame(xrFrame, tMs);
    const valid = frame && CRITICAL.every((n) => frame.joints[n]?.valid);
    if (!valid) {
      if (!this.lostSince) this.lostSince = tMs;
      if (tMs - this.lostSince > 1000 && this.state !== 'lost') {
        this._setState('lost');
        this.lostBlend = 0;
        this._note('追踪丢失：回到追踪范围内，恢复后自动继续', true);
        postLog({ tag: 'lost' });
      }
    } else if (this.state === 'lost') {
      this.lostSince = 0;
      this._setState('live');
      this._note('追踪已恢复', true);
      postLog({ tag: 'recovered' });
    } else {
      this.lostSince = 0;
    }

    if (this.state === 'lost') {
      // 0.3 s 缓动回 qCalib，别让机器人僵在半空
      this.lostBlend = Math.min(1, this.lostBlend + dt / 0.3);
      const q = new Float64Array(NQ);
      const from = this.prevQ || this.qCalib;
      for (let k = 0; k < NQ; k++) q[k] = from[k] + (this.qCalib[k] - from[k]) * this.lostBlend;
      this.data.qpos.set(q);
      this.kinematics(this.model, this.data);
      this.mjScene.sync();
      this.prevQ = q;
      return true;
    }
    if (!frame) return false;

    const r = retarget(this.calib, frame, this.spec, {
      mirror: this.opts.mirror,
      distance: this.opts.distance,
      qCalib: DEFAULT_JOINT_POS,
      base0: this.base0,
      zCalib: this.zCalib,
      dt,
      prevQpos: this.prevQ,
      prevTheta: this.prevTheta,
      slew: 0.15,
    });
    const q = r.qpos;
    for (let k = 0; k < NQ; k++) if (!Number.isFinite(q[k])) q[k] = (this.qCalib[k] || 0);
    // 四元数归一化（mj_kinematics 不会代做）
    const n = Math.hypot(q[3], q[4], q[5], q[6]) || 1;
    q[3] /= n; q[4] /= n; q[5] /= n; q[6] /= n;

    // 单帧跳变指标必须拿「上一帧」的 qpos 比，先留快照再覆盖 this.prevQ
    const prevForMetric = this.prevQ;
    this.data.qpos.set(q);
    this.kinematics(this.model, this.data);
    this.mjScene.sync();
    this.prevQ = Float64Array.from(q);
    this.prevTheta = r.diag.theta ?? r.diag.yaw + (this.opts.mirror ? Math.PI : 0);

    // 指标
    const m = this.metrics_;
    m.frames++;
    m.clipped += r.diag.clipped;
    const ang = Object.values(r.diag.boneAngle);
    const mean = ang.length ? ang.reduce((a, b) => a + b, 0) / ang.length : 0;
    m.meanBoneAngle = m.meanBoneAngle * 0.98 + mean * 0.02;
    if (prevForMetric && m.frames > 1) {
      for (let j = 7; j < NQ; j++) {
        m.maxJump = Math.max(m.maxJump, Math.abs(q[j] - (prevForMetric[j] ?? q[j])));
      }
    }
    m.hz = this.bodyTracker.jointHz || this.source?.meta?.fps || 0;

    // 录制
    if (this.recorder) {
      const full = this.recorder.push(tMs, q, frame, r.diag);
      if (full) { this.stopRecord(); this._note('录制已达上限，自动导出', true); }
    }

    // HUD / 日志节流
    if (m.frames % 10 === 0) {
      this.hud.set([
        `实时模仿 · ${this.state.toUpperCase()}`,
        `追踪 ${m.hz.toFixed(0) || '?'} Hz  帧 ${m.frames}`,
        `镜像 ${this.opts.mirror ? '开' : '关'}  朝向 ${(r.diag.theta * 180 / Math.PI).toFixed(0)}°`,
        `方向误差 ${m.meanBoneAngle.toFixed(1)}°  裁剪 ${m.clipped}`,
        `录制 ${this.recorder ? this.recorder.seconds.toFixed(1) + ' s' : '关'}`,
        'A 录制 · B 导出 · X 重标定',
      ]);
    }
    if (tMs - this._lastLogT > 1000) {
      this._lastLogT = tMs;
      postLog({
        tag: 'metrics', frames: m.frames, hz: +m.hz.toFixed(1),
        meanBoneAngle: +m.meanBoneAngle.toFixed(2), clipped: m.clipped,
        state: this.state, mirror: this.opts.mirror,
        base: [q[0], q[1], q[2]].map((v) => +v.toFixed(3)),
      });
    }
    return true;
  }

  /** 统一读一帧；真机时按需做 discover 与手柄兜底 */
  _readFrame(xrFrame, tMs) {
    if (this.source) return this.source.read(xrFrame, null, tMs);
    const body = xrFrame?.body;
    if (!body) return null;
    if (!this.bodyTracker.lookup) {
      const d = this.bodyTracker.discover(body, xrFrame, this.bodyTracker.refSpace);
      if (!d.ok) return null;
      postLog({ tag: 'discover', scheme: d.scheme, mapped: d.mapped, keys: d.keys.slice(0, 40) });
    }
    const f = this.bodyTracker.read(xrFrame, tMs);
    if (!f) return null;
    if (this.useGripFallback) this._gripFallback(f, xrFrame);
    return f;
  }

  /**
   * 兜底：若浏览器没把手柄融合进骨架（手臂关节不更新），用 gripSpace 的
   * 6DoF 位姿补出腕关节位置，肩→腕的中点当肘，保证上肢链仍能解出方向。
   */
  _gripFallback(f, xrFrame) {
    const session = this.xr?.session;
    if (!session || !this.vrNav?.controllers) return;
    for (const ctrl of this.vrNav.controllers) {
      const src = ctrl.userData?.inputSource;
      const hand = src?.handedness;
      if (hand !== 'left' && hand !== 'right') continue;
      const space = src.gripSpace || src.targetRaySpace;
      if (!space) continue;
      let pose = null;
      try { pose = xrFrame.getPose(space, this.bodyTracker.refSpace); } catch { /* ignore */ }
      if (!pose) continue;
      const t = pose.transform.position;
      const wrist = [t.x, t.y, t.z];
      const sh = f.joints[`${hand}-shoulder`];
      if (!sh?.valid) continue;
      const elbow = [
        sh.p[0] * 0.5 + wrist[0] * 0.5,
        sh.p[1] * 0.5 + wrist[1] * 0.5,
        sh.p[2] * 0.5 + wrist[2] * 0.5 + 0.06,
      ];
      f.joints[`${hand}-elbow`] = { p: elbow, q: [0, 0, 0, 1], valid: true };
      f.joints[`${hand}-wrist`] = { p: wrist, q: [0, 0, 0, 1], valid: true };
      const dir = [wrist[0] - sh.p[0], wrist[1] - sh.p[1], wrist[2] - sh.p[2]];
      const L = Math.hypot(...dir) || 1;
      f.joints[`${hand}-hand`] = {
        p: [wrist[0] + dir[0] / L * 0.07, wrist[1] + dir[1] / L * 0.07, wrist[2] + dir[2] / L * 0.07],
        q: [0, 0, 0, 1], valid: true,
      };
    }
  }

  // ------------------------------------------------------------ 操作
  recalibrate() {
    if (!this.active || this.state === 'probe') return;
    this.calibrator.reset();
    this.calib = null;
    this.retry = 0;
    this.prevQ = null;
    this._setState('calibrating');
    this._note('重新标定：微蹲 A-pose 保持 1 秒', true);
  }
  setMirror(on) {
    this.opts.mirror = !!on;
    const el = $('opt-live-mirror');
    if (el) el.checked = this.opts.mirror;
    this.prevTheta = null;      // 让 0.25 s 过渡由 EMA 自然完成
    this._note(`镜像朝向：${this.opts.mirror ? '面朝你' : '同向'}`, true);
  }
  startRecord(name = null) {
    if (!this.active || this.state !== 'live') { this.toast('标定完成后才能录制'); return; }
    if (this.recorder) { this.toast('已在录制中'); return; }
    const n = name || `live_${new Date().toISOString().slice(11, 19).replace(/:/g, '')}`;
    this.recorder = new LiveRecorder({ fps: 50, nq: NQ, maxSeconds: this.opts.maxSeconds, raw: this.opts.raw });
    this.recordName = n;
    const btn = $('btn-live-record');
    if (btn) btn.textContent = '停止录制';
    this._note(`录制中（${n}）… 按 B 停止并导出`, true);
    postLog({ tag: 'record-start', name: n });
  }
  async stopRecord() {
    if (!this.recorder) return;
    const rec = this.recorder;
    this.recorder = null;
    const btn = $('btn-live-record');
    if (btn) btn.textContent = '开始录制';
    if (!rec.count) {
      // 「开始录制」后立刻「停止并导出」：一帧都没有，别写 0 字节 bin（见 finish 的注释）
      this._note('还没有录到任何帧，未导出', true);
      this.toast('还没有录到任何帧，未导出', 3200);
      postLog({ tag: 'record-empty' });
      return;
    }
    const out = rec.finish(this.recordName, {
      mirror: this.opts.mirror,
      distance: this.opts.distance,
      refSpace: this.xr?.refSpaceType || (this.source ? 'fixture' : 'local-floor'),
      calibration: this.calib ? {
        psi0: this.calib.psi0, floorY: this.calib.floorY,
        boneLen: this.calib.boneLen,
      } : null,
    });
    if (!out) return;
    const { meta, bin, raw } = out;
    this._note(`导出 ${meta.nframes} 帧 / ${meta.duration} s…`, true);
    postLog({ tag: 'record-finish', meta });
    try {
      const r = await uploadMotion(meta, bin, raw);
      this._note(`已写入 ${r.url || `motion_${meta.name}.bin`} · ?motion=${meta.name} 可直接回放`, true);
      // 动态插进下拉，头显面板下次 rebuild 也能看到
      const sel = $('opt-motion');
      if (sel && ![...sel.options].some((o) => o.value === meta.name)) {
        const o = document.createElement('option');
        o.value = meta.name; o.textContent = `实时录制 · ${meta.name}`;
        sel.appendChild(o);
      }
      this.xrPanel?.refresh?.();
      this.toast(`录制已导出：${meta.name}（${meta.nframes} 帧）`, 4200);
    } catch (e) {
      this._note(`服务端写入失败（${e.message}），改为浏览器下载；请用 node server.mjs 启动`, true);
      downloadMotion(meta, bin);
      postLog({ tag: 'export-fallback', err: String(e?.message || e) });
    }
  }
  exportNow() { return this.stopRecord(); }

  /** 面键：左手 X 重标定 / Y 切镜像，右手 A 录制 / B 停止导出 */
  handleFaceButton(hand, index) {
    if (!this.active) return false;
    if (hand === 'left' && index === 4) { this.recalibrate(); return true; }
    if (hand === 'left' && index === 5) { this.setMirror(!this.opts.mirror); return true; }
    if (hand === 'right' && index === 4) { this.startRecord(); return true; }
    if (hand === 'right' && index === 5) { this.stopRecord(); return true; }
    return false;
  }

  metrics() {
    return {
      state: this.state, active: this.active, mirror: this.opts.mirror,
      source: this.source ? 'fixture' : 'webxr',
      probe: this.probeReport,
      gripFallback: this.useGripFallback,
      ...this.metrics_,
      recording: this.recorder ? this.recorder.seconds : 0,
      calibration: this.calib ? {
        psi0: this.calib.psi0, p0: this.calib.p0,
        ankleY: this.calib.ankleY, frames: this.calib.frames,
      } : null,
    };
  }
  probe() { return this.probeReport; }
  dispose() { this.exit(); this.hud.dispose(); }
}
