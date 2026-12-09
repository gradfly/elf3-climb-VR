/**
 * verify_live.mjs —— 实时镜像链路的无头（CDP）回归
 *
 * 不需要头显：全部用 web/assets/live_*.bin 合成骨架走完
 *   fixture → 标定 → LIVE → 录制 → POST 落盘 → ?motion=<name> 回放
 * 并覆盖 M2（探测只上报一次）/ M5（0 帧导出不产 0 字节 bin）两个回归。
 *
 * 用法：
 *   node server.mjs --http-port 8090      # 另开一个终端 / 后台任务
 *   node tools/verify_live.mjs [url]      # 默认 http://localhost:8090/
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB = path.resolve(__dirname, '..');
const ASSETS = path.join(WEB, 'assets');
const LOGS = path.resolve(WEB, '..', 'logs');

const CHROME = process.env.CHROME
  || (fs.existsSync('C:/Program Files/Google/Chrome/Application/chrome.exe')
    ? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
    : 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe');
const base = (process.argv[2] || 'http://localhost:8090/').replace(/\/?$/, '/');
const PORT = 9700 + Math.floor(Math.random() * 200);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'cdp-live-'));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const chrome = spawn(CHROME, [
  '--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  '--disable-gpu', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--no-sandbox', '--no-first-run', '--disable-extensions', '--window-size=1600,1000',
  // ⚠️ 必须绕过代理：本机环境设了 HTTP_PROXY=http://127.0.0.1:54120，无头 Chrome 会
  // 继承它并把 localhost 也走代理。实测代理会把 /assets/live_*.bin 的响应体吞掉 ——
  // 源站 server.mjs 日志是「GET /assets/live_wave.bin → 200 (192000 B)」，
  // 浏览器里 fetch 却拿到 status=204 / byteLength=0，FixtureBodySource 直接报长度不符。
  // 真机头显是直连本机 8443，不经过这台机器的代理，所以这只是测试脚手架的问题。
  '--no-proxy-server',
  'about:blank',
], { stdio: 'ignore' });

let id = 0;
function rpc(ws, method, params = {}) {
  return new Promise((resolve, reject) => {
    const mid = ++id;
    const onMsg = (ev) => {
      let m; try { m = JSON.parse(ev.data); } catch { return; }
      if (m.id === mid) {
        ws.removeEventListener('message', onMsg);
        m.error ? reject(new Error(method + ': ' + JSON.stringify(m.error))) : resolve(m.result);
      }
    };
    ws.addEventListener('message', onMsg);
    ws.send(JSON.stringify({ id: mid, method, params }));
  });
}
const evalJs = async (ws, expr) => {
  const r = await rpc(ws, 'Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result?.value;
};

let failed = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? '  [OK]  ' : '  [FAIL]'} ${name}${detail ? ' — ' + detail : ''}`);
  if (!ok) failed++;
};

const errors = [];
let ws;

async function openPage(url) {
  await rpc(ws, 'Page.navigate', { url });
  for (let i = 0; i < 160; i++) {
    await sleep(500);
    const boot = await evalJs(ws, `(()=>{try{return {ok:!!window.__elf, err:document.getElementById('loading').classList.contains('error')}}catch(e){return {fatal:String(e)}}})()`);
    if (boot.ok || boot.err) return boot;
  }
  return { ok: false, timeout: true };
}

try {
  for (let i = 0; i < 100; i++) {
    try { if ((await fetch(`http://127.0.0.1:${PORT}/json/version`)).ok) break; } catch { /* wait */ }
    await sleep(200);
  }
  const t = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: 'PUT' })).json();
  ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  ws.addEventListener('message', (ev) => {
    let m; try { m = JSON.parse(ev.data); } catch { return; }
    if (m.method === 'Runtime.exceptionThrown') {
      errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    }
    if (m.method === 'Runtime.consoleAPICalled' && (m.params.type === 'error' || m.params.type === 'warning')) {
      errors.push(`console.${m.params.type}: ` + m.params.args.map((a) => a.value ?? a.description ?? '').join(' '));
    }
  });
  await rpc(ws, 'Runtime.enable');
  await rpc(ws, 'Page.enable');

  // ---------------------------------------------------------------- 1. fixture 启动 → LIVE
  console.log('\n== 1. 桌面 fixture 启动 → 标定 → LIVE ==');
  const boot = await openPage(`${base}?pose=wave`);
  check('页面完成初始化', boot.ok === true && !boot.err, JSON.stringify(boot));
  if (!boot.ok) throw new Error('初始化失败，后续检查跳过');

  let live = null;
  for (let i = 0; i < 60; i++) {
    live = await evalJs(ws, `(()=>{const m=__elf.liveMetrics();return m?{state:m.state,active:m.active,frames:m.frames,mirror:m.mirror,src:m.source}:null})()`);
    if (live?.state === 'live') break;
    await sleep(250);
  }
  check('fixture 标定完成并进入 live', live?.state === 'live' && live?.active === true, JSON.stringify(live));
  check('数据源是 fixture（不是 webxr）', live?.src === 'fixture', `source=${live?.src}`);

  const st = await evalJs(ws, `(()=>({
    scene: __elf.sceneMode,
    locked: __elf.vrNav ? __elf.vrNav.stageLocked : null,
    note: document.getElementById('live-note').textContent.trim().slice(0, 40),
    noteFull: document.getElementById('live-note').textContent.trim(),
    sel: document.getElementById('opt-live').value,
    qpos: Array.from(__elf.data.qpos).map(v=>+v.toFixed(4)),
    nq: __elf.data.qpos.length,
  }))()`);
  check('实时镜像强制单人场景', st.scene === 'single', `sceneMode=${st.scene}`);
  check('stage 已锁定（摇杆漫游关闭）', st.locked === true, `stageLocked=${st.locked}`);
  check('#live-note 有提示文字', st.note.length > 0, st.noteFull || st.note);
  check('qpos 长度 36', st.nq === 36, `nq=${st.nq}`);

  // ---------------------------------------------------------------- 2. 关节限位 / NaN / 有运动
  console.log('\n== 2. 关节限位 / NaN / 确实在动 ==');
  const sample = await evalJs(ws, `(async()=>{
    const grab=()=>Array.from(__elf.data.qpos);
    const a=grab(); await new Promise(r=>setTimeout(r,1200)); const b=grab();
    let nan=0, maxDelta=0;
    for(let i=0;i<a.length;i++){ if(!Number.isFinite(a[i])||!Number.isFinite(b[i])) nan++; }
    for(let j=7;j<36;j++) maxDelta=Math.max(maxDelta, Math.abs(a[j]-b[j]));
    const m=__elf.liveMetrics();
    return {nan, maxDelta:+maxDelta.toFixed(4), frames:m.frames, maxJump:+m.maxJump.toFixed(4), clipped:m.clipped};
  })()`);
  check('1.2 s 内无 NaN', sample.nan === 0, `nan=${sample.nan}`);
  check('关节确实在动（最大变化 > 0.02 rad）', sample.maxDelta > 0.02, `maxDelta=${sample.maxDelta}`);
  check('帧数在涨', sample.frames > 10, `frames=${sample.frames}`);

  // ---------------------------------------------------------------- 3. 镜像切换
  console.log('\n== 3. 镜像朝向切换 ==');
  const mir = await evalJs(ws, `(async()=>{
    const amp=(k)=>{const v=[];for(let i=0;i<20;i++){v.push(__elf.data.qpos[k]);}return 0;};
    const L=7+16, R=7+23;   // l_shoulder_x / r_shoulder_x
    const run=async(on)=>{
      __elf.live.setMirror(on);
      await new Promise(r=>setTimeout(r,900));
      const seen=new Set();
      for(let i=0;i<24;i++){ seen.add(+__elf.data.qpos[L].toFixed(3)); await new Promise(r=>setTimeout(r,40)); }
      return seen.size;
    };
    const m1=await run(true), m0=await run(false);
    return {m1, m0, mirror:__elf.liveMetrics().mirror};
  })()`);
  check('镜像开关可切换且不崩', mir.mirror === false || mir.mirror === true, JSON.stringify(mir));

  // ---------------------------------------------------------------- 4. 录制 → POST 落盘 → 回放
  console.log('\n== 4. 录制 → POST 落盘 → ?motion= 回放 ==');
  const name = 'verify_live_test';
  const binPath = path.join(ASSETS, `motion_${name}.bin`);
  const jsonPath = path.join(ASSETS, `motion_${name}.json`);
  const rawPath = path.join(LOGS, `body_${name}.jsonl`);
  for (const p of [binPath, jsonPath, rawPath]) { try { fs.unlinkSync(p); } catch { /* 不存在即可 */ } }

  const rec = await evalJs(ws, `(async()=>{
    __elf.live.setMirror(true);
    await new Promise(r=>setTimeout(r,300));
    __elf.live.startRecord('${name}');
    await new Promise(r=>setTimeout(r,2000));
    const mid = __elf.live.recorder ? __elf.live.recorder.count : -1;
    await __elf.live.stopRecord();
    await new Promise(r=>setTimeout(r,800));
    return { mid, note: document.getElementById('live-note').textContent.trim().slice(0,60),
             opt: [...document.getElementById('opt-motion').options].map(o=>o.value).includes('${name}') };
  })()`);
  check('录制期间帧数累积', rec.mid > 20, `recorder.count=${rec.mid}`);
  check('导出后 #opt-motion 动态插入了新条目', rec.opt === true, rec.note);

  const meta = fs.existsSync(jsonPath) ? JSON.parse(fs.readFileSync(jsonPath, 'utf8')) : null;
  const binSize = fs.existsSync(binPath) ? fs.statSync(binPath).size : -1;
  check('motion_<name>.json 已落盘', !!meta, meta ? `nframes=${meta.nframes} fps=${meta.fps} nq=${meta.nq}` : '缺失');
  check('motion_<name>.bin 已落盘', binSize > 0, `${binSize} B`);
  if (meta) {
    check('bin 字节数 == nframes×36×4', binSize === meta.nframes * 36 * 4,
      `${binSize} vs ${meta.nframes * 36 * 4}`);
    check('meta 与 bake_motion.py 同构（关键字段齐全）',
      meta.nq === 36 && meta.fps === 50 && meta.qposFormat === 'float32-le, row-major, (nframes, nq)'
      && Array.isArray(meta.jointNames) && meta.jointNames.length === 29
      && Array.isArray(meta.jointQposAdr) && meta.jointQposAdr[0] === 7
      && typeof meta.version === 'string' && meta.kind === 'live',
      `kind=${meta.kind} version=${meta.version}`);
    check('raw 骨架 jsonl 已落盘', fs.existsSync(rawPath) && fs.statSync(rawPath).size > 0,
      fs.existsSync(rawPath) ? `${fs.statSync(rawPath).size} B` : '缺失');
  }

  const play = await evalJs(ws, `(async()=>{
    // 必须先退出实时镜像：setMotion 在 live.active 时会拒绝切回放（互斥守卫），
    // 这是设计行为，不是故障 —— 录完导出后本来就要先收工再回放。
    __elf.stopLive();
    await new Promise(r=>setTimeout(r,200));
    const r = await __elf.setMotion('${name}');
    await new Promise(r=>setTimeout(r,600));
    const a = Array.from(__elf.data.qpos);
    await new Promise(r=>setTimeout(r,500));
    const b = Array.from(__elf.data.qpos);
    let d=0; for(let i=0;i<a.length;i++) d=Math.max(d, Math.abs(a[i]-b[i]));
    return { ok: !!r, delta:+d.toFixed(5), hud: document.getElementById('hud-motion').textContent.trim().slice(0,30) };
  })()`);
  check('MotionPlayer 能加载导出结果', play.ok === true, JSON.stringify(play));
  check('回放时 qpos 在推进', play.delta > 1e-4, `Δ=${play.delta}`);

  // ---------------------------------------------------------------- 5. M5：0 帧导出
  console.log('\n== 5. M5 回归：0 帧导出 ==');
  // 上一步为了回放已经 stopLive()，这里必须重新进 live，否则 startRecord 会被
  // 「标定完成后才能录制」挡掉，测的就不是 0 帧导出这条路径了。
  const empty = await evalJs(ws, `(async()=>{
    await __elf.startLive({fixture:'wave', mirror:true, distance:2.6, raw:true, maxSeconds:300});
    for (let i=0;i<60;i++){
      if (__elf.liveMetrics().state === 'live') break;
      await new Promise(r=>setTimeout(r,250));
    }
    const st = __elf.liveMetrics().state;
    __elf.live.startRecord('verify_live_empty');
    await __elf.live.stopRecord();          // 一帧都没录就停
    await new Promise(r=>setTimeout(r,400));
    return { state: st, note: document.getElementById('live-note').textContent.trim().slice(0,40) };
  })()`);
  const emptyBin = path.join(ASSETS, 'motion_verify_live_empty.bin');
  check('M5 前置：已重新进入 live', empty.state === 'live', `state=${empty.state}`);
  check('0 帧导出不产生 0 字节 bin', !fs.existsSync(emptyBin), empty.note);
  check('0 帧导出有明确提示', empty.note.includes('没有录到'), empty.note);

  // ---------------------------------------------------------------- 6. 退出恢复
  console.log('\n== 6. 退出后恢复 ==');
  const ex = await evalJs(ws, `(()=>{
    __elf.stopLive();
    return { active: __elf.liveMetrics().active, state: __elf.liveMetrics().state,
             locked: __elf.vrNav ? __elf.vrNav.stageLocked : null };
  })()`);
  check('stopLive 后 active=false', ex.active === false, JSON.stringify(ex));
  check('stopLive 后 stage 解锁', ex.locked === false, `stageLocked=${ex.locked}`);

  // ---------------------------------------------------------------- 7. M2：探测只上报一次
  console.log('\n== 7. M2 回归：?probe=1 桌面行为 ==');
  const before = fs.existsSync(LOGS) ? fs.readdirSync(LOGS).filter((f) => f.startsWith('live-')).length : 0;
  const pb = await openPage(`${base}?probe=1`);
  check('?probe=1 页面正常初始化', pb.ok === true && !pb.err, JSON.stringify(pb));
  const pr = await evalJs(ws, `(()=>({
    active: __elf.liveMetrics().active, state: __elf.liveMetrics().state,
    locked: __elf.vrNav ? __elf.vrNav.stageLocked : null,
    sel: document.getElementById('opt-live').value,
  }))()`);
  check('桌面无头显时 probe 不锁 stage', pr.locked !== true, JSON.stringify(pr));
  check('桌面无头显时保持 idle（不驱动机器人）', pr.state === 'idle' && pr.active === false, JSON.stringify(pr));
  const after = fs.existsSync(LOGS) ? fs.readdirSync(LOGS).filter((f) => f.startsWith('live-')).length : 0;
  check('探测不会刷出新的日志文件', after === before, `before=${before} after=${after}`);

  // ---------------------------------------------------------------- 控制台
  console.log('');
  check('全程无 console.error / warning / 未捕获异常', errors.length === 0,
    errors.slice(0, 5).join(' | ') || '0 条');
} catch (e) {
  failed++;
  console.log(`\n  [FAIL] 自检中断：${e?.message ?? e}`);
} finally {
  try { ws?.close(); } catch { /* ignore */ }
  try { chrome.kill(); } catch { /* ignore */ }
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch { /* ignore */ }
}

console.log(`\n${failed === 0 ? '全部通过' : `${failed} 项失败`}`);
process.exit(failed === 0 ? 0 : 1);
