// Tests for extension/offscreen.js — tab-audio capture, 16 kHz mono chunking,
// WebSocket protocol to the Python backend, and reconnect behavior.
//
// offscreen.js runs in a node:vm sandbox with fakes for WebSocket,
// AudioContext/ScriptProcessorNode, getUserMedia, chrome.runtime and
// (manually fired) setTimeout — see test/chrome-stub.mjs.

import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  makeChrome, makeSandbox, loadScriptInto, waitFor, ev,
  FakeWebSocket, makeAudioCtx, makeGUM, makeManualTimers,
} from './chrome-stub.mjs';

const SR = 48000;           // sandbox AudioContext sample rate
const BLOCK = 4800;         // samples per onaudioprocess event -> 1600 at 16k

function loadOffscreen(chrome, { timers, audio, gumOpts } = {}) {
  const t = timers ?? makeManualTimers();
  const a = audio ?? makeAudioCtx(SR);
  const g = makeGUM(gumOpts ?? {});
  const { sandbox, consoleRec } = makeSandbox(chrome, {
    WebSocket: FakeWebSocket,
    setTimeout: t.setTimeout,
    clearTimeout: t.clearTimeout,
    AudioContext: a.FakeAudioContext,
    navigator: { mediaDevices: { getUserMedia: g.gum } },
  });
  loadScriptInto(sandbox, 'offscreen.js');
  return { sandbox, consoleRec, timers: t, audio: a, gum: g };
}

/** Drive the offscreen 'start' message and await its response. */
async function startCapture(chrome, sandbox, settings = {}, streamId = 'sid-1') {
  let resp;
  chrome.runtime.onMessage.emit(
    { target: 'offscreen', type: 'start', streamId, settings }, {},
    (r) => { resp = r === undefined ? r : structuredClone(r); },
  );
  await waitFor(() => resp !== undefined);
  return resp;
}

/** Feed one stereo onaudioprocess block of constant values. */
function feed(proc, valueA = 1.0, valueB = 0.5, n = BLOCK) {
  const a = new Float32Array(n).fill(valueA);
  const b = new Float32Array(n).fill(valueB);
  proc.onaudioprocess({
    inputBuffer: { numberOfChannels: 2, getChannelData: (i) => (i === 0 ? a : b) },
  });
}

beforeEach(() => { FakeWebSocket.instances.length = 0; });

// -------------------------------------------------------------------- start --

test('start() captures the tab and sends the config message on open', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  const rec = chrome.__rec;

  const resp = await startCapture(chrome, ctx.sandbox, {
    backendUrl: 'ws://127.0.0.1:9001/ws', sourceLang: 'ja', targetLang: 'en', task: 'transcribe',
  });
  assert.deepEqual(resp, { ok: true });

  // getUserMedia got the tabCapture stream id
  assert.equal(ctx.gum.calls.length, 1);
  assert.equal(ctx.gum.calls[0].audio.mandatory.chromeMediaSourceId, 'sid-1');

  // exactly one WS, to the configured URL, binary framing
  assert.equal(FakeWebSocket.instances.length, 1);
  const ws = FakeWebSocket.instances[0];
  assert.equal(ws.url, 'ws://127.0.0.1:9001/ws');
  assert.equal(ws.binaryType, 'arraybuffer');

  // audio graph: passthrough gain (user keeps hearing the tab) + processor
  assert.equal(ctx.audio.created.processors.length, 1);
  assert.equal(ctx.audio.created.processors[0].bufferSize, 4096);
  const passthrough = ctx.audio.created.gains.find((g) => g.gain.value === 1.0);
  assert.ok(passthrough, 'no unity-gain passthrough node');

  ws.open();
  assert.deepEqual(JSON.parse(ws.sent[0]), {
    type: 'config', sampleRate: 16000, sourceLang: 'ja', targetLang: 'en', task: 'transcribe',
  });
  const states = rec.runtimeMessages.filter((m) => m.type === 'ws:state').map((m) => m.state);
  assert.deepEqual(states, ['connecting', 'connected']);
});

test('config falls back to protocol defaults when settings are empty', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const ws = FakeWebSocket.instances[0];
  assert.equal(ws.url, 'ws://127.0.0.1:8766/ws');
  ws.open();
  assert.deepEqual(JSON.parse(ws.sent[0]), {
    type: 'config', sampleRate: 16000, sourceLang: 'auto', targetLang: 'ar', task: 'translate',
  });
});

test('start() reports getUserMedia failure via sendResponse', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome, { gumOpts: { error: new Error('denied') } });
  let resp;
  chrome.runtime.onMessage.emit(
    { target: 'offscreen', type: 'start', streamId: 's', settings: {} }, {},
    (r) => { resp = r === undefined ? r : structuredClone(r); },
  );
  await waitFor(() => resp !== undefined);
  assert.equal(resp.ok, false);
  assert.match(resp.error, /denied/);
});

// ------------------------------------------------------------------ chunking --

test('audio is mixed to mono, resampled to 16k and chunked at CHUNK_SAMPLES', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const ws = FakeWebSocket.instances[0];
  ws.open();
  const proc = ctx.audio.created.processors[0];

  // 1.0 s @ 16 kHz = 16000 samples; each block contributes 1600
  for (let i = 0; i < 9; i++) feed(proc);           // 14400 — not enough yet
  assert.equal(ws.binaries().length, 0);

  feed(proc);                                        // 16000 -> one chunk
  const bins = ws.binaries();
  assert.equal(bins.length, 1);
  assert.equal(bins[0].byteLength, 32000);           // 16000 * 2 bytes
  const pcm = new Int16Array(bins[0]);
  // mono mixdown (1.0 + 0.5) / 2 = 0.75 -> 0.75 * 0x7fff = 24575.25 -> trunc
  assert.equal(pcm.length, 16000);
  assert.equal(pcm[0], 24575);
  assert.equal(pcm[15999], 24575);

  // remainder carries over: 5 more blocks = 8000, then 5 more completes chunk 2
  for (let i = 0; i < 5; i++) feed(proc);
  assert.equal(ws.binaries().length, 1);
  for (let i = 0; i < 5; i++) feed(proc);
  assert.equal(ws.binaries().length, 2);
});

test('chunks are not sent while the socket is not open', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const proc = ctx.audio.created.processors[0];
  for (let i = 0; i < 10; i++) feed(proc);           // socket still CONNECTING
  assert.equal(FakeWebSocket.instances[0].binaries().length, 0);
});

test('config_ok renegotiates CHUNK_SECONDS (fixed-clock 3 s mode)', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const ws = FakeWebSocket.instances[0];
  ws.open();

  ws.emitMessage({ type: 'config_ok', chunkSeconds: 3 });
  assert.equal(ev(ctx.sandbox, 'CHUNK_SECONDS'), 3);
  assert.equal(ev(ctx.sandbox, 'CHUNK_SAMPLES'), 48000);

  // invalid values are ignored
  ws.emitMessage({ type: 'config_ok', chunkSeconds: 0 });
  assert.equal(ev(ctx.sandbox, 'CHUNK_SECONDS'), 3);

  // now a chunk needs 48000 samples = 30 blocks
  const proc = ctx.audio.created.processors[0];
  for (let i = 0; i < 29; i++) feed(proc);
  assert.equal(ws.binaries().length, 0);
  feed(proc);
  const bins = ws.binaries();
  assert.equal(bins.length, 1);
  assert.equal(bins[0].byteLength, 96000);
});

// ------------------------------------------------------- pure DSP functions --

test('resampleTo16k: passthrough at 16k, correct length and interpolation', () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  const sb = ctx.sandbox;

  assert.equal(ev(sb, `(() => { const a = new Float32Array([1, 2]); return resampleTo16k(a, 16000) === a; })()`), true);
  assert.deepEqual(Array.from(ev(sb, `resampleTo16k(new Float32Array([0,1,2,3,4,5]), 48000)`)), [0, 3]);
  assert.deepEqual(Array.from(ev(sb, `resampleTo16k(new Float32Array([0,0.5,1]), 24000)`)), [0, 0.75]);
});

test('float32ToInt16: clamps and scales', () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  const out = Array.from(ev(ctx.sandbox, `float32ToInt16(new Float32Array([2, -2, 1, -1, 0.5, 0]))`));
  assert.deepEqual(out, [32767, -32768, 32767, -32768, 16383, 0]);
});

// ------------------------------------------------------ inbound ws messages --

test('transcript messages are relayed to background with overlay defaults', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const ws = FakeWebSocket.instances[0];
  ws.open();
  const rec = chrome.__rec;

  ws.emitMessage({ type: 'transcript', text: '[مرحبا]', raw: 'hello', detectedLang: 'ar', isFinal: true });
  let msgs = rec.runtimeMessages.filter((m) => m.type === 'transcript');
  assert.equal(msgs.length, 1);
  assert.deepEqual(msgs[0], {
    target: 'background', type: 'transcript', text: '[مرحبا]', raw: 'hello',
    detectedLang: 'ar', bilingual: true, isFinal: true,
  });

  // missing fields get defaults; bilingual:false in settings disables bilingual
  ws.emitMessage({ type: 'transcript', text: 'x' });
  msgs = rec.runtimeMessages.filter((m) => m.type === 'transcript');
  assert.equal(msgs[1].raw, '');
  assert.equal(msgs[1].detectedLang, '');
  assert.equal(msgs[1].bilingual, true);
  assert.equal(msgs[1].isFinal, false);
});

test('settings.bilingual=false turns bilingual overlay off', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, { bilingual: false });
  const ws = FakeWebSocket.instances[0];
  ws.open();
  ws.emitMessage({ type: 'transcript', text: 'x' });
  const msg = chrome.__rec.runtimeMessages.find((m) => m.type === 'transcript');
  assert.equal(msg.bilingual, false);
});

test('server error messages become backend:error', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  FakeWebSocket.instances[0].emitMessage({ type: 'error', message: 'bad chunk' });
  const err = chrome.__rec.runtimeMessages.find((m) => m.type === 'backend:error');
  assert.equal(err.message, 'bad chunk');
});

test('malformed ws payloads are logged, never fatal', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const ws = FakeWebSocket.instances[0];
  ws.open();
  ws.emitMessage('this is not json');
  assert.ok(ctx.consoleRec.some((l) => l.level === 'warn' && /bad ws msg/.test(l.args.join(' '))));
  assert.equal(chrome.__rec.runtimeMessages.filter((m) => m.type === 'transcript').length, 0);
});

// ----------------------------------------------------------------- reconnect --

test('initial connect failure surfaces to the user, later ones stay silent', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, { backendUrl: 'ws://nowhere:1/ws' });
  const rec = chrome.__rec;

  const ws1 = FakeWebSocket.instances[0];
  ws1.emitError();   // first failure: reconnectAttempts === 0 -> surface
  let errs = rec.runtimeMessages.filter((m) => m.type === 'backend:error');
  assert.equal(errs.length, 1);
  assert.match(errs[0].message, /Cannot reach backend at ws:\/\/nowhere:1\/ws/);
  assert.ok(rec.runtimeMessages.some((m) => m.type === 'ws:state' && m.state === 'error'));

  ws1.emitClose();   // -> scheduleReconnect, 250 ms
  ctx.timers.fire(0);
  const ws2 = FakeWebSocket.instances[1];
  ws2.emitError();   // attempts > 0 and never opened -> silent
  errs = rec.runtimeMessages.filter((m) => m.type === 'backend:error');
  assert.equal(errs.length, 1);
});

test('reconnect backoff is exponential and capped at 5 s', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});

  const delays = [];
  let ws = FakeWebSocket.instances[0];
  for (let i = 0; i < 7; i++) {
    ws.emitClose();
    // double-close within one window must not schedule a second timer
    if (i === 0) { ws.emitClose(); assert.equal(ctx.timers.timers.length, 1); }
    delays.push(ctx.timers.timers[ctx.timers.timers.length - 1].ms);
    ctx.timers.fire(ctx.timers.timers.length - 1);
    ws = FakeWebSocket.instances[FakeWebSocket.instances.length - 1];
  }
  assert.deepEqual(delays, [250, 500, 1000, 2000, 4000, 5000, 5000]);
  assert.equal(FakeWebSocket.instances.length, 8); // initial + 7 re-dials
});

test('a successful reopen resets the failure surfacing', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const rec = chrome.__rec;

  const ws1 = FakeWebSocket.instances[0];
  ws1.emitError();
  ws1.emitClose();
  ctx.timers.fire(0);
  const ws2 = FakeWebSocket.instances[1];
  ws2.open();                    // reconnect succeeded -> attempts back to 0
  ws2.emitError();               // a later failure must surface again
  const errs = rec.runtimeMessages.filter((m) => m.type === 'backend:error');
  assert.equal(errs.length, 2);
});

// --------------------------------------------------------------------- stop --

test('stop() tears down audio, socket and cancels pending reconnects', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  await startCapture(chrome, ctx.sandbox, {});
  const ws = FakeWebSocket.instances[0];
  ws.open();
  const proc = ctx.audio.created.processors[0];

  ws.emitClose();                              // server dropped us...
  assert.equal(ctx.timers.timers.length, 1);   // ...reconnect scheduled

  let ack;
  chrome.runtime.onMessage.emit({ target: 'offscreen', type: 'stop' }, {}, (r) => { ack = r === undefined ? r : structuredClone(r); });
  await waitFor(() => ack !== undefined);
  assert.deepEqual(ack, { ok: true });

  assert.equal(ctx.timers.timers.length, 0, 'pending reconnect must be cancelled');
  assert.equal(ws.readyState, FakeWebSocket.CLOSED);
  assert.equal(ctx.gum.stopped.count, 1, 'media track stopped');
  assert.equal(ctx.audio.created.processors[0] === proc, true);
  assert.ok(proc.disconnectCount >= 1);
  assert.equal(ev(ctx.sandbox, 'chunkBuffer.length'), 0);
  assert.equal(ev(ctx.sandbox, 'ws'), null);
  assert.equal(ev(ctx.sandbox, 'isRunning'), false);

  // a late close event must NOT schedule another reconnect
  ws.emitClose();
  assert.equal(ctx.timers.timers.length, 0);
});

test('stop() before start is a safe no-op', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  let ack;
  chrome.runtime.onMessage.emit({ target: 'offscreen', type: 'stop' }, {}, (r) => { ack = r === undefined ? r : structuredClone(r); });
  await waitFor(() => ack !== undefined);
  assert.deepEqual(ack, { ok: true });
  assert.equal(FakeWebSocket.instances.length, 0);
});

test('messages for other targets are ignored', async () => {
  const chrome = makeChrome();
  const ctx = loadOffscreen(chrome);
  let acked = false;
  chrome.runtime.onMessage.emit(
    { target: 'background', type: 'start', streamId: 'x', settings: {} }, {}, () => { acked = true; },
  );
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(acked, false);
  assert.equal(FakeWebSocket.instances.length, 0);
});
