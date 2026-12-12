// Tests for extension/background.js — the MV3 service worker that coordinates
// popup <-> native host (backend lifecycle) <-> offscreen (capture) <-> content.
//
// background.js is a plain script; we load it into a node:vm sandbox with a
// fake `chrome` (test/chrome-stub.mjs) and drive it through its message
// listeners, exactly like the real event flow.

import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import {
  makeChrome, makeSandbox, loadScriptInto, waitFor, FakeWebSocket,
} from './chrome-stub.mjs';

function loadBackground(chrome) {
  const { sandbox, consoleRec } = makeSandbox(chrome);
  loadScriptInto(sandbox, 'background.js');
  return { sandbox, consoleRec };
}

/** Emit a message at the background listener and await its sendResponse. */
function call(chrome, msg) {
  return new Promise((resolve) =>
    chrome.runtime.onMessage.emit(msg, {}, (r) => resolve(r === undefined ? r : structuredClone(r))),
  );
}

/** Fire-and-forget emit for cases where the listener never responds. */
function fire(chrome, msg) {
  chrome.runtime.onMessage.emit(msg, {}, () => {});
}

beforeEach(() => { FakeWebSocket.instances.length = 0; });

// ---------------------------------------------------------------- capture --

test('capture:start spawns the backend via the native host and wires everything up', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const rec = chrome.__rec;

  const resp = await call(chrome, {
    type: 'capture:start',
    settings: { backendUrl: 'ws://127.0.0.1:9001/ws', engine: 'whisper', targetLang: 'ar' },
  });
  assert.deepEqual(resp, { ok: true });

  // native host got a start with host/port parsed off backendUrl
  assert.equal(rec.nativePorts.length, 1);
  const start = rec.nativePorts[0].sent[0];
  assert.equal(start.type, 'start');
  assert.equal(start.host, '127.0.0.1');
  assert.equal(start.port, 9001);
  assert.equal(start.engine, 'whisper');
  // languages are NOT part of the native start message — they travel in the
  // WS config from the offscreen document instead
  assert.equal(start.targetLang, undefined);

  // offscreen document created + capture started with the stream id
  assert.equal(rec.offscreenDocs.length, 1);
  const toOff = rec.runtimeMessages.find((m) => m.target === 'offscreen');
  assert.equal(toOff.type, 'start');
  assert.equal(toOff.streamId, 'stream-id-1');
  assert.equal(toOff.settings.engine, 'whisper');

  // content script injected programmatically (ping failed by default)
  assert.deepEqual(rec.insertedCss, [{ target: { tabId: 7 }, files: ['content.css'] }]);
  assert.deepEqual(rec.executedScripts, [{ target: { tabId: 7 }, files: ['content.js'] }]);

  // overlay mounted, storage updated
  const mount = rec.tabMessages.find((t) => t.msg.type === 'overlay:mount');
  assert.ok(mount, 'overlay:mount not sent to content script');
  assert.equal(mount.tabId, 7);
  assert.equal(rec.storage.isCapturing, true);
  assert.equal(rec.storage.activeTabId, 7);

  // status reflects the whole picture
  const st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.isCapturing, true);
  assert.equal(st.activeTabId, 7);
  assert.equal(st.wsState, 'connecting');
  assert.equal(st.backendState, 'up');
  assert.equal(st.backendInfo.pid, 4242);
});

test('capture:start with a live content script does not re-inject', async () => {
  const chrome = makeChrome({ pingWorks: true });
  loadBackground(chrome);
  const resp = await call(chrome, { type: 'capture:start', settings: {} });
  assert.deepEqual(resp, { ok: true });
  assert.equal(chrome.__rec.executedScripts.length, 0);
  assert.equal(chrome.__rec.insertedCss.length, 0);
});

test('capture:start uses msg.tabId via tabs.get and fails cleanly on unknown tabs', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const ok = await call(chrome, { type: 'capture:start', tabId: 7, settings: {} });
  assert.deepEqual(ok, { ok: true });
  assert.equal(chrome.__rec.tabMessages.find((t) => t.msg.type === 'overlay:mount').tabId, 7);

  const bad = await call(chrome, { type: 'capture:start', tabId: 99, settings: {} });
  assert.equal(bad.ok, false);
  assert.match(bad.error, /No tab with id: 99/);
});

test('capture:start degrades gracefully when the native host is missing', async () => {
  const chrome = makeChrome({ nativeThrows: true });
  loadBackground(chrome);
  const rec = chrome.__rec;

  // Start still works — the user may have launched the backend manually.
  const resp = await call(chrome, { type: 'capture:start', settings: {} });
  assert.deepEqual(resp, { ok: true });
  assert.equal(rec.offscreenDocs.length, 1);
  assert.ok(rec.runtimeMessages.find((m) => m.target === 'offscreen' && m.type === 'start'));

  const st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'unavailable');
  assert.match(st.backendInfo.lastError, /native messaging host not found/i);
});

// ------------------------------------------------------- native messaging --

test('native port: started / already_up / stopped / status / error transitions', async () => {
  const chrome = makeChrome({ respondStarted: false });
  loadBackground(chrome);
  const rec = chrome.__rec;

  const pending = call(chrome, { type: 'capture:start', settings: {} });
  await waitFor(() => rec.nativePorts.length === 1);
  const port = rec.nativePorts[0];

  port.onMessage.emit({ type: 'started', pid: 11, wsUrl: 'ws://127.0.0.1:8766/ws' });
  let st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'up');
  assert.deepEqual(st.backendInfo, { pid: 11, wsUrl: 'ws://127.0.0.1:8766/ws' });

  port.onMessage.emit({ type: 'already_up', wsUrl: 'ws://127.0.0.1:8766/ws' });
  st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'up');
  assert.match(st.backendInfo.note, /existing backend/);

  port.onMessage.emit({ type: 'stopped' });
  st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'down');

  port.onMessage.emit({ type: 'status', running: false, pid: 11 });
  st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'down');

  port.onMessage.emit({ type: 'error', message: 'whisper blew up' });
  st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'down');
  assert.equal(st.backendInfo.lastError, 'whisper blew up');

  port.onMessage.emit({ type: 'started', pid: 12, wsUrl: 'ws://x/ws' });
  await pending; // resolve the initial capture:start now that state is up
  const resp = await pending;
  assert.deepEqual(resp, { ok: true });
});

test('native port: onDisconnect with lastError marks backend unavailable', async () => {
  const chrome = makeChrome({ respondStarted: false });
  loadBackground(chrome);
  const rec = chrome.__rec;

  const pending = call(chrome, { type: 'capture:start', settings: {} });
  await waitFor(() => rec.nativePorts.length === 1);
  chrome.runtime.lastError = { message: 'Specified native messaging host not found.' };
  rec.nativePorts[0].onDisconnect.emit();
  chrome.runtime.lastError = null; // real Chrome clears it after the event

  const resp = await pending;
  assert.deepEqual(resp, { ok: true }); // capture continues; backend is optional
  const st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'unavailable');
  assert.match(st.backendInfo.lastError, /not found/);
});

test('native port: clean onDisconnect drops state to down', async () => {
  const chrome = makeChrome(); // respondStarted default: 'started' arrives inline
  loadBackground(chrome);
  const rec = chrome.__rec;

  await call(chrome, { type: 'capture:start', settings: {} });
  let st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'up');

  chrome.runtime.lastError = null;
  rec.nativePorts[0].onDisconnect.emit();
  st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.backendState, 'down');
});

test('backend:logs returns the ring-buffered tail (max 80 lines)', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const rec = chrome.__rec;

  await call(chrome, { type: 'capture:start', settings: {} });
  const port = rec.nativePorts[0];
  for (let i = 1; i <= 100; i++) port.onMessage.emit({ type: 'log', line: 'line-' + i });

  const r = await call(chrome, { type: 'backend:logs' });
  assert.equal(r.lines.length, 80);
  assert.equal(r.lines[0], 'line-21');   // oldest 20 dropped
  assert.equal(r.lines[79], 'line-100'); // newest kept
});

// ------------------------------------------------------------- stop path --

test('capture:stop tears down offscreen, overlay, backend and storage', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const rec = chrome.__rec;

  await call(chrome, { type: 'capture:start', settings: {} });
  const port = rec.nativePorts[0];
  rec.contexts.push({}); // offscreen doc now exists

  const resp = await call(chrome, { type: 'capture:stop' });
  assert.deepEqual(resp, { ok: true });

  assert.ok(rec.runtimeMessages.find((m) => m.target === 'offscreen' && m.type === 'stop'));
  assert.ok(rec.tabMessages.find((t) => t.msg.type === 'overlay:unmount'));
  assert.deepEqual(port.sent[port.sent.length - 1], { type: 'stop' });
  assert.equal(port.disconnected, true);
  assert.equal(rec.storage.isCapturing, false);
  assert.equal(rec.storage.activeTabId, null);

  const st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.isCapturing, false);
  assert.equal(st.wsState, 'idle');
  assert.equal(st.backendState, 'down');
});

test('tabs.onRemoved for the captured tab auto-stops capture', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const rec = chrome.__rec;

  await call(chrome, { type: 'capture:start', settings: {} });
  chrome.tabs.onRemoved.emit(7);
  await waitFor(() => rec.storage.isCapturing === false);

  const st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.isCapturing, false);
  assert.equal(rec.nativePorts[0].disconnected, true);
});

test('tabs.onRemoved for another tab leaves capture alone', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  await call(chrome, { type: 'capture:start', settings: {} });
  chrome.tabs.onRemoved.emit(123);
  const st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.isCapturing, true);
});

// ------------------------------------------------------- message routing --

test('ws:state messages update the reported websocket state', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  await call(chrome, { type: 'capture:start', settings: {} });

  fire(chrome, { type: 'ws:state', state: 'connected' });
  let st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.wsState, 'connected');

  fire(chrome, { type: 'ws:state', state: 'error' });
  st = await call(chrome, { type: 'capture:status' });
  assert.equal(st.wsState, 'error');
});

test('transcripts from offscreen are forwarded to the captured tab overlay', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const rec = chrome.__rec;
  await call(chrome, { type: 'capture:start', settings: {} });

  fire(chrome, { type: 'transcript', text: '[مرحبا]', raw: 'hello', isFinal: false });
  await waitFor(() => rec.tabMessages.some((t) => t.msg.type === 'overlay:text'));
  const fwd = rec.tabMessages.find((t) => t.msg.type === 'overlay:text');
  assert.equal(fwd.tabId, 7);
  assert.equal(fwd.msg.text, '[مرحبا]');
  assert.equal(fwd.msg.raw, 'hello');
  assert.equal(fwd.msg.bilingual, true);  // default on
  assert.equal(fwd.msg.isFinal, false);

  fire(chrome, { type: 'transcript', text: 'x', bilingual: false, isFinal: true });
  await waitFor(() => rec.tabMessages.filter((t) => t.msg.type === 'overlay:text').length === 2);
  const fwd2 = rec.tabMessages.filter((t) => t.msg.type === 'overlay:text')[1];
  assert.equal(fwd2.msg.bilingual, false);
  assert.equal(fwd2.msg.isFinal, true);
});

test('backend:error from offscreen surfaces as overlay:error', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const rec = chrome.__rec;
  await call(chrome, { type: 'capture:start', settings: {} });

  fire(chrome, { type: 'backend:error', message: 'Cannot reach backend' });
  await waitFor(() => rec.tabMessages.some((t) => t.msg.type === 'overlay:error'));
  const fwd = rec.tabMessages.find((t) => t.msg.type === 'overlay:error');
  assert.equal(fwd.msg.message, 'Cannot reach backend');
});

test('messages for other targets are ignored', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  const rec = chrome.__rec;
  await call(chrome, { type: 'capture:start', settings: {} });
  const before = rec.tabMessages.length;

  fire(chrome, { target: 'offscreen', type: 'transcript', text: 'nope' });
  fire(chrome, { target: 'content', type: 'capture:stop' });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(rec.tabMessages.length, before);
});

test('overlay:check reports whether the sender tab is the capture tab', async () => {
  const chrome = makeChrome();
  loadBackground(chrome);
  await call(chrome, { type: 'capture:start', tabId: 7, settings: {} });

  // structuredClone like call(): responses are built inside the vm sandbox,
  // whose realm prototypes fail deepStrictEqual against host-realm literals.
  const ask = (sender) => new Promise((resolve) =>
    chrome.runtime.onMessage.emit({ type: 'overlay:check' }, sender,
      (r) => resolve(r === undefined ? r : structuredClone(r))));

  // The captured tab is confirmed; every other sender (a different tab, or a
  // popup sender with no sender.tab) must not restore the overlay — that is
  // what keeps invisible orphan overlays off tabs merely loaded mid-capture.
  assert.deepEqual(await ask({ tab: { id: 7 } }), { isCaptureTab: true });
  assert.deepEqual(await ask({ tab: { id: 99 } }), { isCaptureTab: false });
  assert.deepEqual(await ask({}), { isCaptureTab: false });
});
