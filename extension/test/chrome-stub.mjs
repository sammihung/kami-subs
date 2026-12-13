// Shared fakes for testing the Kami Subs extension scripts (background.js,
// offscreen.js) inside a node:vm sandbox. Zero dependencies — node:test only.

import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const EXT_DIR = path.resolve(HERE, '..');

// ---------------------------------------------------------------- utilities --

export class Emitter {
  constructor() { this.listeners = []; }
  addListener(fn) { this.listeners.push(fn); }
  removeListener(fn) { this.listeners = this.listeners.filter((f) => f !== fn); }
  emit(...args) { for (const fn of [...this.listeners]) fn(...args); }
}

export function makeConsole(rec) {
  const mk = (level) => (...args) => rec.push({ level, args: args.map(String) });
  return { log: mk('log'), warn: mk('warn'), error: mk('error'), info: mk('info'), debug: mk('debug') };
}

/** Poll until cond() is true (real timers, test realm). Throws after ms. */
export async function waitFor(cond, ms = 3000) {
  const t0 = Date.now();
  while (!cond()) {
    if (Date.now() - t0 > ms) throw new Error('waitFor: timed out');
    await new Promise((r) => setTimeout(r, 2));
  }
}

/** Deterministic setTimeout/clearTimeout stand-ins: fire() runs a recorded timer. */
export function makeManualTimers() {
  const timers = [];
  let nextId = 1;
  return {
    timers,
    setTimeout: (fn, ms) => { const id = nextId++; timers.push({ id, fn, ms }); return id; },
    clearTimeout: (id) => {
      const i = timers.findIndex((t) => t.id === id);
      if (i >= 0) timers.splice(i, 1);
    },
    fire: (index = 0) => {
      const t = timers[index];
      if (!t) throw new Error(`no recorded timer at index ${index}`);
      timers.splice(index, 1);
      t.fn();
    },
  };
}

// ------------------------------------------------------------------- chrome --

export function makeChrome(opts = {}) {
  const rec = {
    runtimeMessages: [],   // chrome.runtime.sendMessage payloads
    tabMessages: [],       // { tabId, msg } — tabs.sendMessage (non-ping)
    storageSets: [],
    storage: {},
    offscreenDocs: [],
    insertedCss: [],
    executedScripts: [],
    contexts: [],                     // what runtime.getContexts returns
    nativePorts: [],
    activeTab: opts.activeTab ?? { id: 7, url: 'https://example.com/watch' },
  };

  const chrome = {
    __rec: rec,
    __opts: opts,
    runtime: {
      lastError: null,
      onMessage: new Emitter(),
      getURL: (p) => 'chrome-extension://kami-test/' + p,
      getContexts: async () => rec.contexts,
      // payloads are structuredCloned: scripts run in a vm realm, and
      // cross-realm objects fail deepStrictEqual prototype checks in tests.
      sendMessage: async (msg) => { rec.runtimeMessages.push(structuredClone(msg)); },
      connectNative: (host) => {
        if (opts.nativeThrows) {
          throw new Error('Specified native messaging host not found.');
        }
        const port = {
          host,
          sent: [],
          disconnected: false,
          onMessage: new Emitter(),
          onDisconnect: new Emitter(),
          postMessage: (msg) => {
            port.sent.push(structuredClone(msg));
            if (opts.respondStarted !== false && msg && msg.type === 'start') {
              // happy path: backend confirms ready synchronously
              port.onMessage.emit({
                type: 'started',
                pid: 4242,
                wsUrl: msg.host ? `ws://${msg.host}:${msg.port}/ws` : 'ws://127.0.0.1:8766/ws',
              });
            }
          },
          disconnect: () => { port.disconnected = true; port.onDisconnect.emit(); },
        };
        rec.nativePorts.push(port);
        return port;
      },
    },
    tabs: {
      onRemoved: new Emitter(),
      query: async (q) => (q.active ? [rec.activeTab] : []),
      get: async (tabId) => {
        if (tabId === rec.activeTab.id) return rec.activeTab;
        throw new Error('No tab with id: ' + tabId);
      },
      sendMessage: async (tabId, msg) => {
        if (msg && msg.type === 'ping') {
          if (opts.pingWorks) return { pong: true };
          throw new Error('Could not establish connection. Receiving end does not exist.');
        }
        rec.tabMessages.push({ tabId, msg: structuredClone(msg) });
      },
    },
    storage: {
      onChanged: new Emitter(),
      local: {
        set: async (obj) => { Object.assign(rec.storage, obj); rec.storageSets.push(obj); },
        get: async (keys) => {
          const out = {};
          for (const k of [].concat(keys)) if (k in rec.storage) out[k] = rec.storage[k];
          return out;
        },
      },
    },
    scripting: {
      insertCSS: async (o) => { rec.insertedCss.push(structuredClone(o)); },
      executeScript: async (o) => { rec.executedScripts.push(structuredClone(o)); },
    },
    tabCapture: {
      // mirrors real Chrome: lastError is set before the callback and
      // cleared after it returns
      getMediaStreamId: (o, cb) => {
        if (opts.tabCaptureError) chrome.runtime.lastError = opts.tabCaptureError;
        try {
          cb(opts.streamId ?? 'stream-id-1');
        } finally {
          chrome.runtime.lastError = null;
        }
      },
    },
    offscreen: {
      createDocument: async (o) => { rec.offscreenDocs.push(structuredClone(o)); },
    },
  };
  return chrome;
}

// ------------------------------------------------------------------- sandbox --

export function makeSandbox(chrome, extras = {}) {
  const consoleRec = [];
  const sandbox = vm.createContext({
    chrome,
    console: makeConsole(consoleRec),
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    ...extras,
  });
  return { sandbox, consoleRec };
}

export function loadScriptInto(sandbox, relFile) {
  const src = fs.readFileSync(path.join(EXT_DIR, relFile), 'utf8');
  vm.runInContext(src, sandbox, { filename: relFile });
}

/** Evaluate an expression in the sandbox (can see top-level let/const/functions). */
export const ev = (sandbox, expr) => vm.runInContext(expr, sandbox);

// ----------------------------------------------------------------- WebSocket --

export class FakeWebSocket {
  static instances = [];
  static CONNECTING = 0;
  static OPEN = 1;
  static CLOSING = 2;
  static CLOSED = 3;

  constructor(url) {
    this.url = url;
    this.binaryType = '';
    this.readyState = FakeWebSocket.CONNECTING;
    this.sent = [];
    this._listeners = { open: [], message: [], error: [], close: [] };
    FakeWebSocket.instances.push(this);
  }

  addEventListener(type, fn) { this._listeners[type].push(fn); }
  send(data) { this.sent.push(data); }
  close() {
    if (this.readyState === FakeWebSocket.OPEN || this.readyState === FakeWebSocket.CONNECTING) {
      this._emitClose();
    }
  }

  // -- test drivers --
  open() { this.readyState = FakeWebSocket.OPEN; this._emit('open', {}); }
  emitMessage(data) {
    this._emit('message', { data: typeof data === 'string' ? data : JSON.stringify(data) });
  }
  emitError() { this._emit('error', {}); }
  emitClose() { this._emitClose(); }

  _emitClose() {
    this.readyState = FakeWebSocket.CLOSED;
    this._emit('close', {});
  }
  _emit(type, arg) { for (const fn of this._listeners[type]) fn(arg); }

  /** binary payloads only (strings are JSON control messages) */
  binaries() { return this.sent.filter((d) => typeof d !== 'string'); }
}

// ------------------------------------------------------------------- audio ----

export function makeAudioCtx(sampleRate = 48000) {
  const created = { sources: [], gains: [], processors: [] };

  class FakeNode {
    constructor(kind) { this.kind = kind; this.connections = []; this.disconnectCount = 0; }
    connect(dest) { this.connections.push(dest); return dest; }
    disconnect() { this.disconnectCount++; }
  }

  class FakeAudioContext {
    constructor() {
      this.sampleRate = sampleRate;
      this.destination = new FakeNode('destination');
      this.closed = false;
    }
    createMediaStreamSource(stream) {
      const n = new FakeNode('source'); n.stream = stream; created.sources.push(n); return n;
    }
    createGain() {
      const n = new FakeNode('gain'); n.gain = { value: 1.0 }; created.gains.push(n); return n;
    }
    createScriptProcessor(bufSize, inCh, outCh) {
      const n = new FakeNode('processor');
      n.bufferSize = bufSize; n.numberOfInputs = inCh; n.numberOfOutputs = outCh;
      n.onaudioprocess = null;
      created.processors.push(n);
      return n;
    }
    async close() { this.closed = true; }
  }

  return { FakeAudioContext, created };
}

export function makeGUM(opts = {}) {
  const calls = [];
  const stopped = { count: 0 };
  const track = { stop() { stopped.count++; } };
  const stream = { getTracks: () => [track] };
  const gum = async (constraints) => {
    calls.push(constraints);
    if (opts.error) throw opts.error;
    return stream;
  };
  return { gum, calls, stream, stopped };
}
