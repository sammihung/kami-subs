// Tests for extension/content.js — the subtitle overlay. Focus: the display
// model (one line at a time) and the MIN_LINE_MS min-hold that keeps a
// committed line on screen long enough to read before the next sentence
// replaces it. Loaded into a node:vm sandbox with a fake chrome
// (test/chrome-stub.mjs), a minimal DOM stub, and manual timers so the
// hold/clear deadlines fire deterministically.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  makeChrome, makeSandbox, loadScriptInto, makeManualTimers, ev,
} from './chrome-stub.mjs';

// ------------------------------------------------------------- DOM stub --

function fakeEl(tag) {
  const el = {
    tagName: tag,
    children: [],
    style: { setProperty() {} },
    dataset: {},
    _classes: new Set(),
    textContent: '',
    dir: '',
    appendChild(c) { el.children.push(c); return c; },
    remove() {},
    setAttribute() {},
    addEventListener() {},
    removeEventListener() {},
    querySelectorAll: () => [],
    getBoundingClientRect: () => ({ top: 0, left: 0, width: 320, height: 180 }),
  };
  el.classList = {
    add: (...c) => c.forEach((x) => el._classes.add(x)),
    remove: (...c) => c.forEach((x) => el._classes.delete(x)),
    toggle: (c, on) => { if (on) el._classes.add(c); else el._classes.delete(c); },
    contains: (c) => el._classes.has(c),
  };
  return el;
}

function makeDom() {
  const document = {
    body: fakeEl('body'),
    documentElement: fakeEl('html'),
    fullscreenElement: null,
    createElement: (t) => fakeEl(t),
    querySelectorAll: () => [],
    addEventListener() {},
    removeEventListener() {},
  };
  const window = {
    addEventListener() {},
    removeEventListener() {},
    innerWidth: 1280,
    innerHeight: 720,
    ResizeObserver: class { observe() {} disconnect() {} },
  };
  return { document, window };
}

function loadContent() {
  const chrome = makeChrome();
  const timers = makeManualTimers();
  const dom = makeDom();
  const { sandbox } = makeSandbox(chrome, {
    document: dom.document,
    window: dom.window,
    setTimeout: timers.setTimeout,
    clearTimeout: timers.clearTimeout,
  });
  loadScriptInto(sandbox, 'content.js');
  return { chrome, sandbox, timers };
}

/** Emit an overlay:text message at the content listener. */
function send(chrome, text, raw, isFinal) {
  chrome.runtime.onMessage.emit(
    { type: 'overlay:text', text, raw: raw || '', isFinal }, {}, () => {});
}

const shown = (sandbox) => ev(sandbox, 'textEl && textEl.textContent');
const visible = (sandbox) => ev(sandbox, 'overlayEl && overlayEl.classList.contains("kami-visible")');
const holdQueued = (sandbox) => ev(sandbox, 'pendingHold !== null');

// ------------------------------------------------------------------ tests --

test('a final line appears immediately and marks the line as committed', () => {
  const { chrome, sandbox } = loadContent();
  send(chrome, 'sentence one.', 'sentence one.', true);
  assert.equal(shown(sandbox), 'sentence one.');
  assert.equal(visible(sandbox), true);
  assert.equal(ev(sandbox, 'lineIsFinal'), true);
});

test('the next sentence is held MIN_LINE_MS before it replaces a final line', () => {
  const { chrome, sandbox, timers } = loadContent();
  send(chrome, 'sentence one.', 'sentence one.', true);
  send(chrome, 'hello wor', 'hello world', false);
  // still showing the old line; the new text is queued, not applied
  assert.equal(shown(sandbox), 'sentence one.');
  assert.equal(holdQueued(sandbox), true);
  const hold = timers.timers.find((t) => t.ms > 0 && t.ms <= 2000);
  assert.ok(hold, 'a hold timer within MIN_LINE_MS was scheduled');
  timers.fire(timers.timers.indexOf(hold));
  assert.equal(shown(sandbox), 'hello wor');
  assert.equal(holdQueued(sandbox), false);
});

test('held text keeps the newest arrival (latest wins, no stale swap)', () => {
  const { chrome, sandbox, timers } = loadContent();
  send(chrome, 'sentence one.', 'sentence one.', true);
  send(chrome, 'hello wor', 'hello world', false);
  send(chrome, 'hello world', 'hello world', false);
  send(chrome, 'hello world now', 'hello world now', true);
  const hold = timers.timers.find((t) => t.ms > 0 && t.ms <= 2000);
  timers.fire(timers.timers.indexOf(hold));
  assert.equal(shown(sandbox), 'hello world now');
});

test('growing partials of the shown line apply immediately (live feel)', () => {
  const { chrome, sandbox, timers } = loadContent();
  send(chrome, 'hello', 'hello there', false);
  send(chrome, 'hello there', 'hello there friend', false);
  assert.equal(shown(sandbox), 'hello there');
  assert.equal(holdQueued(sandbox), false);
  assert.equal(timers.timers.filter((t) => t.ms <= 2000).length, 0,
    'no min-hold timer for same-line updates');
});

test('the final form of the shown line applies immediately (no self-hold)', () => {
  const { chrome, sandbox } = loadContent();
  send(chrome, 'hello there', 'hello there friend', false);
  send(chrome, 'hello there friend.', 'hello there friend.', true);
  assert.equal(shown(sandbox), 'hello there friend.');
  assert.equal(ev(sandbox, 'lineIsFinal'), true);
});

test('an empty transcript clears the hold state so the next line is not gated', () => {
  const { chrome, sandbox, timers } = loadContent();
  send(chrome, 'sentence one.', 'sentence one.', true);
  send(chrome, 'hello wor', 'hello world', false);   // queued behind the hold
  send(chrome, '', '', true);                          // clear
  assert.equal(shown(sandbox), '');
  assert.equal(visible(sandbox), false);
  assert.equal(holdQueued(sandbox), false);
  assert.equal(timers.timers.filter((t) => t.ms <= 2000).length, 0);
  // next sentence now applies at once: the cleared line is not "final"
  send(chrome, 'fresh line', 'fresh line', true);
  assert.equal(shown(sandbox), 'fresh line');
});

test('the idle clear timer still fires after CLEAR_AFTER_MS of silence', () => {
  const { chrome, sandbox, timers } = loadContent();
  send(chrome, 'sentence one.', 'sentence one.', true);
  const hide = timers.timers.find((t) => t.ms === 4000);
  assert.ok(hide, 'idle-clear timer scheduled');
  timers.fire(timers.timers.indexOf(hide));
  assert.equal(visible(sandbox), false);
  assert.equal(shown(sandbox), '');
});