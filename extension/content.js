// Kami Subs — content script
// Mounts a subtitle overlay anchored over the most likely active video element.

const OVERLAY_ID = 'kami-subs-overlay';
const MAX_VISIBLE_CHARS = 180;
// Clear the overlay this long after the last transcript update. While someone's
// talking, updates land ~every second and keep resetting this timer, so the
// line stays put; it only fades once speech actually stops for a few seconds.
const CLEAR_AFTER_MS = 4000;
// Minimum on-screen time for a committed line before the NEXT sentence may
// replace it. Short pauses between utterances make the backend commit early,
// so without a floor the previous line vanishes before it can be read. The
// hold only gates replacements by a new sentence: updates that finalize or
// grow the line already on screen apply immediately, so live-caption feel
// (and translation latency) are untouched.
const MIN_LINE_MS = 2000;

// Per-span base direction from the first strong (letter) character: the
// Hebrew/Arabic blocks are RTL, everything else renders LTR. Replaces the old
// hardcoded dir='rtl' on the container so bilingual lines with mixed-direction
// spans (e.g. an English translation over an Arabic original) each resolve
// with their own direction instead of fighting one container.
const RTL_CHAR = /[\u0591-\u08FF\uFB1D-\uFDFD\uFE70-\uFEFF]/;
const LTR_CHAR = /[A-Za-z\u00C0-\u024F\u0370-\u03FF\u3041-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7A3]/;
function detectDir(s) {
  for (const ch of s || '') {
    if (RTL_CHAR.test(ch)) return 'rtl';
    if (LTR_CHAR.test(ch)) return 'ltr';
  }
  return 'ltr';
}

let overlayEl = null;
let textEl = null;
let origEl = null;
let hideTimer = null;
// Min-hold state for committed lines (see MIN_LINE_MS).
let lineShownAt = 0;      // when the currently displayed text was applied
let lineIsFinal = false;  // was that text a committed (final) sentence?
let holdTimer = null;     // pending swap to the newest held text
let pendingHold = null;   // {text, raw, isFinal} waiting out the min-hold
let trackedVideo = null;
let resizeObserver = null;
let scrollHandler = null;
let lastText = '';
let lastRaw = '';
// Display-only settings the user can flip live from the popup while capture
// is running. Kept in sync via chrome.storage.onChanged so Bilingual / Font
// size / Position apply immediately — no stop/start cycle needed.
let displaySettings = { bilingual: true, fontSize: 28, position: 'bottom' };

function pickPrimaryVideo() {
  const videos = Array.from(document.querySelectorAll('video'));
  if (videos.length === 0) return null;
  // Prefer the largest visible video.
  let best = null;
  let bestArea = 0;
  for (const v of videos) {
    const r = v.getBoundingClientRect();
    const area = Math.max(0, r.width) * Math.max(0, r.height);
    if (area > bestArea) { bestArea = area; best = v; }
  }
  return best;
}

function currentOverlayHost() {
  // When something is in fullscreen, browsers paint a "top layer" above
  // everything else and only descendants of the fullscreen element are visible.
  // Re-parent the overlay there so subtitles survive fullscreen.
  return document.fullscreenElement || document.webkitFullscreenElement || document.documentElement;
}

function ensureOverlay(settings) {
  // If we hold a reference that's still in the DOM, reuse it.
  if (overlayEl && overlayEl.isConnected) {
    const host = currentOverlayHost();
    if (overlayEl.parentNode !== host) host.appendChild(overlayEl);
    // Reuse path must apply settings too: the overlay can pre-exist this
    // call (e.g. overlay:text raced ahead of the storage-restore mount()),
    // in which case the creation-time applySettings never ran for the
    // current settings and font size / position would stay at defaults.
    applySettings(settings);
    return overlayEl;
  }
  // Service-worker restarts or stale content-script reloads can leave orphan
  // overlay elements in the DOM that we no longer hold a ref to. Sweep them
  // out before creating a new one — otherwise they stack.
  document.querySelectorAll('#' + OVERLAY_ID).forEach(n => n.remove());
  overlayEl = document.createElement('div');
  overlayEl.id = OVERLAY_ID;
  textEl = document.createElement('span');
  textEl.className = 'kami-subs-text';
  overlayEl.appendChild(textEl);
  origEl = document.createElement('span');
  origEl.className = 'kami-subs-orig';
  overlayEl.appendChild(origEl);
  currentOverlayHost().appendChild(overlayEl);
  applySettings(settings || {});
  return overlayEl;
}

function relocateForFullscreen() {
  if (!overlayEl) return;
  const host = currentOverlayHost();
  if (overlayEl.parentNode !== host) host.appendChild(overlayEl);
  positionOverlayOverVideo();
}
document.addEventListener('fullscreenchange', relocateForFullscreen);
document.addEventListener('webkitfullscreenchange', relocateForFullscreen);

function applySettings(settings) {
  if (!overlayEl) return;
  const fontSize = settings.fontSize || 28;
  overlayEl.style.setProperty('--kami-font-size', fontSize + 'px');
  const position = settings.position || 'bottom';
  overlayEl.dataset.position = position;
}

function positionOverlayOverVideo() {
  if (!overlayEl) return;
  // Viewport-anchored positioning works reliably in every layout:
  // tall pages, fullscreen players, iframes, weird custom skins, etc.
  // Trying to follow the video element's bounding box ends up offscreen
  // whenever the player is taller than the viewport or scrolls oddly.
  overlayEl.style.left = '50%';
  overlayEl.style.transform = 'translateX(-50%)';
  overlayEl.style.width = 'min(86vw, 1200px)';
  if ((overlayEl.dataset.position || 'bottom') === 'top') {
    overlayEl.style.top = '6vh';
    overlayEl.style.bottom = '';
  } else {
    overlayEl.style.bottom = '8vh';
    overlayEl.style.top = '';
  }
}

function trackVideo() {
  // Guard against double-mount: drop any listeners/observer from a previous
  // trackVideo call, otherwise the overwritten scrollHandler reference leaks
  // (positionOverlayOverVideo would run twice per scroll/resize event).
  untrackVideo();
  trackedVideo = pickPrimaryVideo();
  if (resizeObserver) try { resizeObserver.disconnect(); } catch (e) {}
  if (window.ResizeObserver && trackedVideo) {
    resizeObserver = new ResizeObserver(() => positionOverlayOverVideo());
    resizeObserver.observe(trackedVideo);
  }
  scrollHandler = () => positionOverlayOverVideo();
  window.addEventListener('scroll', scrollHandler, { passive: true });
  window.addEventListener('resize', scrollHandler);
  positionOverlayOverVideo();
}

function untrackVideo() {
  if (resizeObserver) { try { resizeObserver.disconnect(); } catch (e) {} resizeObserver = null; }
  if (scrollHandler) {
    window.removeEventListener('scroll', scrollHandler);
    window.removeEventListener('resize', scrollHandler);
    scrollHandler = null;
  }
  trackedVideo = null;
}

function mount(settings) {
  if (settings) {
    displaySettings = {
      bilingual: settings.bilingual !== false,
      fontSize: settings.fontSize || 28,
      position: settings.position || 'bottom',
    };
  }
  ensureOverlay(displaySettings);
  trackVideo();
  // Don't reveal the overlay until we actually have text — otherwise the user
  // sees an empty black padded box during the seconds before the first chunk.
}

function unmount() {
  if (hideTimer) { clearTimeout(hideTimer); hideTimer = null; }
  if (holdTimer) { clearTimeout(holdTimer); holdTimer = null; }
  pendingHold = null;
  lineIsFinal = false;
  untrackVideo();
  // Belt-and-suspenders: remove every #kami-subs-overlay in the DOM, not just
  // the one we hold a ref to (defensive against orphans from previous loads).
  document.querySelectorAll('#' + OVERLAY_ID).forEach(n => n.remove());
  overlayEl = null;
  textEl = null;
  origEl = null;
  lastText = '';
  lastRaw = '';
}

function setText(text, raw, isFinal) {
  // A committed line on screen means anything arriving next belongs to the
  // following sentence — hold it MIN_LINE_MS so readers get their time.
  // Everything else (growing partials, the final form of the shown line)
  // applies right away.
  const t0 = (text || '').trim();
  if (t0 && lineIsFinal) {
    const wait = MIN_LINE_MS - (Date.now() - lineShownAt);
    if (wait > 0) {
      pendingHold = { text, raw, isFinal };
      if (!holdTimer) holdTimer = setTimeout(flushHold, wait);
      return;
    }
  }
  applyText(text, raw, isFinal);
}

function flushHold() {
  holdTimer = null;
  const p = pendingHold;
  pendingHold = null;
  if (p) applyText(p.text, p.raw, p.isFinal);
}

function applyText(text, raw, isFinal) {
  if (!overlayEl) ensureOverlay(displaySettings);
  let t = (text || '').trim();
  let o = (raw || '').trim();
  if (!t) {
    // Empty transcript — hide instead of showing a blank black box.
    overlayEl.classList.remove('kami-visible', 'kami-bilingual');
    textEl.textContent = '';
    if (origEl) origEl.textContent = '';
    lineIsFinal = false;
    if (holdTimer) { clearTimeout(holdTimer); holdTimer = null; }
    pendingHold = null;
    return;
  }
  if (t.length > MAX_VISIBLE_CHARS) t = '…' + t.slice(-MAX_VISIBLE_CHARS);
  if (o.length > MAX_VISIBLE_CHARS) o = '…' + o.slice(-MAX_VISIBLE_CHARS);
  textEl.textContent = t;
  textEl.dir = detectDir(t);
  // Bilingual mode: the source line goes under the translation, but only
  // when it actually differs (pass-through translation would duplicate).
  // The flag comes from displaySettings (live storage sync), not the message.
  const showOrig = displaySettings.bilingual !== false && o && o !== t;
  if (origEl) {
    origEl.textContent = showOrig ? o : '';
    origEl.dir = detectDir(o);
    overlayEl.classList.toggle('kami-bilingual', !!showOrig);
  }
  overlayEl.classList.add('kami-visible');
  lineShownAt = Date.now();
  lineIsFinal = !!isFinal;
  positionOverlayOverVideo();
  // Reset the idle clear-timer on every update. The line persists through the
  // gaps between chunks but disappears once speech stops for CLEAR_AFTER_MS.
  if (hideTimer) clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    if (overlayEl) {
      overlayEl.classList.remove('kami-visible', 'kami-bilingual');
      if (textEl) textEl.textContent = '';
      if (origEl) origEl.textContent = '';
    }
    hideTimer = null;
  }, CLEAR_AFTER_MS);
}

function showError(msg) {
  if (!overlayEl) ensureOverlay(displaySettings);
  if (origEl) origEl.textContent = '';
  overlayEl.classList.remove('kami-bilingual');
  textEl.textContent = '⚠ ' + msg;
  textEl.dir = detectDir(msg);
  overlayEl.classList.add('kami-visible', 'kami-error');
  if (hideTimer) clearTimeout(hideTimer);
  if (holdTimer) { clearTimeout(holdTimer); holdTimer = null; }
  pendingHold = null;
  lineIsFinal = false;
  // Same idle-clear behaviour as subtitle lines: the hint fades after
  // CLEAR_AFTER_MS of silence so it can never hang on screen forever when
  // the session goes quiet. The popup status line still surfaces the error.
  hideTimer = setTimeout(() => {
    if (overlayEl) {
      overlayEl.classList.remove('kami-visible', 'kami-error');
      if (textEl) textEl.textContent = '';
    }
    hideTimer = null;
  }, CLEAR_AFTER_MS);
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type) return;
  switch (msg.type) {
    case 'ping':            sendResponse({ ok: true }); return true;
    case 'overlay:mount':   mount(msg.settings); break;
    case 'overlay:unmount': unmount(); break;
    case 'overlay:text':    lastText = msg.text || ''; lastRaw = msg.raw || ''; setText(msg.text, msg.raw, msg.isFinal); break;
    case 'overlay:error':   showError(msg.message); break;
  }
});

// If the page loads while capture is already active, restore the overlay —
// but only on the tab that is actually being captured. overlay:text and
// overlay:unmount are only ever sent to activeTabId, so mounting unconditionally
// would leave an invisible orphan overlay on every tab loaded during capture
// (and it would never be cleaned up). Content scripts can't know their own
// tab id, so ask the background.
chrome.storage.local.get(['isCapturing', 'settings'], (s) => {
  if (!s || !s.isCapturing) return;
  chrome.runtime.sendMessage({ type: 'overlay:check' }, (res) => {
    if (res && res.isCaptureTab) mount(s.settings || {});
  });
});

// Live display-settings sync: the popup writes chrome.storage.local on every
// change; applying them here means Bilingual / Font size / Position take
// effect on the current line immediately. Audio-side settings (source/target
// language, translator) still need a restart — they rebuild the server session.
chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== 'local' || !changes.settings) return;
  const s = changes.settings.newValue || {};
  displaySettings = {
    bilingual: s.bilingual !== false,
    fontSize: s.fontSize || 28,
    position: s.position || 'bottom',
  };
  if (!overlayEl) return; // overlay not mounted yet — mount() picks it up
  applySettings(displaySettings);
  if (overlayEl.classList.contains('kami-visible') && lastText) {
    setText(lastText, lastRaw); // re-render the current line with the new settings
  }
});
