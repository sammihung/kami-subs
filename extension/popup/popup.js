// Kami Subs — popup controller

const $ = (id) => document.getElementById(id);

const els = {
  toggle: $('toggle'),
  status: $('status'),
  backendStatus: $('backendStatus'),
  sourceLang: $('sourceLang'),
  targetLang: $('targetLang'),
  fontSize: $('fontSize'),
  fontSizeVal: $('fontSizeVal'),
  position: $('position'),
  bilingual: $('bilingual'),
  backendUrl: $('backendUrl'),
  device: $('device'),
  translator: $('translator'),
  task: $('task'),
  logBox: $('logBox'),
  logTail: $('logTail'),
};

const DEFAULTS = {
  sourceLang: 'auto',
  targetLang: 'zh-TW',
  fontSize: 28,
  position: 'bottom',
  bilingual: true,
  backendUrl: 'ws://127.0.0.1:8766/ws',
  task: 'translate',
  device: 'auto',
  translator: 'llm',
};

// compute_type pairs naturally with device — float16 on GPU, int8 on CPU.
// For "auto" we hint float16; the backend downgrades to int8 itself if it ends
// up falling back to CPU, so this is just the preferred GPU compute type.
function computeFor(device) { return device === 'cpu' ? 'int8' : 'float16'; }

async function loadSettings() {
  const stored = await chrome.storage.local.get('settings');
  const s = { ...DEFAULTS, ...(stored.settings || {}) };
  els.sourceLang.value = s.sourceLang;
  els.targetLang.value = s.targetLang;
  els.fontSize.value = s.fontSize;
  els.fontSizeVal.textContent = s.fontSize;
  els.position.value = s.position;
  els.bilingual.checked = s.bilingual !== false;
  els.backendUrl.value = s.backendUrl;
  els.device.value = s.device;
  els.translator.value = s.translator;
  els.task.value = s.task || DEFAULTS.task;
  return s;
}

async function saveSettings() {
  const device = els.device.value;
  const s = {
    sourceLang: els.sourceLang.value,
    targetLang: els.targetLang.value,
    fontSize: parseInt(els.fontSize.value, 10),
    position: els.position.value,
    bilingual: els.bilingual.checked,
    engine: 'cohere', // the only engine; whisper weights were deleted
    backendUrl: els.backendUrl.value.trim() || DEFAULTS.backendUrl,
    task: els.task.value || DEFAULTS.task,
    device,
    compute: computeFor(device),
    translator: els.translator.value,
  };
  await chrome.storage.local.set({ settings: s });
  return s;
}

function setStatus(text, kind) {
  els.status.textContent = text;
  els.status.className = 'status ' + (kind || 'idle');
}

function setBackendStatus(state, info) {
  // state: unknown | starting | up | down | unavailable
  const map = {
    unknown:     ['Backend: unknown',                'idle'],
    starting:    ['Backend: starting…',              'starting'],
    up:          [`Backend: up${info && info.pid ? ' (pid ' + info.pid + ')' : ''}`, 'up'],
    down:        ['Backend: down',                   'down'],
    unavailable: ['Backend: native host missing — run install.ps1', 'bad'],
  };
  const [text, cls] = map[state] || map.unknown;
  els.backendStatus.textContent = text;
  els.backendStatus.className = 'backend-status ' + cls;
}

async function refreshLogs() {
  try {
    const res = await chrome.runtime.sendMessage({ target: 'background', type: 'backend:logs' });
    if (res && Array.isArray(res.lines) && res.lines.length) {
      els.logBox.hidden = false;
      els.logTail.textContent = res.lines.join('\n');
      els.logTail.scrollTop = els.logTail.scrollHeight;
    }
  } catch (e) { /* service worker still starting — retry on next poll */ }
}

async function refresh() {
  const res = await chrome.runtime.sendMessage({ target: 'background', type: 'capture:status' });
  if (!res) return;
  setBackendStatus(res.backendState, res.backendInfo);
  refreshLogs();
  if (res.isCapturing) {
    els.toggle.textContent = 'Stop';
    els.toggle.classList.add('stop');
    switch (res.wsState) {
      case 'connected':  setStatus('Live', 'live'); break;
      case 'connecting': setStatus('Connecting…', 'idle'); break;
      case 'error':
      case 'closed':     setStatus('Backend offline — start server', 'error'); break;
      default:           setStatus('Capturing (no backend)', 'error');
    }
  } else {
    els.toggle.textContent = 'Start';
    els.toggle.classList.remove('stop');
    setStatus('Idle', 'idle');
  }
}

// Poll while popup is open so status reflects WS state changes in real time.
setInterval(refresh, 1000);

async function onToggle() {
  // Guard against double-clicks firing two capture:start/stop messages while
  // an async round-trip is in flight.
  els.toggle.disabled = true;
  try {
    const settings = await saveSettings();
    const status = await chrome.runtime.sendMessage({ target: 'background', type: 'capture:status' });
    if (status && status.isCapturing) {
      await chrome.runtime.sendMessage({ target: 'background', type: 'capture:stop' });
    } else {
      const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tabs.length) { setStatus('No active tab', 'error'); return; }
      const res = await chrome.runtime.sendMessage({
        target: 'background',
        type: 'capture:start',
        tabId: tabs[0].id,
        settings
      });
      if (res && !res.ok) setStatus(res.error || 'Failed to start', 'error');
    }
    await refresh();
  } finally {
    els.toggle.disabled = false;
  }
}

els.fontSize.addEventListener('input', () => {
  els.fontSizeVal.textContent = els.fontSize.value;
});
['sourceLang','targetLang','fontSize','position','bilingual','backendUrl','device','translator','task'].forEach(k => {
  els[k].addEventListener('change', saveSettings);
});
els.toggle.addEventListener('click', onToggle);

loadSettings().then(refresh);
