# Kami Subs ✨

> Live AI-generated subtitles, overlaid on any browser video, translated into any language — running locally on your machine.

Captures the audio of whatever's playing in your browser tab, transcribes it with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), translates the output, and overlays it on the video. No cloud, no API keys, no per-minute fees. Works on anything that isn't DRM-protected — YouTube, Twitch, podcasts, lectures, vimeo embeds, news streams.

![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)
![Platform](https://img.shields.io/badge/platform-Windows-lightgrey.svg)
![Manifest](https://img.shields.io/badge/Chrome-MV3-orange.svg)

---

## Why this exists

Chrome's built-in Live Caption is English-only and doesn't translate. Whisper desktop apps work on files, not live audio. Most "translate any video" tools are paid SaaS that don't work on private content. There's no good free option for "live subs, your language, any video, running on your own GPU."

This is that.

---

## How it works

```
┌────────────────────────┐    PCM 16k mono      ┌──────────────────────────┐
│ Chrome extension       │ ──── WebSocket ────▶ │ Python backend           │
│  • tabCapture audio    │                      │  • faster-whisper        │
│  • chunk + resample    │                      │  • translate → target    │
│  • overlay subtitles   │ ◀── JSON transcripts │  • FastAPI WS @ :8766    │
└────────────────────────┘                      └──────────────────────────┘
        ▲                                                  ▲
        │  click Start                       launches via  │
        └─────────────  Native Messaging ──────────────────┘
```

The backend stays on your machine. The extension talks to it over `ws://127.0.0.1:8766/ws`. The Native Messaging host lets the extension itself spawn the backend when you click Start, so you don't have to run a separate terminal.

---

## Requirements

- **OS:** Windows 10/11 (Linux/macOS support hasn't been written — see [Contributing](#contributing))
- **Chrome or Edge** (Chromium ≥ 116)
- **Python 3.10+** on PATH
- **GPU strongly recommended** for real-time performance — an NVIDIA card with CUDA 12 + cuDNN 9 gets you sub-second latency. CPU works but introduces 3-5s delay (use the `small` or `base` model on CPU; `large-v3-turbo` is GPU-realistic).
- ~1.6 GB disk for the default `large-v3-turbo` model (downloaded on first run). Smaller models from ~75 MB (`tiny`) up.

---

## Install

Clone the repo, then:

### 1. Backend dependencies (one-time)

```powershell
cd kami-subs\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

First Whisper run downloads model weights into your local cache.

### 2. Load the extension

1. Open `chrome://extensions`
2. Toggle **Developer mode** (top right)
3. Click **Load unpacked**
4. Pick the `extension/` folder of this repo
5. Pin the **Kami Subs** action button to your toolbar

The extension ID is pinned to `cbahglicegngghebkgnegbbgbpfdncka` via the manifest `key`, so it stays stable across reloads.

### 3. Register the Native Messaging host (one-time)

This lets the extension auto-start the backend when you click Start.

```powershell
powershell -ExecutionPolicy Bypass -File extension\native\install.ps1
```

That writes `extension\native\com.kamisubs.host.json` and registers it under `HKCU\Software\Google\Chrome\NativeMessagingHosts\com.kamisubs.host` (plus the Edge equivalent). No admin needed — current-user registry only.

To remove, run `uninstall.ps1` from the same folder.

---

## Use

1. Open a tab with a video
2. Click the **Kami Subs** icon → pick model + device → **Start**
3. Backend boots in the background, popup shows `Backend: up (pid …)`
4. Subtitles appear over the video within a chunk or two
5. Hit **Stop** when done — backend is killed automatically

**Skip step 3 (Native Messaging install) if you prefer manual control** — just run `python server.py` in `backend/` yourself. The popup will say `Backend: native host missing` but capture still works.

---

## Settings (popup)

| Field | Default | Notes |
|---|---|---|
| Source language | Auto detect | Set explicitly to skip the ASR's lang detection |
| Target language | Chinese (Traditional) | 15 options; applies on next Start |
| Task | Translate | `Transcribe only` skips the translation stage |
| Translator | LLM local | Strata Qwen4-35B with auto-fallback; `NLLB local` (offline), `Google` (online), `None` |
| Device | Auto | GPU (CUDA) when available; `CPU` works but lags |
| Font size | 28px | Slider 14–56, applies immediately |
| Position | Bottom | Bottom / Top, applies immediately |
| Bilingual | On | Original + translation stacked, applies immediately |
| Backend URL | `ws://127.0.0.1:8766/ws` | Change if running the backend remotely |

Language / task / translator / device / backend URL take effect on the next **Start**;
font, position and bilingual apply immediately.

---

## Env vars (backend)

Set these before running `server.py` manually if you want to override defaults. The Native Messaging launcher reads them from the popup settings, so these only matter if you start the backend yourself.

| Var | Default | Options |
|---|---|---|
| `KAMI_MODEL` | unused | deprecated — Whisper weights were deleted; only read by the dead whisper path, which warns and falls back to Cohere |
| `KAMI_ENGINE` | `cohere` | `cohere` (Cohere Transcribe 2 Nano, the only working engine) |
| `KAMI_DEVICE` | `auto` | `auto`, `cpu`, `cuda` |
| `KAMI_COMPUTE` | `int8` | `int8` (CPU), `float16` (GPU), `int8_float16` (low VRAM GPU) |
| `KAMI_TRANSLATOR` | `nllb` | `llm` (local Strata LLM — the popup default), `nllb` (local NLLB-200), `google` (deep-translator), `none` |
| `KAMI_LLM_URL` | `http://127.0.0.1:8080/v1` | OpenAI-compatible endpoint for the local LLM translator |
| `KAMI_LLM_KEY` | *(none)* | API key for the LLM endpoint, if it needs one |
| `KAMI_LLM_MODEL` | `qwen4-35b-a3b-ud-q8_k_xl` | Model id served at `KAMI_LLM_URL` |
| `KAMI_NLLB_MODEL` | `facebook/nllb-200-distilled-600M` | any NLLB-200 HF id (e.g. `…-1.3B`) |
| `KAMI_SENT_MAX_CHUNKS` | `2` | flush the sentence buffer after N chunks even without punctuation (latency cap) |
| `KAMI_SENT_MAX_CHARS` | `160` | flush the sentence buffer after N characters |
| `KAMI_HOST` | `127.0.0.1` | bind host |
| `KAMI_PORT` | `8766` | bind port |
| `KAMI_VAD` | `true` | Silero VAD pre-filtering (set `false` to disable) |
| `KAMI_ENDPOINT_MODE` | `vad` | `vad` = segment on speech pauses (utterances); `fixed` = legacy fixed-clock chunks |
| `KAMI_VAD_BACKEND` | `silero63` | VAD backend for endpointing: `silero63`, `firered`, `bundled` (see [VAD backends](#vad-backends)) |
| `KAMI_MIN_SILENCE_MS` | `800` | trailing silence that closes an utterance (vad mode); higher = fewer mid-thought line splits |
| `KAMI_MAX_UTTERANCE_S` | `4.0` | hard cap on one utterance (vad mode) |

### VAD backends

Utterance endpointing (`KAMI_ENDPOINT_MODE=vad`) segments the audio stream on
speech boundaries instead of a fixed clock, so words are never cut mid-phoneme.
Three interchangeable backends (`KAMI_VAD_BACKEND`):

| Backend | Package | Notes |
|---|---|---|
| `silero63` (default) | `silero-vad[onnx-cpu]` (MIT) | silero-vad 6.3 ONNX — improved short-pause detection and near-zero end-of-speech latency vs the version bundled with faster-whisper. Float32 input, no extra setup. |
| `firered` | `fireredvad` (Apache 2.0) | ~30% faster; vendor reports the best music/speech discrimination (FAR 2.69% vs Silero 9.41% on FLEURS-VAD-102) — try it for BGM-heavy streams (music, anime, singing). Needs a one-time weights download (see below). |
| `bundled` | faster-whisper (MIT) | the older Silero VAD that ships inside faster-whisper. Escape hatch / comparison. |

FireRedVAD weights (one-time, ~a few MB):

```powershell
cd backend
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('FireRedTeam/FireRedVAD', allow_patterns=['VAD/*'], local_dir='pretrained_models/FireRedVAD')"
```

**Local translation (`KAMI_TRANSLATOR=nllb`, the default):** runs Meta's NLLB-200 on your machine — offline, no rate limits, and noticeably better Arabic than the free Google endpoint. It needs a one-time setup to activate; until then the backend transparently falls back to Google, so nothing breaks on a fresh install. To enable the local path:

```powershell
.\.venv\Scripts\Activate.ps1
pip install transformers torch sentencepiece
```

First run converts the weights to CTranslate2 format (cached in `backend/.nllb_ct2/`, ~2.5 GB download + a minute of conversion). If those packages or the model aren't present, the backend logs a warning and silently falls back to Google — so it's safe to flip on without breaking anything.

---

## Tests

Both suites run offline in seconds — no models, no live server, no Chrome.

**Backend (pytest)** — one-time dev install, then:

```powershell
cd backend
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```

| File | Covers |
|---|---|
| `test_config.py` | every `KAMI_*` env knob, defaults, validation |
| `test_server_protocol.py` | WS layer with a fake session: config handshake, sample-rate guard, binary-first-message handling, error isolation, disconnect |
| `test_chunk_handling.py` | chunk → VAD → ASR → translation pipeline: silence gate, streaming partials, utterance commit, hallucination drop, sentence buffering/render |
| `test_transcription.py` | whisper + Cohere engine call shapes, audio normalization, forced language, segment joining, `looks_like_hallucination()` |
| `test_translation.py` | fallback chain (NLLB → Google → LLM), request payloads, passthrough cases, `ends_sentence()` |
| `test_vad_endpoint.py` | `VadEndpointer` segmentation × 3 VAD backends (silero63 / bundled / firered); a backend with missing deps/weights is **skipped, not failed** |
| `test_launcher.py` | native-messaging integration — skipped unless `KAMI_RUN_INTEGRATION=1` |

`pytest.ini` limits collection to `test_*.py`, so the manual probe scripts
(`llm_test.py`, `gpu_smoke_test.py`, …) are never auto-imported.

**Extension (node:test, zero dependencies)** — needs only Node ≥ 18:

```powershell
cd extension
npm test
```

| File | Covers |
|---|---|
| `test/background.test.mjs` | service-worker wiring: capture start/stop, native-host lifecycle + graceful degradation, backend-log ring, tab removal, transcript forwarding |
| `test/offscreen.test.mjs` | capture pipeline: mono mixdown, 48 kHz→16 kHz resampling, int16 conversion, WS reconnect backoff, `chunkSeconds` renegotiation, error surfacing |

`test/chrome-stub.mjs` provides the fake `chrome.*` / DOM / WebSocket / AudioContext
harness both extension suites share.

---

## Troubleshooting

**`Backend: native host missing — run install.ps1`**
The Native Messaging host isn't registered. Re-run `extension\native\install.ps1`. If you previously installed it, check that the registry key `HKCU\Software\Google\Chrome\NativeMessagingHosts\com.kamisubs.host` points to the right path.

**`cublas64_12.dll not found` or `cudnn64_9.dll not found` when launching with `KAMI_DEVICE=cuda`**
The CUDA DLLs need to be in a directory Python can find. The backend tries to locate them automatically inside `.venv/Lib/site-packages/nvidia/*/bin` (installed as part of `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`). If you installed the GPU stack without those pip packages, install them: `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12`.

**Subtitles are delayed and getting further behind real-time**
The ASR engine is fixed (Cohere Transcribe 2 Nano — the model picker was removed with Whisper), so the levers left are device and translation load: switch Device to `Auto` (GPU when available), or set Task to `Transcribe only` to skip the translation stage. CPU-only runs lag ~3-5s and grow under dense speech.

**Subtitles repeat the last word over and over when the video pauses**
Should be fixed in current version (silence gate). If it returns, check that `backend/server.py` has the `SILENCE_RMS` constant and the `_handle_chunk` helper.

**Nothing happens — no transcripts, no errors**
- Confirm the video is playing audio: the extension passes captured audio through, so you should hear normal sound. Silence means tab capture didn't get the audio stream.
- DRM-protected sites (Netflix, Disney+, Shahid, most paid streamers) return silence via `tabCapture` because Widevine encrypts the audio. Works fine on YouTube, Twitch, free streaming sites, lectures, news.

**`Specified native messaging host not found.`**
The host JSON has `allowed_origins` baked in for extension ID `cbahglicegngghebkgnegbbgbpfdncka`. If you changed the manifest `key` and got a different ID, edit `extension/native/com.kamisubs.host.json` (or the `.template`) to match, then re-run `install.ps1`.

---

## Known limitations

- **Windows only** for the auto-start launcher. The extension + backend work cross-platform, but the Native Messaging install script is PowerShell + Windows registry. Linux/macOS users can run the backend manually.
- **DRM sites are silent** — fundamental tab capture limitation, not solvable from this extension.
- **Google Translate rate-limits** — the free `deep-translator` endpoint will throttle if you burn through a lot of long videos. Argos Translate (fully offline) is on the roadmap.
- **Single tab at a time** — Chrome's tabCapture only allows one active capture per extension instance.
- **ScriptProcessorNode is deprecated** but works reliably in offscreen documents today.

---

## Roadmap

- [x] Offline local translation — NLLB-200 (`KAMI_TRANSLATOR=nllb`)
- [x] Sentence-aware translation buffering (translate whole clauses, not 1s shards)
- [ ] AudioWorklet replacement for ScriptProcessorNode
- [ ] macOS / Linux Native Messaging installer
- [ ] Bilingual mode (original + translation stacked)
- [ ] Per-site overlay position memory
- [ ] Whisper streaming mode (partial transcripts before chunk-end)
- [ ] VAD-aware adaptive chunking instead of fixed 1s — emit on speech pause

---

## File map

```
kami-subs/
├── extension/
│   ├── manifest.json
│   ├── background.js          # MV3 service worker — orchestrates everything
│   ├── offscreen.html         # required host for getUserMedia in MV3
│   ├── offscreen.js           # tab audio capture + chunking + WebSocket client
│   ├── content.js             # subtitle overlay mounted on the active video
│   ├── content.css            # overlay styling (RTL-aware)
│   ├── popup/                 # extension popup UI
│   ├── icons/                 # 16/48/128 PNG — drop your own
│   └── native/                # Native Messaging host (auto-start backend)
│       ├── launcher.bat
│       ├── launcher.py
│       ├── com.kamisubs.host.json.template
│       ├── install.ps1
│       └── uninstall.ps1
└── backend/
    ├── server.py              # FastAPI + WebSocket + whisper + translator
    ├── config.py              # env-driven runtime config
    ├── vad_endpoint.py        # VAD utterance segmentation (silero63 / firered / bundled)
    ├── requirements.txt
    ├── requirements-dev.txt   # pytest — install once to run the test suite
    ├── pytest.ini
    ├── conftest.py            # shared fixtures (16 kHz wav loader, synthetic speech)
    └── test_*.py              # pytest suite — see Tests above
```

(`extension/` also carries `package.json` + `test/` — the node:test suite described above.)

---

## Contributing

PRs welcome, especially:
- Cross-platform installers (macOS / Linux Native Messaging)
- Argos Translate integration for fully-offline mode
- Better resampler than the current linear-interpolation hack
- Streaming partial transcripts

Open an issue first if you're planning anything substantial so we can align.

---

## License

[MIT](./LICENSE) — do what you want, just don't blame me if it breaks. ✨
