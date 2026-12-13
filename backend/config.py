"""Runtime config for Kami Subs backend. Override via env vars."""
import os

# faster-whisper model: tiny | base | small | medium | large-v3 | large-v3-turbo
# Default is "large-v3-turbo": large-v3 with the decoder pruned 32->4 layers,
# ~8x faster than large-v3 at near-large-v3 accuracy, and it keeps every
# language (unlike distil-whisper / Parakeet, which drop Arabic). On GPU it's
# also faster than "small" while transcribing much better — pure win for the
# live-captioning case. CPU users should drop to "small" or "base" in the popup.
MODEL_SIZE = os.getenv("KAMI_MODEL", "large-v3-turbo")

# "cpu" | "cuda" | "auto"
# Default "auto": the server tries CUDA first and falls back to CPU on its own
# (get_model handles the failure gracefully now, and the DLL preloader above
# makes cuBLAS/cuDNN discoverable), so a GPU is used whenever one is available
# without risking a hard crash on CPU-only machines. Force with KAMI_DEVICE=cpu.
DEVICE = os.getenv("KAMI_DEVICE", "auto")

# "int8" (CPU), "float16" (GPU), "int8_float16" (GPU low VRAM), "float32"
COMPUTE_TYPE = os.getenv("KAMI_COMPUTE", "int8")

# Translation backend:
#   "google" — deep-translator via web, zero setup, decent quality, rate-limited
#   "nllb"   — Meta NLLB-200 running locally (offline, no rate limit, stronger
#              Arabic). Needs one-time `pip install transformers torch sentencepiece`
#              and a ~2.5GB model download on first use. Falls back to google if
#              those aren't present, so it's safe to select either way.
#   "llm"    — local OpenAI-compatible LLM server (e.g. the Strata engine
#              serving Qwen4-35B on :8080). Best spoken-language quality, but
#              that server is typically --parallel 1, so _translate_llm has a
#              short timeout + circuit breaker and translate() auto-falls back
#              to "nllb" whenever the LLM is busy or unreachable.
#   "none"   — pass the transcript through untranslated
# Default is "nllb": local, offline, no per-sentence network hop, stronger
# Arabic. It auto-falls-back to "google" if the deps/model aren't present yet,
# so this default is safe even before the one-time NLLB setup completes.
TRANSLATOR = os.getenv("KAMI_TRANSLATOR", "nllb")

# HuggingFace id for the NLLB model used when TRANSLATOR=nllb. The distilled
# 600M variant is the sweet spot for live use; bump to
# "facebook/nllb-200-distilled-1.3B" for better quality at higher latency/VRAM.
# --- transcription engine -----------------------------------------------------
# "whisper" = faster-whisper (CTranslate2). Its weights were deleted from this
#             machine on 2026-12-12; picking it re-downloads ~1.6 GB on first use.
# "cohere"  = Cohere Transcribe 2 Nano (450M, Apache 2.0): 14 languages incl.
#             en/ja/zh/ar, word-level timestamps, near-zero silence hallucination.
#             Needs transformers>=5.27 (venv has 5.27.1); GPU torch required for
#             real-time (CPU works but lags).
ENGINE = os.getenv("KAMI_ENGINE", "cohere")
COHERE_MODEL = os.getenv("KAMI_COHERE_MODEL", "CohereLabs/cohere-transcribe-2.0-nano")
# "clean" drops fillers/repetitions (subtitle-friendly); "verbatim" keeps them.
COHERE_MODE = os.getenv("KAMI_COHERE_MODE", "clean")

NLLB_MODEL = os.getenv("KAMI_NLLB_MODEL", "facebook/nllb-200-distilled-600M")

# --- LLM translation (TRANSLATOR="llm") --------------------------------------
# Any OpenAI-compatible /v1/chat/completions endpoint. Defaults point at the
# Strata engine already running Qwen4-35B locally for the agent session, so no
# extra model has to be loaded. The key is a local-only Strata token (same one
# pi uses); override all four via env if your server differs.
LLM_BASE_URL = os.getenv("KAMI_LLM_URL", "http://127.0.0.1:8080/v1")
def llm_key() -> str:
    """LLM key: env override, else read from pi's models.json (single source
    of truth — no secret duplicated in this repo, key rotation is automatic)."""
    k = os.environ.get("KAMI_LLM_KEY")
    if k:
        return k
    try:
        import json, pathlib
        p = pathlib.Path.home() / ".pi" / "agent" / "models.json"
        return json.loads(p.read_text(encoding="utf-8"))["providers"]["strata"]["apiKey"]
    except Exception:
        return ""

LLM_MODEL = os.getenv("KAMI_LLM_MODEL", "qwen4-35b-a3b-ud-q8_k_xl")
# Per-request timeout. Subtitles are latency-sensitive: when the LLM server is
# busy (it serves one request at a time) we give up fast and let NLLB answer.
# Client timeout for one translation request. The local server runs --parallel 1
# and may be busy serving an agent session; queued requests then wait behind
# that generation, so the old 2.5s kept tripping the circuit breaker into NLLB
# fallback. 6s covers an idle prefill+generation with margin while bounding the
# worst-case subtitle stall; server.py's circuit breaker hands over to NLLB
# after repeated timeouts anyway.
LLM_TIMEOUT_S = float(os.getenv("KAMI_LLM_TIMEOUT", "6.0"))

HOST = os.getenv("KAMI_HOST", "127.0.0.1")
PORT = int(os.getenv("KAMI_PORT", "8766"))

# Input audio from the extension is always 16kHz mono PCM Int16.
SAMPLE_RATE = 16000

# VAD trims silence/music before transcription. Enabled by default because
# whisper hallucinates fansub credits on non-speech audio — Silero VAD
# kills that at the source by simply not feeding non-speech to the model.
# Set KAMI_VAD=false to disable if you need to caption noisy/quiet content.
VAD_FILTER = os.getenv("KAMI_VAD", "true").lower() in ("1", "true", "yes")

# --- Sentence-aware translation buffering -----------------------------------
# Whisper transcribes each ~1s chunk independently (condition_on_previous_text
# is off to avoid hallucinations), so translating per-chunk means feeding the
# translator sentence *shards* — the #1 cause of "the translation is off",
# because word order / agreement (especially in Arabic) need the whole clause.
#
# Instead we accumulate raw transcript across chunks and only translate +
# display when the buffer looks like a complete thought: it ends in sentence
# punctuation, a speech pause (silence chunk) ends the utterance, or one of the
# bounds below trips so latency stays capped even mid-monologue.
SENTENCE_MAX_CHUNKS = int(os.getenv("KAMI_SENT_MAX_CHUNKS", "2"))  # ~2s worst case
SENTENCE_MAX_CHARS = int(os.getenv("KAMI_SENT_MAX_CHARS", "160"))

# Consecutive silent chunks (~1s each) after which we drop the last shown
# sentence, so stale text doesn't flash back when speech resumes after a pause.
SILENCE_CLEAR_CHUNKS = int(os.getenv("KAMI_SILENCE_CLEAR_CHUNKS", "3"))

# Max age of a chunk (seconds) before we drop it instead of transcribing.
# Prevents unbounded backlog: if processing slips behind real-time, we
# discard stale chunks so the user always sees what's *currently* playing
# instead of subs from 30 seconds ago.
MAX_CHUNK_LAG_S = float(os.getenv("KAMI_MAX_LAG_S", "3.0"))

# --- VAD utterance endpointing (Option A) ------------------------------------
# "vad"   = segment on Silero VAD speech boundaries: an utterance is
#           transcribed when it ends at a natural pause (>= KAMI_MIN_SILENCE_MS
#           of trailing silence) or hits the KAMI_MAX_UTTERANCE_S cap (Silero
#           splits over-long speech at its last internal pause). Fixes words
#           being cut mid-phoneme by fixed-clock chunking — the industry
#           standard approach (whisper_streaming / WhisperPipe).
# "fixed" = legacy behaviour: transcribe each fixed-clock chunk independently.
#           Safety valve if VAD misbehaves on unusual audio.
ENDPOINT_MODE = os.getenv("KAMI_ENDPOINT_MODE", "vad").lower()

# Trailing silence (ms) that closes an utterance. Lower = snappier line
# changes but risks splitting a pause mid-thought; higher = cleaner but laggier.
# 800 (was 500): a 500ms breath between phrases used to commit a line and
# start a fresh one, so short lines vanished unread. The overlay adds a
# MIN_LINE_MS floor on top; this value reduces mid-thought splits at the
# source. Override with KAMI_MIN_SILENCE_MS if your speech pacing differs.
MIN_SILENCE_MS = int(os.getenv("KAMI_MIN_SILENCE_MS", "800"))

# Hard cap on one utterance (seconds). Continuous monologue longer than this is
# split at the last internal pause, bounding subtitle latency. Trade-off: a cap
# split can land mid-phrase (the two halves commit as separate lines) — raise
# the cap for fewer splits at the cost of longer lines / more latency.
MAX_UTTERANCE_S = float(os.getenv("KAMI_MAX_UTTERANCE_S", "4.0"))

# Review F8: an unknown mode value would silently behave as "fixed" — say so.
if ENDPOINT_MODE not in ("vad", "fixed"):
    import logging as _logging
    _logging.getLogger("kami-subs.config").warning(
        "unknown KAMI_ENDPOINT_MODE=%r — falling back to 'fixed'", ENDPOINT_MODE)
    ENDPOINT_MODE = "fixed"

# Which VAD implementation segments utterances (ENDPOINT_MODE="vad" only).
# A/B measured 2026-12-13 (backend/vad_ab.py): equivalent clean-speech
# segmentation (4/4 utterances, boundaries within ~100 ms); silero63 slightly
# cleaner under a -6 dB synthetic music bed; firered ~30% faster with the
# vendor claiming better REAL-music discrimination (FAR 2.69% vs 9.41% — not
# reproducible with synthetic BGM; a real-stream test is the final arbiter).
#   silero63 = silero-vad 6.3 ONNX, MIT (default — float32 input, safest)
#   firered  = FireRedVAD 0.6M, Apache 2.0 (try for BGM-heavy streams; needs
#              a one-time weights download — see README "VAD backends")
#   bundled  = faster-whisper's older Silero (escape hatch / comparison)
VAD_BACKEND = os.getenv("KAMI_VAD_BACKEND", "silero63").lower()
if VAD_BACKEND not in ("silero63", "firered", "bundled"):
    import logging as _logging
    _logging.getLogger("kami-subs.config").warning(
        "unknown KAMI_VAD_BACKEND=%r — falling back to 'silero63'", VAD_BACKEND)
    VAD_BACKEND = "silero63"
