"""VAD-driven utterance endpointing for live subtitles (Option A).

Problem
-------
The legacy pipeline transcribes each *fixed-clock* chunk (every CHUNK_SECONDS)
independently. A chunk boundary that lands mid-word makes the ASR engine emit a
half-phoneme fragment, which then pollutes the sentence buffer and the
translation. Fixed-clock chunking is the lowest-quality segmentation strategy —
the industry standard (ufal/whisper_streaming, WhisperPipe, Realtime-STT
surveys) is to segment on *silence*, not on a timer.

What this module does
---------------------
Buffers incoming PCM and runs a VAD to emit **complete utterances**: speech
segments that ended at a natural pause (>= ``min_silence_ms`` of trailing
silence) or hit a hard ``max_utterance_s`` cap. The VAD splits an over-long
utterance at its last internal pause, so even continuous monologue gets cut at
the least-bad spot rather than mid-phoneme.

Pluggable backends (``KAMI_VAD_BACKEND``, resolved at construction time)
------------------------------------------------------------------------
  silero63 (default) — silero-vad 6.3 ONNX (MIT). Improved short-pause
      detection and end-of-speech latency vs the version bundled with
      faster-whisper; float32 input; A/B-verified (backend/vad_ab.py,
      2026-12-13) equivalent clean-speech segmentation (4/4 utterances,
      boundaries within ~100 ms) and 4/4 recall under a -6 dB synthetic music
      bed with zero false triggers.
  firered — FireRedVAD 0.6M DFSMN (Apache 2.0). Fastest here (~4.0 vs ~5.7
      ms/audio-s) and the vendor claims the best music/speech discrimination
      (FAR 2.69% vs Silero 9.41% on FLEURS-VAD-102 — vendor-reported; the
      synthetic BGM here cannot reproduce that gap). Two gotchas, both handled
      by the adapter: kaldifeat expects int16-RANGE samples (float32 [-1,1]
      input yields ~0 probabilities SILENTLY), and their post-processor may
      log "Unexpected short speech segment" — harmless. Weights must be
      downloaded once (see README / _check_backend_deps error message).
  bundled — the older Silero VAD that ships inside faster-whisper (escape
      hatch / comparison; VadOptions API).

It is intentionally engine-agnostic: it only decides *when* and *with which
PCM* to transcribe. The caller (server.py) feeds the resulting utterance PCM to
whatever ASR engine is configured (faster-whisper or Cohere) and reuses the
existing sentence-buffer / translation / overlay pipeline untouched.

Units
-----
Every backend adapter normalizes to ``[(start_sample, end_sample), ...]`` —
sample indices into the float32 audio array passed to ``feed``. All coordinate
math in this module is in samples. (faster-whisper and silero-vad 6.3 both
return 'start'/'end' in samples; FireRedVAD returns seconds, converted here.)
"""
from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

import numpy as np

from config import VAD_BACKEND

log = logging.getLogger("kami-subs.vad")

_silero63_model = None  # lazy singleton (ONNX session, shared across instances)


class VadEndpointer:
    """Incremental VAD utterance detector over a rolling PCM buffer.

    Usage::

        ep = VadEndpointer(sample_rate=16000)
        for chunk_pcm in stream:                 # int16 mono, any length
            for ev in ep.feed(chunk_pcm):
                if ev["type"] == "utterance":
                    text = transcribe(ev["pcm"])   # complete phrase
                elif ev["type"] == "trailing_silence":
                    finalize_current_line()        # a pause ended the thought

    ``feed`` appends audio and returns a (possibly empty) list of events:
      * ``{"type": "utterance", "pcm": np.ndarray[int16]}`` — a complete
        utterance ready to transcribe. Emitted at most once per utterance.
      * ``{"type": "trailing_silence"}`` — speech stopped and at least
        ``min_silence_ms`` of silence followed; the caller should finalize the
        current display line. Fired once per pause.

    ``has_ongoing()`` / ``ongoing_pcm()`` expose the currently-open utterance so
    a caller can render a growing provisional preview during continuous speech
    (not wired into the MVP; available for a follow-up).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        min_silence_ms: int = 500,
        max_utterance_s: float = 4.0,
        min_speech_ms: int = 150,
        pad_ms: int = 150,
        max_buffer_s: float = 20.0,
        backend: Optional[str] = None,
    ) -> None:
        self.sr = int(sample_rate)
        self.backend = (backend or VAD_BACKEND or "silero63").strip().lower()
        if self.backend not in ("silero63", "firered", "bundled"):
            raise ValueError(
                f"unknown KAMI_VAD_BACKEND {self.backend!r} "
                "(want silero63 | firered | bundled)")
        self._check_backend_deps()

        # Backend parameters — each adapter translates these to its own API.
        self._min_silence_ms = int(min_silence_ms)
        self._max_utterance_s = float(max_utterance_s)
        self._min_speech_ms = int(min_speech_ms)
        self._pad_ms = int(pad_ms)

        self.min_silence_samples = max(1, int(min_silence_ms / 1000 * self.sr))
        self.pad = int(pad_ms / 1000 * self.sr)
        self.max_buf = int(max_buffer_s * self.sr)
        # Re-inference jitter slack for the committed watermark — see feed().
        # Capped at half of min_silence so the slack can never reach into a
        # real speech gap: a new utterance always starts >= min_silence after
        # the previous segment ends, so it stays outside the tolerance even
        # when KAMI_MIN_SILENCE_MS is lowered.
        self._emit_tol = min(int(0.1 * self.sr), self.min_silence_samples // 2)

        self.buf = np.zeros(0, dtype=np.int16)   # rolling buffer (buffer-local coords)
        self.committed = 0                        # samples at front already emitted
        self._pause_signaled = False              # trailing_silence fired for this gap
        self._open_end = -1                       # end sample of the open utterance, -1 if none
        self.failures = 0                         # consecutive backend failures (review F5)
        self._firered_model = None                # lazy, per-instance (firered only)

        if self.backend == "silero63":
            self._s63_kwargs = dict(
                threshold=0.5,
                min_speech_duration_ms=self._min_speech_ms,
                max_speech_duration_s=self._max_utterance_s,
                min_silence_duration_ms=self._min_silence_ms,
                speech_pad_ms=self._pad_ms,
            )
        log.info("VAD backend: %s", self.backend)

    def _check_backend_deps(self) -> None:
        """Fail fast at session start with an actionable message instead of
        dying silently mid-stream when a backend's deps/weights are missing."""
        try:
            if self.backend == "silero63":
                import torch  # noqa: F401
                from silero_vad import load_silero_vad  # noqa: F401
            elif self.backend == "firered":
                import fireredvad  # noqa: F401
                if not os.path.isdir(_firered_model_dir()):
                    raise RuntimeError(
                        "FireRedVAD weights missing. From backend/ run:\n"
                        "  .venv/Scripts/python.exe -c \"from huggingface_hub import "
                        "snapshot_download; snapshot_download('FireRedTeam/FireRedVAD', "
                        "allow_patterns=['VAD/*'], local_dir='pretrained_models/FireRedVAD')\"")
        except ImportError as e:
            hint = {
                "silero63": "uv pip install \"silero-vad[onnx-cpu]\"",
                "firered": "uv pip install fireredvad",
            }[self.backend]
            raise RuntimeError(
                f"KAMI_VAD_BACKEND={self.backend} requires: {hint} (got: {e})") from e

    # ----- backend adapters: all return [(start_sample, end_sample), ...] ----
    def _segments(self, audio_f32: np.ndarray) -> List[Tuple[int, int]]:
        if self.backend == "silero63":
            return self._segments_silero63(audio_f32)
        if self.backend == "firered":
            return self._segments_firered(audio_f32)
        return self._segments_bundled(audio_f32)

    def _segments_silero63(self, audio_f32: np.ndarray) -> List[Tuple[int, int]]:
        global _silero63_model
        if _silero63_model is None:
            from silero_vad import load_silero_vad
            _silero63_model = load_silero_vad()
            log.info("silero-vad 6.3 model loaded (ONNX, CPU)")
        import torch
        from silero_vad import get_speech_timestamps
        segs = get_speech_timestamps(
            torch.from_numpy(audio_f32), _silero63_model,
            sampling_rate=self.sr, **self._s63_kwargs)
        return [(int(d["start"]), int(d["end"])) for d in segs]

    def _segments_firered(self, audio_f32: np.ndarray) -> List[Tuple[int, int]]:
        if self._firered_model is None:
            from fireredvad import FireRedVad, FireRedVadConfig
            # Frame = 10 ms (kaldifeat frame_shift=10) — map endpointer params.
            cfg = FireRedVadConfig(
                use_gpu=False, smooth_window_size=5, speech_threshold=0.4,
                min_speech_frame=max(1, self._min_speech_ms // 10),
                max_speech_frame=max(1, int(self._max_utterance_s * 100)),
                min_silence_frame=max(1, self._min_silence_ms // 10),
                merge_silence_frame=0, extend_speech_frame=0,
                chunk_max_frame=30000,
            )
            self._firered_model = FireRedVad.from_pretrained(
                _firered_model_dir(), cfg)
            log.info("FireRedVAD model loaded (CPU)")
        # GOTCHA: kaldifeat expects int16-RANGE samples; float32 [-1,1] input
        # yields ~0 probabilities SILENTLY (verified in vad_ab.py). Scale first.
        res, _ = self._firered_model.detect((audio_f32 * 32767).astype(np.int16))
        return [(int(a * self.sr), int(b * self.sr))
                for a, b in res["timestamps"]]

    def _segments_bundled(self, audio_f32: np.ndarray) -> List[Tuple[int, int]]:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        opts = VadOptions(
            min_silence_duration_ms=self._min_silence_ms,
            max_speech_duration_s=self._max_utterance_s,
            min_speech_duration_ms=self._min_speech_ms,
            speech_pad_ms=self._pad_ms,
        )
        segs = get_speech_timestamps(audio_f32, opts, sampling_rate=self.sr)
        return [(int(s["start"]), int(s["end"])) for s in segs]

    # ----- public API -------------------------------------------------------
    def feed(self, pcm: Optional[np.ndarray]) -> List[dict]:
        """Append ``pcm`` (int16 mono) and return any endpointing events."""
        if pcm is not None and len(pcm):
            self.buf = np.concatenate([self.buf, np.asarray(pcm, dtype=np.int16)])

        # Cap the buffer so a long pause / stalled client can't grow it forever.
        #
        # Cost note (review F1 + benches 2026-12-13, this machine): full-buffer
        # re-inference costs ~1.1 ms/audio-s (bundled), ~5.7 (silero63), ~4.0
        # (firered) — the 20 s steady-state cap is ~23 / 114 / 80 ms per 1 s
        # feed, all linear in buffer length and far below the 1 s feed budget.
        # Trimming was measured and rejected as unnecessary complexity: the
        # constant is tiny for every backend.
        if len(self.buf) > self.max_buf:
            drop = len(self.buf) - self.max_buf
            self.buf = self.buf[drop:]
            self.committed = max(0, self.committed - drop)
            self._open_end = (self._open_end - drop) if self._open_end >= 0 else -1

        events: List[dict] = []
        n = len(self.buf)
        if n < self.sr // 4:          # < 0.25 s — too short to decide anything
            return events

        audio = self.buf.astype(np.float32) / 32768.0
        try:
            segs = self._segments(audio)
            self.failures = 0
        except Exception as e:        # never let a VAD hiccup kill the session
            self.failures += 1
            log.warning("VAD (%s) failed (%d consecutive): %s",
                        self.backend, self.failures, e)
            return events

        self._open_end = -1
        emitted = False
        for i, (s, e) in enumerate(segs):
            # Already emitted on a previous feed. The + slack matters:
            # a buffer-cap trim shifts the analysis-window alignment, so
            # re-inferring the SAME audio returns segment boundaries jittered
            # by a few ms (measured ~5 ms; the 32 ms VAD window bounds it).
            # Without the slack, the jittered tail of the last committed
            # segment lands above `committed` and is re-emitted — duplicate
            # subtitle fragments after the buffer cap kicks in (~20 s into a
            # session). 100 ms >> worst-case jitter, << min_silence gap.
            if e <= self.committed + self._emit_tol:
                continue
            is_last = (i == len(segs) - 1)
            if is_last:
                # A VAD flushes a still-open final segment at end == buffer
                # length, but a segment the VAD has already closed (>= min_silence
                # of silence after it) reports end < n. Emit VAD-closed segments
                # immediately: re-waiting another min_silence here double-counts
                # the pause and adds ~350-500 ms of dead latency to every line
                # change (review F3).
                if e < n:
                    closed = True
                else:
                    closed = False
                    self._open_end = e
            else:
                # Any non-final segment is necessarily closed (a later segment
                # started after it, i.e. a silence gap >= min_silence exists).
                closed = True
            if closed:
                s = max(s, self.committed)  # never re-send committed samples
                events.append({"type": "utterance", "pcm": self.buf[s:e].copy()})
                self.committed = e
                emitted = True

        if emitted:
            self._pause_signaled = False

        # Pause detection: no open speech, but committed speech is now followed
        # by >= min_silence of silence -> the current line should finalize.
        if (
            self._open_end < 0
            and self.committed > 0
            and (n - self.committed) >= self.min_silence_samples
            and not self._pause_signaled
        ):
            events.append({"type": "trailing_silence"})
            self._pause_signaled = True

        return events

    def has_ongoing(self) -> bool:
        """True if an utterance is currently in progress (not yet closed)."""
        return self._open_end > self.committed

    def ongoing_pcm(self) -> np.ndarray:
        """PCM of the open utterance so far (for a provisional preview)."""
        if self._open_end <= self.committed:
            return np.zeros(0, dtype=np.int16)
        return self.buf[self.committed:self._open_end].copy()

    def reset(self) -> None:
        """Drop all buffered audio (e.g. on client reconnect / config change)."""
        self.buf = np.zeros(0, dtype=np.int16)
        self.committed = 0
        self._pause_signaled = False
        self._open_end = -1


def _firered_model_dir() -> str:
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "pretrained_models", "FireRedVAD", "VAD")