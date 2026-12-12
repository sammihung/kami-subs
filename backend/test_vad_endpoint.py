"""Unit tests for VadEndpointer (backend/vad_endpoint.py) — utterance
segmentation semantics, converted from the legacy standalone script to pytest.

No ASR/LLM needed — runs in well under a minute (VAD models are tiny).
Backend matrix: silero63, bundled, firered; a backend whose deps/weights are
missing is SKIPPED, not failed.

Coverage map
------------
 1. Backend matrix: core segmentation checks (>= 2 utterances, length bounds,
    edge-energy = cuts at pauses not mid-word, trailing_silence, re-arm after
    pause, 20 s buffer cap, no emission during silence flood) x every backend.
 2. F3 regression: a VAD-CLOSED utterance (end < buffer length) is emitted in
    the SAME feed call — the old code re-waited min_silence after the VAD had
    already closed the segment, adding ~350-500 ms of dead latency per line.
 3. trailing_silence fires EXACTLY once per pause and re-arms after new speech.
 4. failures counter (review F5): a raising backend increments it and returns
    no events; a subsequent success resets it to 0.
 5. has_ongoing() / ongoing_pcm() lifecycle: open during speech, empty after
    the utterance closes.
 6. reset() clears all state; feed(None)/empty are safe no-ops.
 7. Unknown backend -> ValueError (fail fast, not mid-stream).
 8. firered without weights -> RuntimeError carrying the download hint
    (module dir monkeypatched to a nonexistent path).

Config-knob coverage (old section 9) now lives in test_config.py; the WS
protocol / chunkSeconds negotiation / ASR+translation pipeline are covered by
test_server_protocol.py, test_chunk_handling.py, test_transcription.py and
test_translation.py. Live end-to-end against a real server remains
backend/vad_e2e_client.py + test_launcher.py (integration).
"""
import os

import numpy as np
import pytest

import vad_endpoint
from vad_endpoint import VadEndpointer
from conftest import HERE, SR

SILENCE = np.zeros(SR, dtype=np.int16)


def fresh(backend=None):
    return VadEndpointer(SR, min_silence_ms=500, max_utterance_s=4.0,
                         backend=backend)


def rms(x):
    if len(x) == 0:
        return 0.0
    return float(np.sqrt(np.mean((x.astype(np.float32) / 32768.0) ** 2)))


def feed_chunks(ep, pcm, chunk=SR):
    """Feed pcm in 1 s chunks; return the concatenated events."""
    events = []
    for i in range(0, max(len(pcm), 1), chunk):
        events.extend(ep.feed(pcm[i:i + chunk]))
    return events


def split(events):
    utts = [e["pcm"] for e in events if e["type"] == "utterance"]
    pauses = sum(1 for e in events if e["type"] == "trailing_silence")
    return utts, pauses


def assert_edges_quiet(pcm, tag):
    """Edges (pad zone) must be quieter than the middle (speech zone) —
    proves the cut happened at a pause, not mid-word."""
    n = len(pcm)
    edge = max(1, int(0.08 * SR))
    lo, hi = n // 4, (3 * n) // 4
    if hi <= lo:
        return  # tiny utterance, skip
    r_edge = max(rms(pcm[:edge]), rms(pcm[-edge:]))
    r_mid = rms(pcm[lo:hi])
    assert r_edge < r_mid, (
        f"{tag}: edge_rms={r_edge:.4f} >= mid_rms={r_mid:.4f} — "
        f"utterance looks cut mid-word")


# ---------------------------------------------------------------- section 1
@pytest.mark.parametrize("backend", ["silero63", "bundled", "firered"])
def test_backend_matrix(backend, audio):
    try:
        ep = fresh(backend)
    except RuntimeError as e:
        pytest.skip(f"{backend} deps/weights missing: {e}")

    utts, pauses = split(feed_chunks(ep, audio))
    assert len(utts) >= 2, f"only {len(utts)} utterance(s) detected"

    for j, u in enumerate(utts):
        d = len(u) / SR
        assert 0.2 <= d <= 4.0 + 0.3 + 0.05, f"utt#{j} duration {d:.2f}s out of bounds"
        assert_edges_quiet(u, f"{backend} utt#{j}")

    # The stream continues in production (the mic keeps sending), so feed one
    # more silence chunk: a backend whose last segment ends within min_silence
    # of the buffer end (firered: 0.15 s on this wav) can only fire
    # trailing_silence on the following chunk.
    pauses += sum(1 for e in ep.feed(SILENCE) if e["type"] == "trailing_silence")
    assert pauses >= 1, "trailing_silence never fired"

    # Re-arm: new speech after the pause must start a fresh utterance.
    before = len(utts)
    feed_chunks(ep, audio[: 2 * SR])
    utts2, _ = split(ep.feed(SILENCE))  # silence closes the utterance
    assert len(utts2) > 0 or len(utts) > before, \
        f"speech after pause did not re-arm ({before} -> {before + len(utts2)})"

    # Buffer cap + no emission during a silence flood (committed watermark).
    flood_utt = 0
    flood = np.zeros(30 * SR, dtype=np.int16)
    for i in range(0, len(flood), SR):
        u, _ = split(ep.feed(flood[i:i + SR]))
        flood_utt += len(u)
    assert flood_utt == 0, f"{flood_utt} utterance(s) re-emitted during silence flood"
    assert len(ep.buf) <= int(20.0 * SR) + SR, \
        f"buffer unbounded after flood: {len(ep.buf)/SR:.1f}s"


# ---------------------------------------------------------------- section 2
def test_f3_immediate_close(audio):
    """A VAD-closed utterance (end < buffer end) must be emitted in the SAME
    feed — even when trailing silence after the segment end is < min_silence.
    Regression for review F3 (old code re-waited, adding ~350-500 ms/line)."""
    ep = fresh()
    speech = audio[: 2 * SR]            # continuous speech, no internal pause
    utts_open, _ = split(feed_chunks(ep, speech))  # segment stays OPEN
    # 0.6 s of silence: >= 500 ms so the VAD CLOSES the segment (end < n),
    # but n - end ~= 0.45 s < min_silence_samples — the old re-wait would NOT
    # emit here.
    utts_close, _ = split(ep.feed(np.zeros(int(0.6 * SR), dtype=np.int16)))
    assert len(utts_open) == 0, "open segment emitted before the VAD closed it"
    assert len(utts_close) == 1, "VAD-closed segment not emitted in same feed"


# ---------------------------------------------------------------- section 3
def test_trailing_silence_once_per_pause(audio):
    ep = fresh()
    speech = audio[: 2 * SR]
    _, p1 = split(feed_chunks(ep, speech))           # no pause yet
    _, p2 = split(ep.feed(SILENCE))                  # silence #1: closes + fires
    _, p3 = split(ep.feed(SILENCE))                  # silence #2: must NOT refire
    _, p4 = split(ep.feed(SILENCE))                  # silence #3: still once
    assert (p1, p2, p3, p4) == (0, 1, 0, 0), \
        f"trailing_silence counts {p1}/{p2}/{p3}/{p4}, want 0/1/0/0"

    # Re-arm: new speech resets the pause signal, the NEXT pause fires again.
    feed_chunks(ep, speech)
    _, p5 = split(ep.feed(SILENCE))
    assert p5 == 1, f"not re-armed after new speech (fired {p5}, want 1)"


# ---------------------------------------------------------------- section 4
def test_failures_counter(audio):
    """A raising backend: feed() returns no events, failures increments;
    a subsequent success resets failures to 0 (review F5)."""
    def boom(_audio):
        raise RuntimeError("simulated VAD failure")

    ep = fresh()
    feed_chunks(ep, audio[: 2 * SR])
    orig = ep._segments
    ep._segments = boom
    ev1 = ep.feed(SILENCE)
    ev2 = ep.feed(SILENCE)
    ep._segments = orig
    ep.feed(SILENCE)  # recovery
    assert ev1 == [] and ev2 == [], "raising backend must emit no events"
    assert ep.failures == 0, f"failures not reset after recovery: {ep.failures}"

    ep2 = fresh()
    ep2._segments = boom
    ep2.feed(SILENCE)
    assert ep2.failures == 1
    ep2.feed(SILENCE)
    assert ep2.failures == 2


# ---------------------------------------------------------------- section 5
def test_ongoing_lifecycle(audio):
    ep = fresh()
    speech = audio[: 2 * SR]
    feed_chunks(ep, speech[:SR])          # 1 s of speech -> open segment
    ongoing_1 = ep.has_ongoing() and len(ep.ongoing_pcm())
    ep.feed(speech[SR:])                  # 2 s total -> still open
    ongoing_2 = ep.has_ongoing() and len(ep.ongoing_pcm())
    ep.feed(np.zeros(int(0.6 * SR), dtype=np.int16))  # closes the utterance
    assert ongoing_1 and 0.7 * SR < ongoing_1 < 1.4 * SR, \
        f"after 1s speech ongoing={ongoing_1}"
    assert ongoing_2 and 1.7 * SR < ongoing_2 < 2.4 * SR, \
        f"after 2s speech ongoing={ongoing_2}"
    assert not ep.has_ongoing(), "utterance still open after trailing silence"
    assert len(ep.ongoing_pcm()) == 0


# ---------------------------------------------------------------- section 6
def test_reset_and_noops(audio):
    ep = fresh()
    feed_chunks(ep, audio[: 3 * SR])
    ep.feed(np.zeros(int(0.6 * SR), dtype=np.int16))
    ep.reset()
    assert len(ep.buf) == 0 and ep.committed == 0
    assert not ep.has_ongoing() and len(ep.ongoing_pcm()) == 0

    # feed(None) / empty pcm are safe no-ops
    assert ep.feed(None) == []
    assert ep.feed(np.zeros(0, dtype=np.int16)) == []

    # state is genuinely clean: a fresh utterance is detected after reset
    ep.feed(np.zeros(int(0.6 * SR), dtype=np.int16))  # warm past the 0.25 s gate
    utts, _ = split(feed_chunks(ep, audio[: 2 * SR]))
    utts, _ = split(ep.feed(np.zeros(int(0.6 * SR), dtype=np.int16)))
    assert len(utts) >= 1, "detection broken after reset()"


# ---------------------------------------------------------------- section 7
def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="bogus"):
        VadEndpointer(SR, backend="bogus")


# ---------------------------------------------------------------- section 8
def test_firered_missing_weights(monkeypatch):
    """firered backend without weights -> RuntimeError with the download hint."""
    monkeypatch.setattr(vad_endpoint, "_firered_model_dir",
                        lambda: os.path.join(HERE, "no_such_weights_dir"))
    with pytest.raises(RuntimeError) as excinfo:
        VadEndpointer(SR, backend="firered")
    msg = str(excinfo.value)
    if "pip install" in msg:
        pytest.skip(f"fireredvad package not installed: {msg[:120]}")
    assert "snapshot_download" in msg or "weights" in msg.lower(), \
        f"error lacks download hint: {msg[:200]}"


def test_committed_watermark_tolerates_reinference_jitter(audio):
    """Regression (2026-12-13): the 20 s buffer-cap trim shifts the VAD
    analysis-window alignment, so re-inferring the SAME audio returns segment
    ends jittered by a few ms. Without the _emit_tol slack the jittered tail
    of the last committed segment landed above `committed` and was re-emitted
    (duplicate subtitle fragments mid-session). Deterministic version of the
    silence-flood guard: jitter the re-detected ends by +90 ms (< the 100 ms
    tolerance) and assert nothing is re-emitted."""
    ep = fresh()
    feed_chunks(ep, audio[: 2 * SR])
    ep.feed(np.zeros(int(0.6 * SR), dtype=np.int16))   # closes + emits
    assert ep.committed > 0
    orig = ep._segments
    jitter = int(0.09 * SR)
    try:
        ep._segments = lambda a: [(s, min(e + jitter, len(a)))
                                  for s, e in orig(a)]
        evs = ep.feed(np.zeros(SR, dtype=np.int16))
    finally:
        ep._segments = orig
    assert not any(e["type"] == "utterance" for e in evs), \
        f"jittered committed segment re-emitted: {evs}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))