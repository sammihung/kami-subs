"""VAD A/B harness: silero-vad 6.3 vs FireRedVAD 0.0.2 on identical audio.

Decision input for the KAMI_VAD_BACKEND choice. Four tests:
  1. clean speech  — segment count + boundary alignment (decisive test)
  2. music-only    — false triggers (FireRedVAD claims FAR 2.69% vs Silero 9.41%)
  3. speech+BGM    — speech recall under a -6 dB synthetic music bed
  4. speed         — ms per audio-second, CPU, median of 3

NOTE: the synthetic BGM (sine chords + noise rhythm) is a first-order proxy for
real music — treat the music results as directional, the clean-speech results as
decisive. A real-stream test remains the final arbiter.
"""
import time

import numpy as np
import soundfile as sf
import torch

SR = 16000
WAV = "test_e2e.wav"
MODEL_DIR = "pretrained_models/FireRedVAD/VAD"


def load_16k(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        n = int(round(len(wav) * SR / sr))
        wav = np.interp(
            np.linspace(0, len(wav), n, endpoint=False), np.arange(len(wav)), wav
        ).astype(np.float32)
    return wav


# ------------------------- backends (params matched to VadEndpointer) --------
from silero_vad import load_silero_vad, get_speech_timestamps as sgts

_smodel = load_silero_vad()


def silero63(wav):
    segs = sgts(
        torch.from_numpy(wav), _smodel,
        threshold=0.5, sampling_rate=SR,
        min_speech_duration_ms=150, max_speech_duration_s=4.0,
        min_silence_duration_ms=500, speech_pad_ms=150,
    )
    return [(d["start"] / SR, d["end"] / SR) for d in segs]


from fireredvad import FireRedVad, FireRedVadConfig

_fmodel = FireRedVad.from_pretrained(
    MODEL_DIR,
    FireRedVadConfig(
        use_gpu=False, smooth_window_size=5, speech_threshold=0.4,
        min_speech_frame=15,      # 150 ms
        max_speech_frame=400,     # 4 s
        min_silence_frame=50,     # 500 ms
        merge_silence_frame=0, extend_speech_frame=0, chunk_max_frame=30000,
    ),
)


def firered(wav):
    # FireRedVAD/kaldifeat expects int16-RANGE samples (its path-based input is
    # read with dtype=int16). Passing float32 [-1,1] yields ~0 probabilities
    # SILENTLY — verified: prob max 0.0089 (float) vs 0.9999 (int16) on the same
    # clean speech. Always scale before detect().
    res, _ = _fmodel.detect((wav * 32767).astype(np.int16))
    return [(float(a), float(b)) for a, b in res["timestamps"]]


# ------------------------- synthetic BGM -------------------------------------
def make_bgm(dur_s):
    t = np.arange(int(dur_s * SR)) / SR
    chords = [
        (261.63, 329.63, 392.00),   # C
        (220.00, 261.63, 329.63),   # Am
        (174.61, 220.00, 261.63),   # F
        (196.00, 246.94, 293.66),   # G
    ]
    out = np.zeros_like(t)
    seg = max(1, len(t) // len(chords))
    for i, ch in enumerate(chords):
        sl = slice(i * seg, min((i + 1) * seg, len(t)))
        for f in ch:
            out[sl] += 0.30 * np.sin(2 * np.pi * f * t[sl])
            out[sl] += 0.10 * np.sin(2 * np.pi * 2 * f * t[sl])
    rng = np.random.default_rng(7)
    beat = SR // 2                       # 120 BPM
    for b in range(0, len(t), beat):
        e = min(b + SR // 20, len(t))    # 50 ms noise burst
        out[b:e] += 0.15 * rng.standard_normal(e - b) * np.linspace(1.0, 0.0, e - b)
    m = np.max(np.abs(out)) + 1e-9
    return (out / m).astype(np.float32)


def mix(speech, bgm, snr_db):
    if len(bgm) >= len(speech):
        b = bgm[: len(speech)]
    else:
        b = np.pad(bgm, (0, len(speech) - len(bgm)))
    s_rms = np.sqrt(np.mean(speech**2)) + 1e-9
    b_rms = np.sqrt(np.mean(b**2)) + 1e-9
    return (speech + b * (s_rms / b_rms) * 10 ** (-snr_db / 20)).astype(np.float32)


# ------------------------- metrics -------------------------------------------
def fmt(segs):
    return ", ".join(f"{a:.2f}-{b:.2f}" for a, b in segs) or "(none)"


def match_deltas(ref, other):
    """For each ref segment, nearest other-segment start delta (ms), or None."""
    out = []
    for a, b in ref:
        if not other:
            out.append(None)
            continue
        best = min(other, key=lambda o: abs(o[0] - a))
        out.append((best[0] - a) * 1000.0)
    return out


def flagged_ms(segs):
    return sum((b - a) for a, b in segs) * 1000.0


def main():
    speech = load_16k(WAV)
    dur = len(speech) / SR
    print(f"audio: {WAV}  {dur:.2f}s @ {SR}Hz")

    # ---- 1. clean speech ----
    t0 = time.perf_counter(); s63 = silero63(speech); t63 = time.perf_counter() - t0
    t0 = time.perf_counter(); fr = firered(speech); tfr = time.perf_counter() - t0
    print("\n[1] CLEAN SPEECH")
    print(f"  silero63  ({len(s63)} segs, {t63*1000:.0f}ms): {fmt(s63)}")
    print(f"  firered   ({len(fr)} segs, {tfr*1000:.0f}ms): {fmt(fr)}")
    d63 = match_deltas(s63, fr)
    dfr = match_deltas(fr, s63)
    print("  start-delta silero->firered (ms):",
          ", ".join("n/a" if d is None else f"{d:+.0f}" for d in d63))
    print("  start-delta firered->silero (ms):",
          ", ".join("n/a" if d is None else f"{d:+.0f}" for d in dfr))

    # ---- 2. music-only false triggers ----
    bgm = make_bgm(max(dur, 20.0))
    print(f"\n[2] MUSIC-ONLY ({len(bgm)/SR:.1f}s synthetic bed) — false triggers")
    m63 = silero63(bgm)
    mfr = firered(bgm)
    print(f"  silero63: {len(m63)} segs, {flagged_ms(m63):.0f}ms flagged: {fmt(m63)}")
    print(f"  firered : {len(mfr)} segs, {flagged_ms(mfr):.0f}ms flagged: {fmt(mfr)}")

    # ---- 3. speech under BGM (-6 dB) ----
    mixed = mix(speech, bgm, -6.0)
    print("\n[3] SPEECH+BGM MIX (-6 dB) — recall & pause-region false triggers")
    x63 = silero63(mixed)
    xfr = firered(mixed)
    print(f"  silero63 ({len(x63)}): {fmt(x63)}")
    print(f"  firered  ({len(xfr)}): {fmt(xfr)}")

    # ---- 4. speed (median of 3 on clean speech) ----
    print("\n[4] SPEED (median of 3 runs on clean audio)")
    for name, fn in (("silero63", silero63), ("firered", firered)):
        ts = []
        for _ in range(3):
            t0 = time.perf_counter(); fn(speech); ts.append(time.perf_counter() - t0)
        med = sorted(ts)[1]
        print(f"  {name}: {med*1000:.1f}ms per {dur:.1f}s audio "
              f"({med/dur*1000:.2f} ms per audio-second)")


if __name__ == "__main__":
    main()