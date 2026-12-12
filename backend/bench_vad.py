import time, wave
import numpy as np
from faster_whisper.vad import get_speech_timestamps, VadOptions

def load_16k(path):
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16-bit mono wav"
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != 16000:
        n = int(round(len(x) * 16000 / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x

speech = load_16k("test_e2e.wav")
buf20 = np.concatenate([speech, np.zeros(16000 * 20 - len(speech), dtype=np.float32)])
opts = VadOptions(threshold=0.5, min_speech_duration_ms=150, max_speech_duration_s=4.0,
                  min_silence_duration_ms=500, speech_pad_ms=150)

get_speech_timestamps(buf20[:16000], opts, sampling_rate=16000)  # warmup (model load)

print(f"buffer len -> median of 5 runs (ms)   [feed interval budget: 1000 ms]")
for label, audio in [("1s", buf20[:16000]), ("6s", buf20[:96000]),
                     ("13.4s", speech), ("20s (steady-state cap)", buf20)]:
    ts = []
    segs = 0
    for _ in range(5):
        t0 = time.perf_counter()
        segs = len(get_speech_timestamps(audio, opts, sampling_rate=16000))
        ts.append(time.perf_counter() - t0)
    ts.sort()
    print(f"{label:>24} -> {ts[2]*1000:7.1f} ms  (min {ts[0]*1000:.1f} / max {ts[-1]*1000:.1f})  segs={segs}")
