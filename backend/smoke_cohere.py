"""Cohere engine smoke test: model load, full-file transcription, chunk latency.

Run from backend/ with the venv python. Uses test_e2e.wav (16k mono int16).
"""
import time
import wave

import numpy as np

import cohere_asr

with wave.open('test_e2e.wav', 'rb') as w:
    sr, nch, n = w.getframerate(), w.getnchannels(), w.getnframes()
    pcm = np.frombuffer(w.readframes(n), dtype=np.int16)
if nch == 2:
    pcm = pcm.reshape(-1, 2).mean(axis=1).astype(np.int16)
if sr != 16000:
    # naive linear resample — fine for a smoke test, no ffmpeg needed
    n_out = int(len(pcm) * 16000 / sr)
    pcm = np.interp(np.linspace(0, 1, n_out), np.linspace(0, 1, len(pcm)),
                    pcm.astype(np.float32)).astype(np.int16)

print(f'audio: {len(pcm) / 16000:.1f}s')

t0 = time.time()
model, _proc, dev = cohere_asr.get_engine()
load_s = time.time() - t0
print(f'model load: {load_s:.1f}s on {dev} ({next(model.parameters()).dtype})')

t0 = time.time()
text, lang = cohere_asr.transcribe(pcm, None)
full_s = time.time() - t0
print(f'full-file (warm): {full_s:.2f}s  RTFx={len(pcm) / 16000 / full_s:.1f}x  lang={lang}')
print(f'text: {text}')

for dur in (2, 4, 8):
    chunk = pcm[: dur * 16000]
    t0 = time.time()
    ctext, _ = cohere_asr.transcribe(chunk, None)
    dt = time.time() - t0
    print(f'{dur}s chunk (warm): {dt:.2f}s  RTFx={dur / dt:.1f}x | {ctext!r}')
