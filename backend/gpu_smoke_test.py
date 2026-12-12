"""GPU smoke test — reuses server.py's real nvidia DLL preloader path."""
import sys, time
sys.path.insert(0, ".")
import server  # runs _register_nvidia_dll_dirs() at import (ctypes preloads)

import numpy as np
from faster_whisper import WhisperModel

t0 = time.time()
model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
print(f"[ok] model loaded on CUDA float16 in {time.time()-t0:.1f}s", flush=True)

sr = 16000
t = np.linspace(0, 3, 3 * sr, endpoint=False)
audio = (0.05 * np.sin(2 * np.pi * 440 * t) + 0.001 * np.random.randn(len(t))).astype(np.float32)

t0 = time.time()
segments, info = model.transcribe(audio, language="en", beam_size=1, vad_filter=False)
out = [s.text for s in segments]
print(f"[ok] inference pass done in {time.time()-t0:.2f}s | detected={info.language} "
      f"prob={info.language_probability:.2f} | segments={out}", flush=True)
print("[ok] GPU pipeline (sm_120 / float16) WORKS", flush=True)
