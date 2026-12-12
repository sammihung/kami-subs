"""Verify LLM translation with previous-sentence context.

Run while the strata LLM server is idle (e.g. from a background task):
    KAMI_TRANSLATOR=llm .venv/Scripts/python.exe probe_context.py

Each case feeds a deliberately misheard short-window transcript plus the
preceding (correct) sentence as context. With context, the LLM should repair
the mishearing; without it, the translation would follow the garbage text.
"""
import time

import server

CASES = [
    # Real E2E failure: ASR split "real-time" across a chunk boundary
    ("time subtitles with a local AI model.",
     "Tonight we are testing real."),
    # Mishearing repair with full-sentence context
    ("Tonight we are casting real.",
     "Hello everyone, and welcome to the live stream. Tonight we are testing "
     "real-time subtitles with a local AI model."),
    # Control: clean line, no repair needed
    ("The quick brown fox jumps over the lazy dog.",
     "Tonight we are testing real-time subtitles with a local AI model."),
]

for text, ctx in CASES:
    t0 = time.time()
    out = server.translate(text, "en", "zh-TW", context=ctx)
    print(f"[{time.time() - t0:.2f}s] in : {text!r}", flush=True)
    print(f"          ctx: {ctx!r}", flush=True)
    print(f"          out: {out!r}", flush=True)
