"""E2E test for VAD endpointing mode (Option A).

Streams test_e2e.wav to the server in 1-second chunks and collects transcript
messages. The server should now emit subtitles at UTTERANCE boundaries (pauses),
not at fixed-clock intervals.

Timing design (covers worst-case cold whisper load ~60s):
  t=0      send chunks 1-4 back-to-back -> first utterance closes (~3.4s of
           speech + 500ms trailing silence) -> transcription triggers the
           model load while the client waits.
  t=0..60  client sleeps (model loads, utt#0 transcribes).
  t=60..   remaining chunks paced at ~1s (real-time); model is hot, each
           utterance transcribes in <1s, backlog lag stays ~0.
  end      2s of silence -> trailing_silence commits the final line; drain.
"""
import asyncio
import json
import time
import wave

import numpy as np
import websockets

SR = 16000
WS = "ws://127.0.0.1:8766/ws"
WARMUP_S = 10.0


def load_16k(path):
    with wave.open(path, "rb") as w:
        n_ch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16)
    elif sw == 4:
        data = (np.frombuffer(raw, dtype=np.int32) >> 16).astype(np.int16)
    else:
        raise SystemExit(f"unsupported sample width {sw}")
    if n_ch > 1:
        data = data.reshape(-1, n_ch)[:, 0]
    if sr != SR:
        n_out = int(len(data) * SR / sr)
        data = np.interp(np.linspace(0, len(data), n_out), np.arange(len(data)),
                         data.astype(np.float32)).astype(np.int16)
    return data


async def main():
    audio = load_16k("test_e2e.wav")
    dur = len(audio) / SR
    print(f"streaming {dur:.2f}s of audio in 1s chunks (VAD mode)")

    transcripts = []
    t0 = time.time()

    def stamp():
        return f"[{time.time() - t0:6.1f}s]"

    async with websockets.connect(WS, max_size=None) as ws:
        await ws.send(json.dumps({
            "type": "config",
            "sampleRate": SR,
            "sourceLang": "auto",
            "targetLang": "zh-TW",
            "task": "translate",
        }))

        async def recv():
            async for msg in ws:
                try:
                    d = json.loads(msg)
                except json.JSONDecodeError:
                    continue
                if d.get("type") == "transcript":
                    transcripts.append(d)
                    tag = "FINAL" if d.get("isFinal") else "part"
                    print(f"{stamp()} {tag:5s} {d.get('text', '')}")
                elif d.get("type") == "error":
                    print(f"{stamp()} ERROR {d.get('detail', d)}")

        rt = asyncio.create_task(recv())

        chunk = SR
        # Phase 1: first 4 chunks back-to-back to trigger model load early.
        for i in range(0, min(4 * chunk, len(audio)), chunk):
            await ws.send(audio[i:i + chunk].tobytes())
            await asyncio.sleep(0.05)
        print(f"{stamp()} sent first 4 chunks, waiting {WARMUP_S:.0f}s for model load")
        await asyncio.sleep(WARMUP_S)

        # Phase 2: pace the rest at ~real-time.
        for i in range(4 * chunk, len(audio), chunk):
            await ws.send(audio[i:i + chunk].tobytes())
            await asyncio.sleep(0.95)

        # Phase 3: trailing silence -> trailing_silence commit, then drain.
        await ws.send(np.zeros(2 * SR, dtype=np.int16).tobytes())
        print(f"{stamp()} sent trailing silence, draining 30s")
        await asyncio.sleep(30)
        rt.cancel()

    finals = [t for t in transcripts if t.get("isFinal")]
    parts = [t for t in transcripts if not t.get("isFinal")]
    print(f"\n=== {len(parts)} partial + {len(finals)} final message(s) ===")
    for f in finals:
        print("  FINAL:", f.get("text"))
    ok = len(finals) >= 2 and any((f.get("text") or "").strip() for f in finals)
    print("E2E", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
