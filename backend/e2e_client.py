"""End-to-end test: TTS wav -> WS /ws -> server (ASR+NLLB/LLM) -> zh-TW subtitles."""
import asyncio, json, os, pathlib, time, wave
import numpy as np
import websockets

# Override with KAMI_E2E_WAV; default sits next to this script.
WAV = os.environ.get("KAMI_E2E_WAV") or str(
    pathlib.Path(__file__).resolve().parent / "test_e2e.wav")

def load_wav_16k(path):
    """wave-module loader (faster_whisper.decode_audio is broken vs new PyAV)."""
    w = wave.open(path, "rb")
    sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
    raw = w.readframes(n)
    w.close()
    dt = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    data = np.frombuffer(raw, dtype=dt).astype(np.float64)
    if sw == 1:
        data = (data - 128) / 128.0
    else:
        data = data / float(np.iinfo(dt).max)
    if ch == 2:
        data = data.reshape(-1, 2).mean(axis=1)
    if sr != 16000:
        x_old = np.arange(len(data))
        x_new = np.arange(0.0, len(data), sr / 16000.0)
        data = np.interp(x_new, x_old, data)
    return data.astype(np.float32)

async def main():
    audio = load_wav_16k(WAV)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    print(f"[client] audio {len(audio)/16000:.1f}s @16k mono", flush=True)
    got = []
    async with websockets.connect("ws://127.0.0.1:8766/ws", max_size=None) as ws:
        await ws.send(json.dumps({"type": "config", "sampleRate": 16000,
                                  "sourceLang": "auto", "targetLang": "zh-TW",
                                  "task": "transcribe"}))
        stop = asyncio.Event()
        async def recv():
            while not stop.is_set():
                try:
                    m = await asyncio.wait_for(ws.recv(), timeout=1)
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    break
                d = json.loads(m)
                if d.get("type") == "transcript":
                    got.append(d)
                    print(f"[{time.strftime('%H:%M:%S')}] final={d.get('isFinal')} :: {d.get('text')}", flush=True)
                else:
                    print("[server]", d, flush=True)
        rt = asyncio.create_task(recv())
        n = 48000  # 3 s chunks (matches offscreen.js CHUNK_SECONDS)
        await ws.send(pcm[:n].tobytes())
        print("[client] chunk 1 sent; waiting 15s for model warmup...", flush=True)
        await asyncio.sleep(15)
        i = n
        while i < len(pcm):
            await ws.send(pcm[i:i+n].tobytes())
            i += n
            await asyncio.sleep(1.2)
        print("[client] audio done; sending 2s silence to flush...", flush=True)
        await ws.send(np.zeros(32000, dtype=np.int16).tobytes())
        await asyncio.sleep(10)
        stop.set()
        rt.cancel()
    finals = [d for d in got if d.get("isFinal")]
    print(f"[client] total msgs={len(got)} finals={len(finals)}", flush=True)
    for d in finals:
        print("[FINAL]", d.get("text"), flush=True)

asyncio.run(main())
