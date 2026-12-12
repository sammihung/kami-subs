"""Shared fixtures/helpers for the kami-subs backend test suite."""
import json
import os
import wave

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000


def load_wav_16k(path):
    """Read a wav (stdlib) and resample to 16k mono int16."""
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


def loud_pcm(seconds=1.0, amp=0.3, freq=440.0):
    """A sine well above the server's silence gate (SILENCE_RMS = 0.005)."""
    t = np.arange(int(SR * seconds)) / SR
    return (np.sin(2 * np.pi * freq * t) * amp * 32767).astype(np.int16)


@pytest.fixture(scope="session")
def audio():
    return load_wav_16k(os.path.join(HERE, "test_e2e.wav"))


class FakeWebSocket:
    """Minimal stand-in for fastapi.WebSocket driven by a scripted message queue.

    ``incoming`` entries mirror the shapes server.handle_socket expects from
    ``ws.receive()``: ``{"text": ...}``, ``{"bytes": ...}`` or
    ``{"type": "websocket.disconnect"}``. An empty queue raises
    WebSocketDisconnect, like the real socket does after the client hangs up.
    """

    def __init__(self, incoming=()):
        self.incoming = list(incoming)
        self.sent = []          # parsed JSON payloads of every send_text
        self.accepted = False

    async def accept(self):
        self.accepted = True

    async def receive(self):
        if self.incoming:
            return self.incoming.pop(0)
        import server
        raise server.WebSocketDisconnect()

    async def send_text(self, text):
        self.sent.append(json.loads(text))

    @property
    def types(self):
        return [m.get("type") for m in self.sent]

    def texts(self, msg_type):
        return [m for m in self.sent if m.get("type") == msg_type]


def pytest_collection_modifyitems(config, items):
    """Integration-marked tests (spawn the real backend) are skipped unless
    KAMI_RUN_INTEGRATION=1 is set in the environment."""
    if os.environ.get("KAMI_RUN_INTEGRATION"):
        return
    skip = pytest.mark.skip(reason="integration test — set KAMI_RUN_INTEGRATION=1 to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)
