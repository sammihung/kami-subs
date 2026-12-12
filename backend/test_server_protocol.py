"""WS protocol-layer tests for server.handle_socket — no ASR/LLM/models needed.

Covers the connection surface that test_vad_endpoint.py's docstring lists as
out of its scope: config handshake + config_ok chunkSeconds negotiation,
config parsing/defaults, malformed or non-config first messages, runtime
reconfig, binary chunk dispatch, per-chunk error isolation, disconnect
handling and session-level error reporting.

The audio pipeline itself (_handle_chunk / _handle_vad_chunk) is covered in
test_chunk_handling.py with a faked _handle_chunk here.
"""
import asyncio
import json
import time

import pytest

import server
from conftest import FakeWebSocket, loud_pcm


@pytest.fixture
def chunk_calls(monkeypatch):
    """Replace _handle_chunk with a recorder; returns the call list."""
    calls = []

    async def fake_handle(ws, session, loop, raw_bytes, arrived_at):
        calls.append({"session": session, "bytes": raw_bytes, "arrived_at": arrived_at})

    monkeypatch.setattr(server, "_handle_chunk", fake_handle)
    return calls


def cfg_msg(**over):
    cfg = {"type": "config", "sampleRate": 16000, "sourceLang": "auto",
           "targetLang": "zh-TW", "task": "translate"}
    cfg.update(over)
    return {"text": json.dumps(cfg)}


def test_config_handshake_vad_mode(monkeypatch):
    """config -> accept -> config_ok with chunkSeconds 1.0 in VAD mode."""
    monkeypatch.setattr(server, "ENDPOINT_MODE", "vad")
    ws = FakeWebSocket([cfg_msg()])
    asyncio.run(server.handle_socket(ws))
    assert ws.accepted
    assert ws.sent[0] == {"type": "config_ok", "chunkSeconds": 1.0}


def test_config_handshake_fixed_mode(monkeypatch):
    """Fixed-clock mode negotiates the 3s capture window (Cohere context)."""
    monkeypatch.setattr(server, "ENDPOINT_MODE", "fixed")
    ws = FakeWebSocket([cfg_msg()])
    asyncio.run(server.handle_socket(ws))
    assert ws.sent[0] == {"type": "config_ok", "chunkSeconds": 3.0}


def test_config_defaults_and_parsing(chunk_calls):
    """Missing config fields fall back to server defaults; sampleRate is int()-ed."""
    ws = FakeWebSocket([
        {"text": json.dumps({"type": "config", "sampleRate": "44100"})},
        {"bytes": b"\x00\x00"},
    ])
    asyncio.run(server.handle_socket(ws))
    s = chunk_calls[0]["session"]
    assert s.sample_rate == 44100          # string coerced via int()
    assert s.source_lang == "auto"
    assert s.target_lang == "ar"
    assert s.task == "transcribe"


def test_first_message_not_config_is_ignored(chunk_calls):
    """A first message of another type produces no config_ok; session keeps defaults."""
    ws = FakeWebSocket([
        {"text": json.dumps({"type": "hello"})},
        {"bytes": b"\x00\x00"},
    ])
    asyncio.run(server.handle_socket(ws))
    assert ws.texts("config_ok") == []
    assert chunk_calls[0]["session"].target_lang == "ar"


def test_first_message_malformed_json_survives(chunk_calls):
    """Bad JSON as first message is swallowed; the session still works."""
    ws = FakeWebSocket([
        {"text": "not json at all"},
        {"bytes": b"\x00\x00"},
    ])
    asyncio.run(server.handle_socket(ws))
    assert ws.texts("config_ok") == []
    assert len(chunk_calls) == 1


def test_first_message_binary_is_dropped(chunk_calls):
    """Protocol edge: the first receive slot is reserved for config — a binary
    message there is silently dropped (no config_ok, no chunk handling). The
    real client always sends config first, so this only documents the edge."""
    pcm = loud_pcm(0.1)
    ws = FakeWebSocket([{"bytes": pcm.tobytes()}, {"bytes": pcm.tobytes()}])
    asyncio.run(server.handle_socket(ws))
    assert ws.texts("config_ok") == []      # no negotiation happened
    assert len(chunk_calls) == 1            # only the second binary reaches the loop
    assert chunk_calls[0]["bytes"] == pcm.tobytes()


def test_arrival_time_is_stamped_at_receive(chunk_calls):
    """arrived_at must be stamped when the chunk arrives, not when handled."""
    before = time.monotonic()
    # first slot is consumed by the config check (binary dropped there)
    ws = FakeWebSocket([{"bytes": b"\x00"}, {"bytes": b"\x00\x00"}])
    asyncio.run(server.handle_socket(ws))
    after = time.monotonic()
    assert before <= chunk_calls[0]["arrived_at"] <= after


def test_runtime_reconfig_updates_langs_but_not_rate(chunk_calls):
    """Mid-stream config reconfig changes langs/task; sampleRate stays fixed."""
    ws = FakeWebSocket([
        cfg_msg(targetLang="zh-TW"),
        {"bytes": b"\x00\x00"},
        {"text": json.dumps({"type": "config", "sourceLang": "ja",
                             "targetLang": "en", "sampleRate": 8000})},
        {"bytes": b"\x00\x00"},
    ])
    asyncio.run(server.handle_socket(ws))
    first, second = chunk_calls[0]["session"], chunk_calls[1]["session"]
    assert first is second                       # same session object
    assert second.source_lang == "ja"
    assert second.target_lang == "en"
    assert second.sample_rate == 16000           # reconfig ignores sampleRate
    assert len(ws.texts("config_ok")) == 1       # only the first config acks


def test_chunk_handler_error_is_isolated(monkeypatch):
    """A raising chunk handler sends an error but the session keeps running."""
    seen = []

    async def flaky(ws, session, loop, raw_bytes, arrived_at):
        seen.append(raw_bytes)
        if len(seen) == 1:
            raise RuntimeError("boom")

    monkeypatch.setattr(server, "_handle_chunk", flaky)
    # first slot is consumed by the config check (binary dropped there)
    ws = FakeWebSocket([{"bytes": b"\x00"}, {"bytes": b"\x01"}, {"bytes": b"\x02"}])
    asyncio.run(server.handle_socket(ws))
    errs = ws.texts("error")
    assert len(errs) == 1
    assert "chunk processing failed" in errs[0]["message"]
    assert "boom" in errs[0]["message"]
    assert len(seen) == 2                        # second chunk still processed


def test_disconnect_message_exits_cleanly():
    ws = FakeWebSocket([{"type": "websocket.disconnect"}])
    asyncio.run(server.handle_socket(ws))        # must not raise
    assert ws.sent == []


def test_websocket_disconnect_exception_exits_cleanly():
    """Client hangup surfacing as WebSocketDisconnect is swallowed silently."""
    ws = FakeWebSocket([])                       # empty queue -> raises on receive
    asyncio.run(server.handle_socket(ws))
    assert ws.sent == []


def test_session_error_reports_and_survives():
    """A non-disconnect exception from receive() is reported as an error msg."""

    class BoomWebSocket(FakeWebSocket):
        def __init__(self):
            super().__init__()
            self.n = 0

        async def receive(self):
            self.n += 1
            if self.n == 1:
                return {"text": ""}              # empty text: ignored by both branches
            raise RuntimeError("kaboom")

    ws = BoomWebSocket()
    asyncio.run(server.handle_socket(ws))
    errs = ws.texts("error")
    assert len(errs) == 1
    assert errs[0]["message"] == "kaboom"
