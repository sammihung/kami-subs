"""Pipeline tests for _handle_chunk / _handle_vad_chunk / _render / commit_pending.

Covers the fixed-clock and VAD chunk paths with the ASR engine, translator and
VAD endpointer faked out — no models, no network. Protocol-level concerns
(config handshake etc.) live in test_server_protocol.py.
"""
import asyncio
import time

import numpy as np
import pytest

import server
from conftest import FakeWebSocket, SR, loud_pcm


# ---------------------------------------------------------------- fixtures --
@pytest.fixture
def translate_rec(monkeypatch):
    """translate() -> '[text]' recorder; returns the call list."""
    calls = []

    def fake_translate(text, src, tgt, context=""):
        calls.append({"text": text, "src": src, "tgt": tgt, "context": context})
        return f"[{text}]"

    monkeypatch.setattr(server, "translate", fake_translate)
    return calls


@pytest.fixture
def transcribe_rec(monkeypatch):
    """transcribe_chunk() faked; set .results to queue (text, lang) returns."""
    rec = {"calls": [], "results": [("hello world", "en")]}

    def fake_transcribe(session, pcm):
        rec["calls"].append({"session": session, "pcm": pcm})
        return rec["results"].pop(0) if len(rec["results"]) > 1 else rec["results"][0]

    monkeypatch.setattr(server, "transcribe_chunk", fake_transcribe)
    return rec


class FakeEndpointer:
    """Scripted VadEndpointer: .scripted is a list of event-lists, one per feed."""

    created = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.backend = "fake"
        self.failures = 0
        self.scripted = []
        FakeEndpointer.created.append(self)

    def feed(self, pcm):
        return self.scripted.pop(0) if self.scripted else []


@pytest.fixture
def vad_mode(monkeypatch):
    monkeypatch.setattr(server, "ENDPOINT_MODE", "vad")
    FakeEndpointer.created = []
    monkeypatch.setattr(server, "VadEndpointer", FakeEndpointer)
    return FakeEndpointer


# ------------------------------------------------------- fixed-clock mode --
@pytest.fixture
def fixed_mode(monkeypatch):
    monkeypatch.setattr(server, "ENDPOINT_MODE", "fixed")


def test_silence_chunk_skips_transcribe_and_commits(fixed_mode, transcribe_rec, translate_rec):
    """Sub-threshold RMS chunk: no ASR call, pending (empty) commit is a no-op."""
    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()
        zeros = np.zeros(SR, dtype=np.int16)
        await server._handle_chunk(ws, session, loop, zeros.tobytes(), time.monotonic())
        return ws
    ws = asyncio.run(go())
    assert transcribe_rec["calls"] == []
    assert ws.sent == []


def test_backlog_chunk_dropped(fixed_mode, transcribe_rec):
    """Chunks older than MAX_CHUNK_LAG_S are dropped instead of transcribed."""
    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()
        stale = time.monotonic() - (server.MAX_CHUNK_LAG_S + 5)
        await server._handle_chunk(ws, session, loop, loud_pcm(0.5).tobytes(), stale)
        return ws
    ws = asyncio.run(go())
    assert transcribe_rec["calls"] == []
    assert ws.sent == []


def test_normal_chunk_streams_partial(fixed_mode, transcribe_rec, translate_rec):
    """Loud chunk -> ASR -> translate -> one non-final transcript line; pending grows."""
    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR, task="translate")
        loop = asyncio.get_running_loop()
        await server._handle_chunk(ws, session, loop, loud_pcm().tobytes(), time.monotonic())
        return ws, session
    ws, session = asyncio.run(go())
    assert len(ws.sent) == 1
    line = ws.sent[0]
    assert line == {"type": "transcript", "text": "[hello world]", "raw": "hello world",
                    "detectedLang": "en", "chunkId": 1, "isFinal": False}
    assert session.pending == "hello world"
    assert translate_rec[0] == {"text": "hello world", "src": "en", "tgt": "ar",
                                "context": ""}  # auto source -> ASR-detected lang


def test_pending_accumulates_and_sentence_end_clears(fixed_mode, transcribe_rec, translate_rec):
    """Second chunk appends; sentence-final punctuation clears the buffer."""
    transcribe_rec["results"] = [("hello", "en"), ("world.", "en")]

    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR, task="translate")
        loop = asyncio.get_running_loop()
        await server._handle_chunk(ws, session, loop, loud_pcm(0.2).tobytes(), time.monotonic())
        await server._handle_chunk(ws, session, loop, loud_pcm(0.2).tobytes(), time.monotonic())
        return ws, session
    ws, session = asyncio.run(go())
    assert ws.sent[1]["text"] == "[hello world.]"
    assert ws.sent[1]["raw"] == "hello world."
    assert ws.sent[1]["chunkId"] == 2
    assert session.pending == ""               # fixed mode clears on sentence end


def test_max_chars_clears_pending(fixed_mode, transcribe_rec, translate_rec, monkeypatch):
    """Hitting SENTENCE_MAX_CHARS flushes the line even without punctuation."""
    monkeypatch.setattr(server, "SENTENCE_MAX_CHARS", 10)
    transcribe_rec["results"] = [("0123456789abc", "en")]

    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()
        await server._handle_chunk(ws, session, loop, loud_pcm(0.2).tobytes(), time.monotonic())
        return ws, session
    ws, session = asyncio.run(go())
    assert len(ws.sent) == 1
    assert session.pending == ""


def test_empty_transcript_sends_nothing(fixed_mode, transcribe_rec, translate_rec):
    transcribe_rec["results"] = [("", "en")]

    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()
        await server._handle_chunk(ws, session, loop, loud_pcm().tobytes(), time.monotonic())
        return ws, session
    ws, session = asyncio.run(go())
    assert ws.sent == []
    assert session.pending == ""


def test_hallucination_chunk_dropped(fixed_mode, transcribe_rec, translate_rec):
    """Fansub-credit text never enters the sentence buffer."""
    transcribe_rec["results"] = [("Subtitles by amara.org community", "en")]

    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()
        await server._handle_chunk(ws, session, loop, loud_pcm().tobytes(), time.monotonic())
        return ws, session
    ws, session = asyncio.run(go())
    assert ws.sent == []
    assert session.pending == ""


# ------------------------------------------------------------- VAD mode ----
def test_vad_sample_rate_guard_fires_once(vad_mode, transcribe_rec):
    """Wrong sample rate -> one loud error, chunks dropped, no endpointer."""
    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=44100)
        loop = asyncio.get_running_loop()
        await server._handle_vad_chunk(ws, session, loop, loud_pcm().tobytes(), 1)
        await server._handle_vad_chunk(ws, session, loop, loud_pcm().tobytes(), 2)
        return ws
    ws = asyncio.run(go())
    errs = ws.texts("error")
    assert len(errs) == 1
    assert errs[0]["message"] == "VAD mode requires 16 kHz audio (got 44100 Hz)"
    assert transcribe_rec["calls"] == []
    assert vad_mode.created == []              # endpointer never built


def test_vad_endpoint_kwargs(vad_mode):
    """Endpointer is created lazily with the configured knobs and session rate."""
    async def go():
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()
        await server._handle_vad_chunk(FakeWebSocket(), session, loop,
                                       loud_pcm(0.1).tobytes(), 1)
    asyncio.run(go())
    assert len(vad_mode.created) == 1
    kw = vad_mode.created[0].kwargs
    assert kw["sample_rate"] == SR
    assert kw["min_silence_ms"] == server.MIN_SILENCE_MS
    assert kw["max_utterance_s"] == server.MAX_UTTERANCE_S


def test_vad_utterance_streams_and_commits(vad_mode, transcribe_rec, translate_rec):
    """Utterance event -> ASR -> partial; sentence end -> final commit + state update."""
    transcribe_rec["results"] = [("hello.", "en")]

    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR, task="translate")
        loop = asyncio.get_running_loop()
        ep_holder = {}

        def patched(**kwargs):
            ep = FakeEndpointer(**kwargs)
            ep.scripted = [[{"type": "utterance", "pcm": loud_pcm(1.0)}]]
            ep_holder["ep"] = ep
            return ep

        # re-patch with scripted events
        vad_mode.created = []
        import server as s
        s.VadEndpointer = patched
        await s._handle_vad_chunk(ws, session, loop, loud_pcm(0.5).tobytes(), 1)
        return ws, session
    ws, session = asyncio.run(go())
    assert [m["isFinal"] for m in ws.sent] == [False, True]
    assert ws.sent[0]["text"] == "[hello.]"
    assert ws.sent[1]["text"] == "[hello.]"
    assert session.pending == ""
    assert session.last_final == "hello."
    assert session.last_detected == "en"


def test_vad_blip_skipped(vad_mode, transcribe_rec, translate_rec):
    """Utterances shorter than 0.25 s are blips, never transcribed."""
    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()

        class BlipEp(FakeEndpointer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.scripted = [[{"type": "utterance",
                                   "pcm": loud_pcm(0.2)}]]   # 0.2s < 0.25s gate

        vad_mode.created = []
        server.VadEndpointer = BlipEp
        await server._handle_vad_chunk(ws, session, loop, loud_pcm(0.5).tobytes(), 1)
        return ws
    ws = asyncio.run(go())
    assert transcribe_rec["calls"] == []
    assert ws.sent == []


def test_vad_hallucination_dropped(vad_mode, transcribe_rec, translate_rec):
    transcribe_rec["results"] = [("ترجمة موقع example.com", "ar")]

    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()

        class UtterEp(FakeEndpointer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.scripted = [[{"type": "utterance", "pcm": loud_pcm(1.0)}]]

        vad_mode.created = []
        server.VadEndpointer = UtterEp
        await server._handle_vad_chunk(ws, session, loop, loud_pcm(0.5).tobytes(), 1)
        return ws, session
    ws, session = asyncio.run(go())
    assert ws.sent == []
    assert session.pending == ""


def test_vad_trailing_silence_commits_pending(vad_mode, transcribe_rec, translate_rec):
    """A pause finalizes the buffered line so the next utterance starts fresh."""
    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR, pending="part of a thought")
        loop = asyncio.get_running_loop()

        class PauseEp(FakeEndpointer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.scripted = [[{"type": "trailing_silence"}]]

        vad_mode.created = []
        server.VadEndpointer = PauseEp
        await server._handle_vad_chunk(ws, session, loop, loud_pcm(0.5).tobytes(), 1)
        return ws, session
    ws, session = asyncio.run(go())
    assert len(ws.sent) == 1
    assert ws.sent[0]["isFinal"] is True
    assert ws.sent[0]["raw"] == "part of a thought"
    assert session.pending == ""
    assert session.last_final == "part of a thought"


def test_vad_failure_error_once(vad_mode):
    """5+ consecutive VAD failures -> one client-visible error, not a spam."""
    async def go():
        ws = FakeWebSocket()
        session = server.Session(sample_rate=SR)
        loop = asyncio.get_running_loop()

        class FailingEp(FakeEndpointer):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.failures = 5

        vad_mode.created = []
        server.VadEndpointer = FailingEp
        await server._handle_vad_chunk(ws, session, loop, loud_pcm(0.5).tobytes(), 1)
        await server._handle_vad_chunk(ws, session, loop, loud_pcm(0.5).tobytes(), 2)
        return ws
    ws = asyncio.run(go())
    errs = ws.texts("error")
    assert len(errs) == 1
    assert "VAD engine failing repeatedly" in errs[0]["message"]


# ------------------------------------------------- _render / commit_pending --
def test_render_empty_pending():
    async def go():
        session = server.Session()
        return await server._render(session, asyncio.get_running_loop())
    assert asyncio.run(go()) == ""


def test_render_translate_task_to_en_passthrough(translate_rec):
    """task=translate + target en: whisper already produced English — no re-translate."""
    async def go():
        session = server.Session(task="translate", target_lang="en", pending="hello there")
        return await server._render(session, asyncio.get_running_loop())
    assert asyncio.run(go()) == "hello there"
    assert translate_rec == []


def test_render_transcribe_task_skips_translation(translate_rec):
    """task=transcribe (the Session default): no translation stage at all."""
    async def go():
        session = server.Session(target_lang="ar", pending="hello there")
        return await server._render(session, asyncio.get_running_loop())
    assert asyncio.run(go()) == "hello there"
    assert translate_rec == []


def test_render_uses_detected_lang_and_last_final_context(translate_rec):
    async def go():
        session = server.Session(task="translate", source_lang="auto", last_detected="ja",
                                 target_lang="ar", pending="こんにちは",
                                 last_final="previous line")
        return await server._render(session, asyncio.get_running_loop())
    out = asyncio.run(go())
    assert out == "[こんにちは]"
    assert translate_rec == [{"text": "こんにちは", "src": "ja", "tgt": "ar",
                              "context": "previous line"}]


def test_render_prefers_configured_source_lang(translate_rec):
    async def go():
        session = server.Session(task="translate", source_lang="en", last_detected="ja",
                                 target_lang="ar", pending="hello")
        return await server._render(session, asyncio.get_running_loop())
    asyncio.run(go())
    assert translate_rec[0]["src"] == "en"


def test_commit_pending_empty_is_noop(translate_rec):
    async def go():
        ws = FakeWebSocket()
        session = server.Session()
        await server.commit_pending(ws, session, asyncio.get_running_loop())
        return ws
    ws = asyncio.run(go())
    assert ws.sent == []
    assert translate_rec == []


def test_commit_pending_sends_final_and_updates_state(translate_rec):
    async def go():
        ws = FakeWebSocket()
        session = server.Session(task="translate", pending="hello world.", last_detected="en",
                                 chunk_id=7)
        await server.commit_pending(ws, session, asyncio.get_running_loop())
        return ws, session
    ws, session = asyncio.run(go())
    assert len(ws.sent) == 1
    assert ws.sent[0] == {"type": "transcript", "text": "[hello world.]",
                          "raw": "hello world.", "detectedLang": "en",
                          "chunkId": 7, "isFinal": True}
    assert session.pending == ""
    assert session.last_final == "hello world."
