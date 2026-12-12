"""Tests for the ASR layer: server.transcribe_chunk and server.get_model.

No model weights and no heavy imports needed:
  * the cohere engine is injected via a fake ``cohere_asr`` module,
  * the whisper engine is injected via a fake ``faster_whisper`` module and a
    fake model object,
  * ``server.get_model`` is monkeypatched away for the transcribe_chunk tests.

Covers what the old suite's docstring listed as NOT covered: the ASR call
shape (kwargs whisper gets), language echo/fallback rules, device fallback
order in get_model, model caching, and the all-devices-failed error.
"""
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

import server
from server import Session

SR = 16000


@pytest.fixture(autouse=True)
def reset_model_cache():
    """get_model caches into module globals — never leak state between tests."""
    server._model = None
    server._resolved_device = None
    yield
    server._model = None
    server._resolved_device = None


def install_faster_whisper(monkeypatch, behavior):
    """Replace faster_whisper.WhisperModel with a recorder.

    ``behavior(model_size, device, compute_type)`` returns the instance to use,
    or raises to simulate a load failure on that device. Returns the list of
    (model_size, device, compute_type) construction attempts.
    """
    constructed = []

    class FakeWhisperModel:
        def __init__(self, model_size, device, compute_type):
            constructed.append((model_size, device, compute_type))
            outcome = behavior(model_size, device, compute_type)
            if isinstance(outcome, Exception):
                raise outcome
            self.outcome = outcome

    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    return constructed


@pytest.fixture
def cohere(monkeypatch):
    """Fake cohere_asr module + ENGINE=cohere; returns the call recorder."""
    calls = []

    def transcribe(pcm, language, mode=None):
        calls.append((pcm, language))
        return ("مرحبا بالعالم", language or "auto")

    mod = types.ModuleType("cohere_asr")
    mod.transcribe = transcribe
    monkeypatch.setitem(sys.modules, "cohere_asr", mod)
    monkeypatch.setattr(server, "ENGINE", "cohere")
    return calls


class FakeWhisperModel:
    """Returns scripted segments/info and records the transcribe() call."""

    def __init__(self, segments=(), info=None):
        self._segments = list(segments)
        self._info = info
        self.calls = []  # (audio, kwargs)

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return iter(self._segments), self._info


@pytest.fixture
def whisper(monkeypatch):
    """ENGINE=whisper with get_model stubbed; returns a maker for FakeWhisperModel."""
    monkeypatch.setattr(server, "ENGINE", "whisper")
    made = []

    def make(segments=(), info=None):
        model = FakeWhisperModel(segments, info)
        made.append(model)
        monkeypatch.setattr(server, "get_model", lambda: model)
        return model

    return make


# ------------------------------------------------------------ empty audio --
@pytest.mark.parametrize("source_lang,expected", [
    ("auto", "auto"),
    ("", "auto"),
    (None, "auto"),
    ("ja", "ja"),
])
def test_empty_pcm_short_circuits(source_lang, expected):
    """Empty buffer: no engine call at all, language echoes config (or 'auto')."""
    session = Session(sample_rate=SR, source_lang=source_lang)
    text, lang = server.transcribe_chunk(session, np.zeros(0, dtype=np.int16))
    assert (text, lang) == ("", expected)


# ------------------------------------------------------------------ cohere --
def test_cohere_engine_passes_audio_and_lang(cohere):
    pcm = np.zeros(SR, dtype=np.int16)
    session = Session(sample_rate=SR, source_lang="auto")
    text, lang = server.transcribe_chunk(session, pcm)
    assert (text, lang) == ("مرحبا بالعالم", "auto")
    assert cohere == [(pcm, None)]  # auto -> None (upstream detects)


def test_cohere_engine_forced_language(cohere):
    session = Session(sample_rate=SR, source_lang="ja")
    text, lang = server.transcribe_chunk(session, np.zeros(SR, dtype=np.int16))
    assert cohere[0][1] == "ja"
    assert lang == "ja"  # fake echoes language or "auto"; forced ja -> ja


# ----------------------------------------------------------------- whisper --
def test_whisper_joins_and_strips_segments(whisper):
    model = whisper(
        segments=[SimpleNamespace(text="Hello "), SimpleNamespace(text="world ")],
        info=SimpleNamespace(language="en"),
    )
    session = Session(sample_rate=SR, source_lang="auto")
    text, lang = server.transcribe_chunk(session, np.zeros(10, dtype=np.int16))
    assert (text, lang) == ("Hello world", "en")
    assert len(model.calls) == 1


def test_whisper_call_shape(whisper):
    """Exact kwargs the live pipeline depends on (hallucination guards etc.)."""
    model = whisper(segments=[], info=SimpleNamespace(language="en"))
    session = Session(sample_rate=SR, source_lang="auto", task="transcribe")
    server.transcribe_chunk(session, np.zeros(4, dtype=np.int16))
    audio, kwargs = model.calls[0]
    assert kwargs == {
        "language": None,
        "task": "transcribe",
        "vad_filter": server.VAD_FILTER,
        "beam_size": 1,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": 2.4,
        "log_prob_threshold": -1.0,
    }
    assert audio.dtype == np.float32


def test_whisper_audio_is_normalized(whisper):
    model = whisper(segments=[], info=SimpleNamespace(language="en"))
    pcm = np.array([32767, -32768, 0, 16384], dtype=np.int16)
    server.transcribe_chunk(Session(sample_rate=SR), pcm)
    audio = model.calls[0][0]
    assert np.allclose(audio, pcm.astype(np.float32) / 32768.0, atol=1e-6)


@pytest.mark.parametrize("task,want", [
    ("transcribe", "transcribe"),
    ("translate", "translate"),
    ("bogus", "transcribe"),   # anything else must not reach the model
    ("", "transcribe"),
])
def test_whisper_task_validation(whisper, task, want):
    model = whisper(segments=[], info=SimpleNamespace(language="en"))
    server.transcribe_chunk(Session(sample_rate=SR, task=task), np.zeros(4, dtype=np.int16))
    assert model.calls[0][1]["task"] == want


def test_whisper_forced_language_passed_through(whisper):
    model = whisper(segments=[], info=SimpleNamespace(language="ja"))
    server.transcribe_chunk(Session(sample_rate=SR, source_lang="ja"),
                            np.zeros(4, dtype=np.int16))
    assert model.calls[0][1]["language"] == "ja"


@pytest.mark.parametrize("info,source_lang,want", [
    (SimpleNamespace(language="en"), "auto", "en"),
    (SimpleNamespace(language=None), "auto", "auto"),   # info empty -> echo/auto
    (SimpleNamespace(language=None), "ja", "ja"),       # ...forced language
    (None, "auto", "auto"),                             # info missing entirely
    (None, "fr", "fr"),
])
def test_whisper_language_fallback_chain(whisper, info, source_lang, want):
    whisper(segments=[], info=info)
    _, lang = server.transcribe_chunk(Session(sample_rate=SR, source_lang=source_lang),
                                      np.zeros(4, dtype=np.int16))
    assert lang == want


def test_whisper_empty_segments_yield_empty_text(whisper):
    whisper(segments=[], info=SimpleNamespace(language="en"))
    text, lang = server.transcribe_chunk(Session(sample_rate=SR),
                                         np.zeros(4, dtype=np.int16))
    assert (text, lang) == ("", "en")


# --------------------------------------------------------------- get_model --
def test_get_model_cuda_first_when_auto(monkeypatch):
    monkeypatch.setattr(server, "DEVICE", "auto")
    monkeypatch.setattr(server, "COMPUTE_TYPE", "int8")
    built = install_faster_whisper(monkeypatch, lambda *a: SimpleNamespace(tag=a))
    model = server.get_model()
    assert built == [("large-v3-turbo", "cuda", "float16")]  # int8 -> float16 on GPU
    assert server._resolved_device == "cuda"
    assert server._model is model


def test_get_model_explicit_compute_on_gpu(monkeypatch):
    monkeypatch.setattr(server, "DEVICE", "cuda")
    monkeypatch.setattr(server, "COMPUTE_TYPE", "float32")
    built = install_faster_whisper(monkeypatch, lambda *a: SimpleNamespace(tag=a))
    server.get_model()
    assert built == [("large-v3-turbo", "cuda", "float32")]


def test_get_model_falls_back_to_cpu(monkeypatch):
    """Missing CUDA must degrade to CPU int8, not crash the caption session."""
    monkeypatch.setattr(server, "DEVICE", "auto")
    monkeypatch.setattr(server, "COMPUTE_TYPE", "int8")

    def behavior(model_size, device, compute_type):
        if device == "cuda":
            raise RuntimeError("could not find CUBLAS")
        return SimpleNamespace(tag=(device, compute_type))

    built = install_faster_whisper(monkeypatch, behavior)
    model = server.get_model()
    assert built == [("large-v3-turbo", "cuda", "float16"),
                     ("large-v3-turbo", "cpu", "int8")]
    assert server._resolved_device == "cpu"
    assert model.outcome.tag == ("cpu", "int8")


def test_get_model_forced_cpu_only(monkeypatch):
    monkeypatch.setattr(server, "DEVICE", "cpu")
    built = install_faster_whisper(monkeypatch, lambda *a: SimpleNamespace(tag=a))
    server.get_model()
    assert built == [("large-v3-turbo", "cpu", "int8")]  # never tries cuda
    assert server._resolved_device == "cpu"


def test_get_model_all_devices_fail(monkeypatch):
    monkeypatch.setattr(server, "DEVICE", "auto")

    def behavior(*a):
        raise RuntimeError("no gpu, no cpu runtime")

    install_faster_whisper(monkeypatch, behavior)
    with pytest.raises(RuntimeError, match="could not load whisper on any device"):
        server.get_model()
    assert server._model is None


def test_get_model_is_cached(monkeypatch):
    monkeypatch.setattr(server, "DEVICE", "cpu")
    built = install_faster_whisper(monkeypatch, lambda *a: object())
    first = server.get_model()
    second = server.get_model()
    assert first is second
    assert len(built) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))