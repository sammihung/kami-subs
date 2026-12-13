"""config.py parsing tests: defaults, env overrides, case folding, fallbacks.

Replaces the old test_vad_endpoint.py section 9 (subprocess-based config
knob checks) with in-process importlib.reload — faster and assertion-based.
config.py reads its env vars once at import time, so each test reloads the
module after setting KAMI_* variables; a fixture restores a pristine env and
reloads again on teardown so other test modules never see leaked state.
"""
import importlib
import os

import pytest


@pytest.fixture
def load_config():
    """Return a loader: load_config(**KAMI_VARS) -> freshly reloaded config."""
    import config as cfg

    saved = {k: v for k, v in os.environ.items() if k.startswith("KAMI_")}
    for k in saved:
        del os.environ[k]

    def load(**env):
        for k in [k for k in os.environ if k.startswith("KAMI_")]:
            del os.environ[k]
        for k, v in env.items():
            os.environ["KAMI_" + k.upper()] = str(v)
        return importlib.reload(cfg)

    try:
        yield load
    finally:
        for k in [k for k in os.environ if k.startswith("KAMI_")]:
            del os.environ[k]
        os.environ.update(saved)
        importlib.reload(cfg)


def test_defaults(load_config):
    cfg = load_config()
    assert cfg.MODEL_SIZE == "large-v3-turbo"
    assert cfg.DEVICE == "auto"
    assert cfg.COMPUTE_TYPE == "int8"
    assert cfg.TRANSLATOR == "nllb"
    assert cfg.ENGINE == "cohere"
    assert cfg.COHERE_MODEL == "CohereLabs/cohere-transcribe-2.0-nano"
    assert cfg.COHERE_MODE == "clean"
    assert cfg.NLLB_MODEL == "facebook/nllb-200-distilled-600M"
    assert cfg.LLM_BASE_URL == "http://127.0.0.1:8080/v1"
    assert cfg.LLM_MODEL == "qwen4-35b-a3b-ud-q8_k_xl"
    assert cfg.LLM_TIMEOUT_S == 6.0
    assert cfg.HOST == "127.0.0.1"
    assert cfg.PORT == 8766
    assert cfg.SAMPLE_RATE == 16000
    assert cfg.VAD_FILTER is True
    assert cfg.SENTENCE_MAX_CHUNKS == 2
    assert cfg.SENTENCE_MAX_CHARS == 160
    assert cfg.SILENCE_CLEAR_CHUNKS == 3
    assert cfg.MAX_CHUNK_LAG_S == 3.0
    assert cfg.ENDPOINT_MODE == "vad"
    assert cfg.MIN_SILENCE_MS == 800
    assert cfg.MAX_UTTERANCE_S == 4.0
    assert cfg.VAD_BACKEND == "silero63"


def test_env_overrides_every_knob(load_config):
    cfg = load_config(
        model="small", device="cpu", compute="float16", translator="google",
        engine="whisper", cohere_model="some/model", cohere_mode="verbatim",
        nllb_model="facebook/nllb-200-distilled-1.3B",
        llm_url="http://example.com:9999/v1", llm_model="other-model",
        llm_timeout="2.5", host="0.0.0.0", port="9000", vad="false",
        sent_max_chunks="5", sent_max_chars="80", silence_clear_chunks="7",
        max_lag_s="1.5", endpoint_mode="fixed", min_silence_ms="300",
        max_utterance_s="6.0", vad_backend="firered",
    )
    assert cfg.MODEL_SIZE == "small"
    assert cfg.DEVICE == "cpu"
    assert cfg.COMPUTE_TYPE == "float16"
    assert cfg.TRANSLATOR == "google"
    assert cfg.ENGINE == "whisper"
    assert cfg.COHERE_MODEL == "some/model"
    assert cfg.COHERE_MODE == "verbatim"
    assert cfg.NLLB_MODEL == "facebook/nllb-200-distilled-1.3B"
    assert cfg.LLM_BASE_URL == "http://example.com:9999/v1"
    assert cfg.LLM_MODEL == "other-model"
    assert cfg.LLM_TIMEOUT_S == 2.5
    assert cfg.HOST == "0.0.0.0"
    assert cfg.PORT == 9000
    assert isinstance(cfg.PORT, int)
    assert cfg.VAD_FILTER is False
    assert cfg.SENTENCE_MAX_CHUNKS == 5
    assert cfg.SENTENCE_MAX_CHARS == 80
    assert cfg.SILENCE_CLEAR_CHUNKS == 7
    assert cfg.MAX_CHUNK_LAG_S == 1.5
    assert cfg.ENDPOINT_MODE == "fixed"
    assert cfg.MIN_SILENCE_MS == 300
    assert cfg.MAX_UTTERANCE_S == 6.0
    assert cfg.VAD_BACKEND == "firered"


@pytest.mark.parametrize("raw,want", [
    ("true", True), ("TRUE", True), ("True", True),
    ("1", True), ("yes", True), ("YES", True),
    ("false", False), ("FALSE", False), ("0", False), ("no", False), ("", False),
])
def test_vad_filter_truthiness(load_config, raw, want):
    assert load_config(vad=raw).VAD_FILTER is want


@pytest.mark.parametrize("raw,want", [
    ("SILERO63", "silero63"), ("FireRed", "firered"), ("Bundled", "bundled"),
])
def test_vad_backend_case_folded(load_config, raw, want):
    assert load_config(vad_backend=raw).VAD_BACKEND == want


@pytest.mark.parametrize("raw,want", [("VAD", "vad"), ("Fixed", "fixed")])
def test_endpoint_mode_case_folded(load_config, raw, want):
    assert load_config(endpoint_mode=raw).ENDPOINT_MODE == want


def test_unknown_vad_backend_falls_back(load_config):
    """Review F8: a typo'd backend must not silently pick a random engine."""
    assert load_config(vad_backend="bogus").VAD_BACKEND == "silero63"


def test_unknown_endpoint_mode_falls_back(load_config):
    assert load_config(endpoint_mode="bogus").ENDPOINT_MODE == "fixed"


def test_sample_rate_is_constant(load_config):
    """The extension always sends 16 kHz; no env knob may change it."""
    assert load_config(port="1").SAMPLE_RATE == 16000


def test_llm_key_env_override(monkeypatch):
    """llm_key() reads the env at call time (not import time)."""
    import config as cfg
    monkeypatch.setenv("KAMI_LLM_KEY", "test-key")
    assert cfg.llm_key() == "test-key"


def test_llm_key_returns_string_without_env(monkeypatch):
    import config as cfg
    monkeypatch.delenv("KAMI_LLM_KEY", raising=False)
    assert isinstance(cfg.llm_key(), str)  # file fallback or "" — never raises


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))