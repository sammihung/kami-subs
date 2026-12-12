"""Tests for the translation layer: dispatch, NLLB/Google/LLM paths, circuit
breaker, and the transcript-filter helpers.

Everything external is faked: no network, no NLLB weights, no LLM server.
Covers the ASR+translation pipeline half that the old suite's docstring
listed as NOT covered.
"""
import sys
import types
import time
from types import SimpleNamespace

import pytest

import server


# --------------------------------------------------------- circuit breaker --
@pytest.fixture
def breaker_reset():
    server._llm_fail_streak = 0
    server._llm_disabled_until = 0.0
    yield
    server._llm_fail_streak = 0
    server._llm_disabled_until = 0.0


# ------------------------------------------------------------- translate() --
def test_translate_none_passthrough(monkeypatch):
    monkeypatch.setattr(server, "TRANSLATOR", "none")
    assert server.translate("hello", "en", "ar") == "hello"


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_translate_blank_passthrough(monkeypatch, text):
    monkeypatch.setattr(server, "TRANSLATOR", "llm")

    def boom(*a, **k):
        raise AssertionError("translator must not run on blank input")

    monkeypatch.setattr(server, "_translate_llm", boom)
    assert server.translate(text, "en", "ar") == text


def test_translate_same_language_passthrough(monkeypatch):
    monkeypatch.setattr(server, "TRANSLATOR", "nllb")

    def boom(*a, **k):
        raise AssertionError("translator must not run when src == tgt")

    monkeypatch.setattr(server, "_translate_nllb", boom)
    assert server.translate("hello", "en", "en") == "hello"


def test_translate_llm_success(monkeypatch):
    monkeypatch.setattr(server, "TRANSLATOR", "llm")
    seen = []

    def fake_llm(t, s, g, c=""):
        seen.append((t, s, g, c))
        return "مرحبا"

    monkeypatch.setattr(server, "_translate_llm", fake_llm)
    monkeypatch.setattr(server, "_translate_nllb",
                        lambda *a: pytest.fail("NLLB must not run on LLM success"))
    assert server.translate("hello", "en", "ar", "prev line") == "مرحبا"
    assert seen == [("hello", "en", "ar", "prev line")]


def test_llm_request_disables_thinking(monkeypatch):
    """The local Qwen4 model burns its token budget on reasoning_content;
    thinking left on makes longer lines come back empty. The request must
    ask for thinking off (chat_template_kwargs) so content survives."""
    monkeypatch.setattr(server, "_LLM_CLIENT", None)
    captured = {}

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "مرحبا"}}]}

    class FakeClient:
        def post(self, url, json):
            captured["url"] = url
            captured["payload"] = json
            return FakeResp()

    monkeypatch.setattr(server, "_LLM_CLIENT", FakeClient())
    assert server._llm_request("hello", "en", "ar") == "مرحبا"
    assert captured["url"] == "/chat/completions"
    assert captured["payload"]["chat_template_kwargs"] == {"enable_thinking": False}
    monkeypatch.setattr(server, "_LLM_CLIENT", None)


def test_translate_llm_failure_falls_back_to_nllb(monkeypatch):
    monkeypatch.setattr(server, "TRANSLATOR", "llm")

    def broken(*a, **k):
        raise RuntimeError("server busy")

    monkeypatch.setattr(server, "_translate_llm", broken)
    monkeypatch.setattr(server, "_translate_nllb", lambda t, s, g: "NLLB:" + t)
    assert server.translate("hello", "en", "ar") == "NLLB:hello"


def test_translate_all_backends_fail_returns_original(monkeypatch):
    """A translation outage must never kill the caption stream."""
    monkeypatch.setattr(server, "TRANSLATOR", "llm")

    def broken(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(server, "_translate_llm", broken)
    monkeypatch.setattr(server, "_translate_nllb", broken)
    assert server.translate("hello", "en", "ar") == "hello"


def test_translate_nllb_direct(monkeypatch):
    monkeypatch.setattr(server, "TRANSLATOR", "nllb")
    monkeypatch.setattr(server, "_translate_nllb", lambda t, s, g: "NLLB:" + t)
    assert server.translate("hi", "en", "ar") == "NLLB:hi"


def test_translate_google_direct(monkeypatch):
    monkeypatch.setattr(server, "TRANSLATOR", "google")
    monkeypatch.setattr(server, "_translate_google", lambda t, s, g: "G:" + t)
    assert server.translate("hi", "en", "ar") == "G:hi"


def test_translate_unknown_backend_passthrough(monkeypatch):
    monkeypatch.setattr(server, "TRANSLATOR", "bogus")
    assert server.translate("hi", "en", "ar") == "hi"


# --------------------------------------------------------- _translate_nllb --
class FakeNllbTokenizer:
    def __init__(self):
        self.src_lang = "<unset>"
        self.decode_calls = []

    def encode(self, text):
        return [1, 2, 3]

    def convert_ids_to_tokens(self, ids):
        return ["tok1", "tok2"]

    def convert_tokens_to_ids(self, tokens):
        return list(range(len(tokens)))

    def decode(self, ids, skip_special_tokens=True):
        self.decode_calls.append((list(ids), skip_special_tokens))
        return "<" + ",".join(str(i) for i in ids) + ">"


class FakeNllbTranslator:
    def __init__(self, hypothesis):
        self.hypothesis = hypothesis
        self.batches = []

    def translate_batch(self, batch, target_prefix=None, beam_size=None,
                        max_decoding_length=None):
        self.batches.append({
            "batch": batch, "target_prefix": target_prefix,
            "beam_size": beam_size, "max_decoding_length": max_decoding_length,
        })
        return [SimpleNamespace(hypotheses=[self.hypothesis])]


@pytest.fixture
def nllb(monkeypatch):
    """Install a fake NLLB bundle; returns (translator, tokenizer, google_spy)."""
    tokenizer = FakeNllbTokenizer()
    translator = FakeNllbTranslator(["arb_Arab", "A", "B"])
    monkeypatch.setattr(server, "_get_nllb", lambda: (translator, tokenizer))
    google = []
    monkeypatch.setattr(server, "_translate_google",
                        lambda t, s, g: google.append((t, s, g)) or "GOOGLE:" + t)
    return translator, tokenizer, google


def test_nllb_happy_path(nllb):
    translator, tokenizer, _ = nllb
    out = server._translate_nllb("hello", "en", "ar")
    assert tokenizer.src_lang == "eng_Latn"
    assert translator.batches == [{
        "batch": [["tok1", "tok2"]],
        "target_prefix": [["arb_Arab"]],
        "beam_size": 1,
        "max_decoding_length": 256,
    }]
    # target-lang tag stripped, remainder decoded with specials skipped
    assert tokenizer.decode_calls == [([0, 1], True)]
    assert out == "<0,1>"


def test_nllb_auto_source_sets_no_tag(nllb):
    _, tokenizer, _ = nllb
    server._translate_nllb("hello", "auto", "ar")
    assert tokenizer.src_lang == "<unset>"


def test_nllb_unmapped_target_falls_back_to_google(nllb):
    translator, _, google = nllb
    out = server._translate_nllb("hello", "en", "zz")
    assert google == [("hello", "en", "zz")]
    assert out == "GOOGLE:hello"
    assert translator.batches == []  # no model work wasted


def test_nllb_missing_bundle_falls_back_to_google(monkeypatch):
    google = []
    monkeypatch.setattr(server, "_get_nllb", lambda: None)
    monkeypatch.setattr(server, "_translate_google",
                        lambda t, s, g: google.append((t, s, g)) or "GOOGLE:" + t)
    assert server._translate_nllb("hello", "en", "ar") == "GOOGLE:hello"


def test_nllb_does_not_strip_without_tag(nllb):
    translator, tokenizer, _ = nllb
    translator.hypothesis = ["A"]
    out = server._translate_nllb("hello", "en", "ar")
    assert tokenizer.decode_calls == [([0], True)]
    assert out == "<0>"


# -------------------------------------------------------- _translate_google --
@pytest.fixture
def google(monkeypatch):
    """Fake deep_translator module; returns the (source, target) call log."""
    calls = []

    class FakeGoogleTranslator:
        def __init__(self, source=None, target=None):
            calls.append((source, target))

        def translate(self, text):
            return "G<" + text + ">"

    mod = types.ModuleType("deep_translator")
    mod.GoogleTranslator = FakeGoogleTranslator
    monkeypatch.setitem(sys.modules, "deep_translator", mod)
    return calls


@pytest.mark.parametrize("src,tgt,want", [
    ("zh", "ar", ("zh-CN", "ar")),
    ("zh-TW", "ar", ("zh-TW", "ar")),
    ("zh-CN", "zh-TW", ("zh-CN", "zh-TW")),
    ("en", "ar", ("en", "ar")),
    ("auto", "ar", ("auto", "ar")),
    ("", "ar", ("auto", "ar")),
    (None, "ar", ("auto", "ar")),
    ("xx", "yy", ("xx", "yy")),  # unknown codes pass through untouched
])
def test_google_language_mapping(google, src, tgt, want):
    assert server._translate_google("hi", src, tgt) == "G<hi>"
    assert google == [want]


# ----------------------------------------------------------- _llm_request --
class FakeLLMResponse:
    def __init__(self, content, status_error=None):
        self.content = content
        self.status_error = status_error

    def raise_for_status(self):
        if self.status_error is not None:
            raise self.status_error

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


class FakeLLMClient:
    def __init__(self, content="translated", status_error=None):
        self.content = content
        self.status_error = status_error
        self.posts = []  # (path, json payload)

    def post(self, path, json=None):
        self.posts.append((path, json))
        return FakeLLMResponse(self.content, self.status_error)


@pytest.fixture
def llm_client(monkeypatch):
    def make(content="translated", status_error=None):
        client = FakeLLMClient(content, status_error)
        monkeypatch.setattr(server, "_LLM_CLIENT", client)
        return client
    return make


def test_llm_request_payload_and_parsing(llm_client):
    client = llm_client(content="  مرحبا  ")
    out = server._llm_request("hello world", "en", "ar")
    assert out == "مرحبا"  # stripped
    path, payload = client.posts[0]
    assert path == "/chat/completions"
    assert payload["model"] == server.LLM_MODEL
    assert payload["temperature"] == 0
    assert payload["max_tokens"] == 300
    assert payload["stream"] is False
    system, user = payload["messages"]
    assert system["role"] == "system"
    assert "from English into Arabic" in system["content"]
    assert user == {"role": "user", "content": "hello world"}


def test_llm_request_auto_source_language_name(llm_client):
    client = llm_client()
    server._llm_request("hi", "auto", "ar")
    system = client.posts[0][1]["messages"][0]["content"]
    assert "from the source language into Arabic" in system


def test_llm_request_target_language_names(llm_client):
    client = llm_client()
    server._llm_request("hi", "en", "zh-TW")
    assert "Traditional Chinese" in client.posts[0][1]["messages"][0]["content"]
    server._llm_request("hi", "en", "zh-CN")
    assert "Simplified Chinese" in client.posts[1][1]["messages"][0]["content"]
    server._llm_request("hi", "en", "zz")  # unmapped -> raw code
    assert "into zz" in client.posts[2][1]["messages"][0]["content"]


def test_llm_request_context_variant(llm_client):
    client = llm_client()
    server._llm_request("time subtitles", "en", "ar", context="testing real")
    system, user = client.posts[0][1]["messages"]
    assert "streaming" in system["content"].lower()
    assert "Preceding line" in user["content"]
    assert "testing real" in user["content"]
    assert "Current line to translate:" in user["content"]
    assert "time subtitles" in user["content"]


@pytest.mark.parametrize("content", ["", "   ", None])
def test_llm_request_empty_response_raises(llm_client, content):
    llm_client(content=content)
    with pytest.raises(ValueError, match="empty LLM response"):
        server._llm_request("hi", "en", "ar")


def test_llm_request_http_error_propagates(llm_client):
    llm_client(status_error=RuntimeError("500 server error"))
    with pytest.raises(RuntimeError, match="500"):
        server._llm_request("hi", "en", "ar")


# ------------------------------------------------- circuit breaker behaviour --
def test_circuit_opens_after_three_failures(breaker_reset, monkeypatch):
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise RuntimeError("connection refused")

    monkeypatch.setattr(server, "_llm_request", fail)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="connection refused"):
            server._translate_llm("hi", "en", "ar")
    assert len(calls) == 3
    assert server._llm_disabled_until > time.monotonic()
    assert server._llm_fail_streak == 0  # reset when the breaker trips

    with pytest.raises(RuntimeError, match="llm circuit open"):
        server._translate_llm("hi", "en", "ar")
    assert len(calls) == 3  # breaker short-circuits without touching the server


def test_circuit_success_resets_streak(breaker_reset, monkeypatch):
    calls = []

    def flaky(t, s, g, c=""):
        calls.append(1)
        if len(calls) <= 2:
            raise RuntimeError("busy")
        return "ok"

    monkeypatch.setattr(server, "_llm_request", flaky)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            server._translate_llm("hi", "en", "ar")
    assert server._llm_fail_streak == 2
    assert server._translate_llm("hi", "en", "ar") == "ok"
    assert server._llm_fail_streak == 0
    assert server._llm_disabled_until == 0.0  # never tripped


def test_circuit_recovers_after_expiry(breaker_reset, monkeypatch):
    monkeypatch.setattr(server, "_llm_request", lambda t, s, g, c="": "ok")
    server._llm_disabled_until = time.monotonic() - 1.0  # window elapsed
    assert server._translate_llm("hi", "en", "ar") == "ok"


# --------------------------------------------------- transcript filtering --
@pytest.mark.parametrize("text", [
    "ترجمة موقع xxx.com",
    "ترجمة وتعديل فلان",
    "Subtitles by Amara.org community",
    "Captions by john",
    "transcript by the fansub team",
    "thanks for watching!",
    "Please subscribe",
    "www.amara.org",
    "https://addic7ed.com/show/1",
    "example.com",
    "شكرا للمشاهدة",
    "[Music]",
    "♪♪♪",
    "  Subtitles by amara.org  ",
])
def test_hallucination_detected(text):
    assert server.looks_like_hallucination(text) is True


@pytest.mark.parametrize("text", [
    "",
    "   ",
    "The news from cnn.com today",       # genuine site mention inside a sentence
    "Hello world",
    "السلام عليكم",
    "I translated the document yesterday",
    "Music is my life",
])
def test_real_text_not_flagged(text):
    assert server.looks_like_hallucination(text) is False


@pytest.mark.parametrize("text", [
    "hello.", "wait?!", "你好。", "؟", "،", "done;", "hello. ", "a:", "…",
])
def test_ends_sentence_true(text):
    assert server.ends_sentence(text) is True


@pytest.mark.parametrize("text", [
    "hello", "", "hello, world", "the man", "123",
])
def test_ends_sentence_false(text):
    assert server.ends_sentence(text) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))