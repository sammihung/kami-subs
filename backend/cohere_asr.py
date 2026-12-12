"""Cohere Transcribe 2 Nano engine (transformers >= 5.27, Apache 2.0).

Drop-in alternative to the faster-whisper path in server.transcribe_chunk():
450M-parameter Conformer encoder-decoder, 14 languages (en, ja, zh, ar, ...),
word-level timestamps, 0.61% hallucination rate on non-speech (HushBench).

Caller contract (same shape as the whisper path):
    transcribe(pcm_int16, language) -> (text, lang_label)

Differences the server must respect:
  * Auto language detection (language=None) does NOT return a predicted label
    (upstream README), so lang_label echoes the requested language or "auto".
  * No built-in VAD or hallucination thresholds — chunks come from the
    server's VAD/sentence accumulator, and this model rarely hallucinates on
    silence anyway (0.61% vs whisper's fansub-credit problem).
  * Audio longer than 35 s is auto-split at quiet points upstream; our VAD
    chunks are far shorter, so that path never triggers in practice.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger("kami-subs.cohere")

_model = None
_processor = None
_resolved_device: Optional[str] = None


def get_engine():
    """Lazy-load processor + model once per process.

    Returns (model, processor, device). Loads fp32 then casts to bf16/fp16 on
    CUDA — avoids torch_dtype/dtype kwarg naming drift across transformers
    v5 releases (the README quickstart casts the same way).
    """
    global _model, _processor, _resolved_device
    if _model is not None:
        return _model, _processor, _resolved_device
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from config import COHERE_MODEL, DEVICE

    want_cuda = DEVICE in ("cuda", "auto") and torch.cuda.is_available()
    dev = "cuda" if want_cuda else "cpu"
    log.info("loading cohere engine model=%s device=%s", COHERE_MODEL, dev)
    _processor = AutoProcessor.from_pretrained(COHERE_MODEL)
    _model = AutoModelForSpeechSeq2Seq.from_pretrained(COHERE_MODEL).to(dev)
    if want_cuda:
        _model = _model.to(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    else:
        log.warning("cohere engine on CPU — captions may lag; use a GPU when possible")
    _model.eval()
    _resolved_device = dev
    log.info("cohere engine ready on %s (dtype=%s)", dev, next(_model.parameters()).dtype)
    return _model, _processor, _resolved_device


def transcribe(pcm_int16: np.ndarray, language: Optional[str],
               mode: Optional[str] = None) -> tuple[str, str]:
    """Transcribe one 16 kHz mono int16 chunk. Returns (text, lang_label)."""
    import torch

    from config import COHERE_MODE

    model, processor, _dev = get_engine()
    audio = pcm_int16.astype(np.float32) / 32768.0
    inputs = processor.apply_transcription_request(
        audio,
        language=language,
        transcript_mode=mode or COHERE_MODE,
    )
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    text = processor.decode(outputs, skip_special_tokens=True)[0].strip()
    return text, (language or "auto")
