#!/usr/bin/env python3
"""Tests for negotiated model selection in app.py (mocked list).

gradio is stubbed: negotiation logic must be testable without the UI stack.
Run: python3 test_model_negotiation.py  (or pytest)
"""
import os
import sys
import types

from unittest.mock import MagicMock
sys.modules.setdefault("gradio", MagicMock())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.pop("GEMINI_API_KEY", None)
import app  # noqa: E402

FAKE_MODELS = [
    # non-chat modalities / other families / aliases: must be excluded
    {"name": "models/gemini-9-picture-image", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 32768, "outputTokenLimit": 32768},
    {"name": "models/gemini-9-voice-tts", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 8192, "outputTokenLimit": 16384},
    {"name": "models/gemini-9-hear-transcribe", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 98304, "outputTokenLimit": 32768},
    {"name": "models/gemini-chat-latest", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 1048576, "outputTokenLimit": 65536},
    {"name": "models/other-family-1", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 1048576, "outputTokenLimit": 65536},
    {"name": "models/gemini-9-embed-only", "supportedGenerationMethods": ["embedContent"], "inputTokenLimit": 2048, "outputTokenLimit": 1},
    # real chat candidates at different context sizes
    {"name": "models/gemini-9-small", "supportedGenerationMethods": ["generateContent", "countTokens"], "inputTokenLimit": 131072, "outputTokenLimit": 8192},
    {"name": "models/gemini-9-big", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 1048576, "outputTokenLimit": 65536},
    {"name": "models/gemini-9-tiny", "supportedGenerationMethods": ["generateContent"], "inputTokenLimit": 32768, "outputTokenLimit": 1024},
]


def test_ranking_and_filters(rank):
    # floor 131072 in / 8192 out: only small + big clear it, smallest first
    assert rank(FAKE_MODELS, 131072, 8192) == ["gemini-9-small", "gemini-9-big"]
    # no floor: all chat candidates, smallest sufficient context first
    assert rank(FAKE_MODELS) == ["gemini-9-tiny", "gemini-9-small", "gemini-9-big"]
    # impossible floor: empty, not a hardcoded fallback
    assert rank(FAKE_MODELS, 10**9, 0) == []
    assert rank([]) == [] and rank(None) == []
    print("ranking/filters ok")


def test_negotiated_models():
    app.fetch_gemini_models = lambda key: FAKE_MODELS
    app._MODEL_CACHE.update(models=None, fetched_at=0.0)
    got = app.negotiated_models("k", pins=("operator-pin",),
                                min_input_tokens=app.MIN_INPUT_TOKENS,
                                min_output_tokens=app.MIN_OUTPUT_TOKENS)
    assert got == ["operator-pin", "gemini-9-small", "gemini-9-big"], got
    print("negotiated list ok")


if __name__ == "__main__":
    test_ranking_and_filters(app.rank_gemini_models)
    test_negotiated_models()
    print("all tests passed")
