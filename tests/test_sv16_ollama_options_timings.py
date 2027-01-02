"""Tests for SV16: Ollama stream usage, nanosecond timings, and documented options."""

from __future__ import annotations

import asyncio
import json

import pytest
from starlette.responses import Response, StreamingResponse

from arc_llama.server import _ollama_timings, _ollama_to_openai, _openai_response_as_ollama


@pytest.mark.parametrize("generate", [False, True])
def test_stream_requests_include_usage_non_stream_omits(generate: bool) -> None:
    kwargs = {"generate": generate}
    msgs = [{"role": "user", "content": "hi"}]
    streamed = _ollama_to_openai({"model": "demo", "stream": True}, messages=msgs, **kwargs)
    assert streamed["stream_options"] == {"include_usage": True}

    default_stream = _ollama_to_openai({"model": "demo"}, messages=msgs, **kwargs)
    assert default_stream["stream_options"] == {"include_usage": True}

    plain = _ollama_to_openai({"model": "demo", "stream": False}, messages=msgs, **kwargs)
    assert "stream_options" not in plain


def test_documented_ollama_options_forward_or_ignore_and_unknown_still_400() -> None:
    options = {
        "temperature": 0.4,
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "seed": 7,
        "stop": ["END"],
        "num_predict": 64,
        "repeat_penalty": 1.1,
        "repeat_last_n": 128,
        "presence_penalty": 0.2,
        "frequency_penalty": 0.3,
        "typical_p": 0.95,
        # Load/runtime options owned by Arc Llama
        "num_ctx": 8192,
        "num_batch": 512,
        "num_gpu": 99,
        "main_gpu": 0,
        "num_thread": 8,
        "numa": False,
        "low_vram": False,
        "f16_kv": True,
        "logits_all": False,
        "vocab_only": False,
        "use_mmap": True,
        "use_mlock": False,
        "num_gqa": 1,
        # Documented options with no match here
        "num_keep": 4,
        "penalize_newline": True,
        "mirostat": 2,
        "mirostat_tau": 5.0,
        "mirostat_eta": 0.1,
        "tfs_z": 1.0,
        "draft_num_predict": 8,
        "rope_frequency_base": 10000.0,
        "rope_frequency_scale": 1.0,
        "embedding_only": False,
    }
    payload = _ollama_to_openai(
        {"model": "demo", "stream": False, "options": options},
        messages=[{"role": "user", "content": "hi"}],
    )
    assert payload["repeat_last_n"] == 128
    assert payload["presence_penalty"] == 0.2
    assert payload["frequency_penalty"] == 0.3
    assert payload["typical_p"] == 0.95
    assert payload["repeat_penalty"] == 1.1
    assert payload["max_tokens"] == 64
    for ignored in (
        "num_keep",
        "penalize_newline",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
        "tfs_z",
        "draft_num_predict",
        "rope_frequency_base",
        "rope_frequency_scale",
        "embedding_only",
    ):
        assert ignored not in payload

    with pytest.raises(ValueError, match="unknown_sampling"):
        _ollama_to_openai(
            {"model": "demo", "options": {"unknown_sampling": 1}},
            messages=[{"role": "user", "content": "hi"}],
        )


def test_non_stream_and_stream_emit_nanosecond_timings_and_counts() -> None:
    payload = {
        "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 120},
        "timings": {
            "prompt_ms": 1500.0,
            "predicted_ms": 4000.0,
            "load_ms": 250.0,
            "total_ms": 6000.0,
            "prompt_n": 1,
            "predicted_n": 2,
        },
    }
    resp = _openai_response_as_ollama(Response(json.dumps(payload).encode()), "demo", generate=False)
    body = json.loads(resp.body)
    assert body["prompt_eval_count"] == 900
    assert body["eval_count"] == 120
    assert body["load_duration"] == 250_000_000
    assert body["prompt_eval_duration"] == 1_500_000_000
    assert body["eval_duration"] == 4_000_000_000
    assert body["total_duration"] == 6_000_000_000

    async def source():
        yield (
            b'data: {"choices":[{"delta":{"content":"hi"}}],'
            b'"timings":{"load_ms":250.0,"prompt_ms":500.5}}\n\n'
        )
        yield (
            b'data: {"choices":[],"usage":{"prompt_tokens":900,"completion_tokens":120},'
            b'"timings":{"predicted_ms":2000.0}}\n\n'
        )
        yield b"data: [DONE]\n\n"

    streamed = _openai_response_as_ollama(StreamingResponse(source()), "demo", generate=False)

    async def collect():
        return b"".join([chunk async for chunk in streamed.body_iterator])  # type: ignore[attr-defined]

    lines = [json.loads(line) for line in asyncio.run(collect()).splitlines()]
    final = lines[-1]
    assert final["done"] is True
    assert final["prompt_eval_count"] == 900
    assert final["eval_count"] == 120
    assert final["load_duration"] == 250_000_000
    assert final["prompt_eval_duration"] == 500_500_000
    assert final["eval_duration"] == 2_000_000_000
    assert final["total_duration"] == 2_750_500_000


def test_timings_fallback_counts_and_invalid_values_ignored() -> None:
    assert _ollama_timings({"timings": {"prompt_n": 42, "predicted_n": 13}}) == {
        "prompt_eval_count": 42,
        "eval_count": 13,
    }
    assert _ollama_timings({"usage": {"timings": {"prompt_ms": 10.0}}}) == {
        "prompt_eval_duration": 10_000_000,
    }
    assert (
        _ollama_timings(
            {
                "timings": {
                    "prompt_ms": float("nan"),
                    "predicted_ms": -5.0,
                    "load_ms": True,
                    "total_ms": float("inf"),
                    "prompt_n": True,
                    "predicted_n": -1,
                }
            }
        )
        == {}
    )
    assert _ollama_timings({"timings": {"prompt_ms": 1e305, "predicted_ms": 10**400}}) == {}
