import json

from arc_llama.stream_metrics import StreamMetricsObserver, generation_rate


def event(data):
    return b"data: " + json.dumps(data).encode() + b"\r\n\r\n"


def test_ttft_ignores_role_and_handles_split_network_events():
    observer = StreamMetricsObserver()
    observer.feed(event({"choices": [{"delta": {"role": "assistant"}}]}), 1)
    assert observer.first_token_at is None
    data = event({"choices": [{"delta": {"content": "hello"}}]})
    observer.feed(data[:17], 2)
    assert observer.first_token_at is None
    observer.feed(data[17:], 3)
    assert observer.first_token_at == 3
    observer.feed(event({"choices": [{"delta": {"content": " again"}}]}), 4)
    assert observer.first_token_at == 3


def test_generation_speed_requires_backend_generation_timing():
    assert generation_rate({"usage": {"completion_tokens": 100}}) is None
    assert generation_rate({"timings": {"predicted_n": 100, "predicted_ms": 2000}}) == 50
    assert generation_rate({"timings": {"predicted_per_second": float("inf")}}) is None
    observer = StreamMetricsObserver()
    data = event({"timings": {"predicted_per_second": 42.0}})
    for byte in data:
        observer.feed(bytes([byte]), 5)
    assert observer.generation_tok_s == 42


def test_oversized_or_bad_event_cannot_grow_buffer_or_poison_next_event():
    observer = StreamMetricsObserver(max_line_bytes=128)
    observer.feed(b"data: " + b"x" * 10000, 1)
    assert len(observer._pending) <= 128
    observer.feed(b"\ndata: broken\n\n", 2)
    observer.feed(event({"choices": [{"delta": {"reasoning_content": "hmm"}}]}), 3)
    assert observer.first_token_at == 3


def test_proxy_records_split_sse_without_changing_bytes_or_leaking_slot(monkeypatch):
    from fastapi.testclient import TestClient
    from test_server import FakeAsyncClient, FakeRouter, FakeUpstreamManager, FakeUpstreamStream

    import arc_llama.server as server_mod
    from arc_llama.config import Config
    from arc_llama.router import ModelTimings

    payload = event({"choices": [{"delta": {"role": "assistant"}}]})
    payload += event({"choices": [{"delta": {"content": "hello"}}]})
    payload += event({"usage": {"completion_tokens": 10}, "timings": {"predicted_per_second": 25}})
    payload += b"data: [DONE]\n\n"

    class MeasuredRouter(FakeRouter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.timings = ModelTimings()

    class SplitStream(FakeUpstreamStream):
        async def aiter_raw(self):
            for offset in range(0, len(payload), 7):
                yield payload[offset : offset + 7]

    class SplitClient(FakeAsyncClient):
        async def send(self, request, stream=False):
            self.last_stream = SplitStream()
            return self.last_stream

    monkeypatch.setattr(server_mod, "Router", MeasuredRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", SplitClient)
    app = server_mod.create_app(Config(), plugins=[])
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions", json={"model": "qwen", "stream": True, "messages": []}
        )
        assert response.content == payload
        assert app.state.router.inflight == 0
        summary = app.state.router.timings.snapshot()["models"]["qwen"]
        assert summary["ttft"]["count"] == 1
        assert summary["generation_tok_s"]["last_tok_s"] == 25
        assert summary["model_wait"]["count"] == 1


def test_stream_estimate_uses_usage_chunk_when_timings_missing():
    observer = StreamMetricsObserver()
    observer.feed(event({"choices": [{"delta": {"content": "hello"}}]}), 1.0)
    observer.feed(event({"choices": [{"delta": {"content": " world"}}]}), 1.5)
    observer.feed(event({"usage": {"prompt_tokens": 120, "completion_tokens": 10}}), 2.0)
    assert observer.generation_tok_s is None
    assert observer.prompt_tokens == 120
    assert observer.completion_tokens == 10
    assert observer.estimated_generation_rate() == 20.0


def test_stream_estimate_omitted_without_usage_on_multitoken_chunks():
    """Multi-token SSE chunks without usage must not produce a bogus chunk-rate speed."""
    observer = StreamMetricsObserver()
    observer.feed(event({"choices": [{"delta": {"content": "one two three four five"}}]}), 1.0)
    observer.feed(event({"choices": [{"delta": {"content": "six seven eight nine ten"}}]}), 1.2)
    observer.feed(event({"choices": [{"delta": {"content": "eleven twelve"}}]}), 1.4)
    assert observer.generation_tok_s is None
    assert observer.completion_tokens is None
    assert observer.estimated_generation_rate() is None


def test_exact_timings_suppress_wall_clock_estimate():
    observer = StreamMetricsObserver()
    observer.feed(event({"choices": [{"delta": {"content": "a"}}]}), 1.0)
    observer.feed(event({"choices": [{"delta": {"content": "b"}}]}), 1.5)
    observer.feed(event({"usage": {"completion_tokens": 10}, "timings": {"predicted_per_second": 42.0}}), 2.0)
    assert observer.generation_tok_s == 42.0
    assert observer.generation_tok_s_estimated is False
    assert observer.estimated_generation_rate() is None


def test_stream_estimate_omitted_when_answer_arrives_at_once():
    """An instant flush has no measurable decode window and must not invent 300k+ tok/s."""
    observer = StreamMetricsObserver()
    observer.feed(event({"choices": [{"delta": {"content": "hello"}}]}), 1.000)
    observer.feed(event({"choices": [{"delta": {"content": " world"}}]}), 1.001)
    observer.feed(event({"usage": {"prompt_tokens": 50, "completion_tokens": 50}}), 1.002)
    assert observer.estimated_generation_rate() is None


def test_proxy_keeps_estimated_speed_separate_from_measured(monkeypatch):
    import asyncio

    from fastapi.testclient import TestClient
    from test_server import FakeAsyncClient, FakeRouter, FakeUpstreamManager, FakeUpstreamStream

    import arc_llama.server as server_mod
    from arc_llama.config import Config
    from arc_llama.router import ModelTimings

    payload = event({"choices": [{"delta": {"content": "hello"}}]})
    payload += event({"choices": [{"delta": {"content": " world"}}]})
    payload += event({"usage": {"prompt_tokens": 50, "completion_tokens": 10}})
    payload += b"data: [DONE]\n\n"

    class MeasuredRouter(FakeRouter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.timings = ModelTimings()

    class SplitStream(FakeUpstreamStream):
        async def aiter_raw(self):
            for idx, offset in enumerate(range(0, len(payload), 16)):
                if idx == 4:
                    # Windows time.monotonic() ticks in ~15.625ms steps, so 0.06s can round below MIN_ESTIMATE_ELAPSED_S (0.05s).
                    await asyncio.sleep(0.12)
                yield payload[offset : offset + 16]

    class SplitClient(FakeAsyncClient):
        async def send(self, request, stream=False):
            self.last_stream = SplitStream()
            return self.last_stream

    monkeypatch.setattr(server_mod, "Router", MeasuredRouter)
    monkeypatch.setattr(server_mod, "UpstreamManager", FakeUpstreamManager)
    monkeypatch.setattr(server_mod.httpx, "AsyncClient", SplitClient)
    app = server_mod.create_app(Config(), plugins=[])
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions", json={"model": "qwen", "stream": True, "messages": []}
        )
        assert b"data: [DONE]" in response.content
        summary = app.state.router.timings.snapshot()["models"]["qwen"]
        assert "generation_tok_s" not in summary
        assert "generation_tok_s_estimated" in summary
