import asyncio
import json
import sys
from functools import partial

import httpx
import pytest

from freeai import AsyncFreeAI, FailureKind, FreeAI, OpenRouter, OutputLimitError, StreamInterrupted
from freeai._http import Headers
from freeai._plan import Plan
from freeai._sse import EventReader, is_event_stream

from .conftest import completion, delta, error, ok, sse

ALPHA, BETA = "alpha/one:free", "beta/two:free"


def test_is_event_stream_content_type():
    assert is_event_stream(Headers({})) is False
    assert is_event_stream(Headers({"content-type": ""})) is False
    assert is_event_stream(Headers({"content-type": "   "})) is False
    assert is_event_stream(Headers({"content-type": "application/json"})) is False
    assert is_event_stream(Headers({"content-type": "Text/Event-Stream"})) is True
    assert is_event_stream(Headers({"content-type": "text/event-stream; charset=utf-8"})) is True
    assert is_event_stream(Headers({"content-type": "text/event-stream;charset=utf-8"})) is True


def test_stream_json_without_content_type_yields_text(make_ai, server):
    body = completion("secret")
    server.on(ALPHA, httpx.Response(200, content=json.dumps(body).encode(), headers={}))
    assert "".join(c.text for c in make_ai().stream("hi")) == "secret"


def test_stream_accepts_mixed_case_event_stream_content_type(make_ai, server):
    lines = [f"data: {json.dumps(delta('ok'))}", "data: [DONE]"]
    server.on(
        ALPHA,
        httpx.Response(
            200,
            content=("\n\n".join(lines) + "\n\n").encode(),
            headers={"content-type": "Text/Event-Stream"},
        ),
    )
    assert "".join(c.text for c in make_ai().stream("hi")) == "ok"


def test_stream_yields_text(make_ai, server):
    server.on(ALPHA, sse(delta(role=True), delta("Hel"), delta("lo"), delta(finish="stop")))
    chunks = list(make_ai().stream("hi"))
    assert "".join(c.text for c in chunks) == "Hello"
    assert chunks[-1].finish_reason == "stop"
    assert server.calls[0]["stream"] is True


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_stream_first_token_override_fails_over_despite_heartbeats(asynchronous, override, server, clock, monkeypatch):
    class DelayedAnswer(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __iter__(self):
            clock.now += 3
            yield b": heartbeat\n\n"
            clock.now += 3
            yield sse(delta("late")).content  # another heartbeat, then a valid answer

        async def __aiter__(self):
            for block in self:
                yield block

    server.on(ALPHA, httpx.Response(200, stream=DelayedAnswer(), headers={"content-type": "text/event-stream"}))
    server.on(BETA, sse(delta("on time")))
    monkeypatch.setattr("freeai.providers._request_mixin.EventReader", partial(EventReader, clock=clock))
    attempts = []
    options = {"first_token_timeout": 60, "on_attempt": attempts.append, "strategy": "priority"}
    call = {"first_token_timeout": 5} if override else {}

    async def collect():
        async with server.aclient() as http:
            p = OpenRouter(api_key="k", models=[ALPHA, BETA], async_http_client=http)
            async with AsyncFreeAI(p, **options) as ai:
                return [chunk.text async for chunk in ai.stream("hi", **call)]

    if asynchronous:
        texts = asyncio.run(collect())
    else:
        with server.client() as http:
            p = OpenRouter(api_key="k", models=[ALPHA, BETA], http_client=http)
            with FreeAI(p, **options) as ai:
                texts = [chunk.text for chunk in ai.stream("hi", **call)]
    assert texts == (["on time"] if override else ["late"])
    assert server.models_called == ([ALPHA, BETA] if override else [ALPHA])
    if override:
        assert attempts[0].kind is FailureKind.UNAVAILABLE and "no streamed output within 5s" in attempts[0].message


def test_stream_output_limit_raises_without_failover(make_ai, server):
    server.on(ALPHA, sse(delta(role=True), delta(finish="length")))
    server.on(BETA, sse(delta("ok")))
    with pytest.raises(OutputLimitError, match="max_tokens"):
        list(make_ai().stream("hi", max_tokens=16))
    assert server.models_called == [ALPHA]


def test_stream_reasoning_only_length_raises_output_limit(make_ai, server):
    thinking = {"model": "x", "choices": [{"index": 0, "delta": {"reasoning": "..."}}]}
    server.on(ALPHA, sse(thinking, delta(" \t "), delta(finish="length")))
    server.on(BETA, sse(delta("ok")))
    stream = make_ai().stream("hi", max_tokens=16)
    assert next(stream).reasoning == "..."
    whitespace = next(stream).text
    assert whitespace == " \t " and next(stream).finish_reason == "length"
    with pytest.raises(OutputLimitError, match="max_tokens") as failure:
        next(stream)
    assert server.models_called == [ALPHA]
    if hasattr(sys, "getrefcount"):
        import gc

        before = sys.getrefcount(whitespace)
        del failure
        gc.collect()
        assert sys.getrefcount(whitespace) == before  # the stored error held no reference to the delivered text


@pytest.mark.parametrize("missing_separator", [False, True])
def test_error_event_before_output_fails_over(make_ai, server, missing_separator):
    failing = {
        "error": {"code": 429, "message": "upstream busy", "metadata": {"provider_name": "X"}},
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
    }
    if missing_separator:
        wire = f"data: {json.dumps(delta(role=True))}\nevent: error\ndata: {json.dumps(failing)}\n\n"
        server.on(ALPHA, httpx.Response(200, text=wire, headers={"content-type": "text/event-stream"}))
    else:
        server.on(ALPHA, sse(delta(role=True), failing))
    server.on(BETA, sse(delta("ok"), delta(finish="stop")))
    seen = []
    chunks = list(make_ai(on_attempt=seen.append).stream("hi"))
    assert "".join(c.text for c in chunks) == "ok"
    assert {c.model for c in chunks} == {"x"}
    assert [(a.model, a.kind) for a in seen] == [(ALPHA, FailureKind.RATE_LIMIT), (BETA, None)]


def test_http_error_at_stream_start_fails_over(make_ai, server):
    server.on(ALPHA, error(503, "no provider"))
    server.on(BETA, sse(delta("ok")))
    assert "".join(c.text for c in make_ai().stream("hi")) == "ok"
    assert server.models_called == [ALPHA, BETA]


@pytest.mark.parametrize("partial_output", [False, True])
@pytest.mark.parametrize("ending", ["\n\n", "\ndata: [DONE]\n\n"], ids=["blank-line", "adjacent-done"])
def test_tagged_string_error_preserves_message(make_ai, server, partial_output, ending):
    preamble = f"data: {json.dumps(delta('part'))}\n\n" if partial_output else ""
    wire = preamble + 'event: error\ndata: "backend offline"' + ending
    server.on(ALPHA, httpx.Response(200, text=wire, headers={"content-type": "text/event-stream"}))
    server.on(BETA, sse(delta("backup")))
    seen = []
    with make_ai(on_attempt=seen.append) as ai:
        stream = ai.stream("hi")
        if partial_output:
            assert next(stream).text == "part"
            with pytest.raises(StreamInterrupted) as info:
                next(stream)
            assert info.value.partial_text == "part"
        else:
            assert "".join(chunk.text for chunk in stream) == "backup"
    assert server.models_called == ([ALPHA] if partial_output else [ALPHA, BETA])
    assert seen[0].kind is FailureKind.UNAVAILABLE
    assert "backend offline" in seen[0].message


def test_error_after_output_raises_with_partial_text(make_ai, server):
    failing = {
        "error": {"code": 502, "message": "provider crashed"},
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
    }
    server.on(ALPHA, sse(delta("partial "), delta("answer"), failing))
    received = []
    with pytest.raises(StreamInterrupted) as info:
        for chunk in make_ai().stream("hi"):
            received.append(chunk.text)
    assert info.value.partial_text == "partial answer"
    assert "".join(received) == "partial answer"
    assert server.models_called == [ALPHA]


@pytest.mark.skipif(not hasattr(sys, "getrefcount"), reason="requires observable string reference counts")
def test_settlement_error_does_not_hold_earlier_stream_text(make_ai, server, tmp_path):
    import gc
    import sqlite3
    from contextlib import closing

    from freeai import SQLiteStore

    path = tmp_path / "stream.db"
    server.on(ALPHA, sse(delta("first chunk"), delta("last chunk")), ok("ok"))
    with (
        closing(SQLiteStore(path, timeout=0)) as store,
        closing(sqlite3.connect(path)) as locker,
        make_ai(store=store, openrouter={"models": [ALPHA], "max_concurrency": 1}) as ai,
    ):
        stream = ai.stream("hi")
        first = next(stream).text
        assert next(stream).text == "last chunk"
        locker.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked") as failure:
            next(stream)
        locker.rollback()
        assert ai.chat("again").text == "ok"

    # Dropping the saved traceback must not release a reference to text already delivered.
    before = sys.getrefcount(first)
    del failure
    gc.collect()
    assert sys.getrefcount(first) == before


def test_stream_failure_forwards_chunk_usage(make_ai, server, monkeypatch):
    captured: dict = {}
    original = Plan.failed

    def wrap(self, model, failure, started, snapshots=(), *, usage=None):
        captured["usage"] = usage
        return original(self, model, failure, started, snapshots, usage=usage)

    monkeypatch.setattr(Plan, "failed", wrap)
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    failing = {
        "error": {"code": 502, "message": "provider crashed"},
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
    }
    server.on(ALPHA, sse({**delta("partial"), "usage": usage}, failing))
    with pytest.raises(StreamInterrupted):
        list(make_ai().stream("hi"))
    assert captured["usage"] == usage


def test_empty_stream_fails_over(make_ai, server):
    server.on(ALPHA, sse(delta(role=True), delta(finish="stop")))
    server.on(BETA, sse(delta("ok")))
    assert "".join(c.text for c in make_ai().stream("hi")) == "ok"


def test_whitespace_only_stream_fails_over(make_ai, server):
    from freeai.types import StreamChunk

    assert StreamChunk(text="  \n", provider="p", model="m").has_output is False
    assert StreamChunk(text="", reasoning="  \n", provider="p", model="m").has_output is False
    server.on(ALPHA, sse(delta(role=True), delta("  \n"), delta(finish="stop")))
    server.on(BETA, sse(delta("ok"), delta(finish="stop")))
    assert "".join(c.text for c in make_ai().stream("hi")) == "ok"
    assert server.models_called == [ALPHA, BETA]


def test_whitespace_only_reasoning_stream_fails_over(make_ai, server):
    thinking = {"model": "x", "choices": [{"index": 0, "delta": {"reasoning": "  \n"}}]}
    server.on(ALPHA, sse(delta(role=True), thinking, delta(finish="stop")))
    server.on(BETA, sse(delta("ok"), delta(finish="stop")))
    assert "".join(c.text for c in make_ai().stream("hi")) == "ok"
    assert server.models_called == [ALPHA, BETA]


def test_reasoning_only_stop_stream_fails_over_like_chat(make_ai, server):
    thinking = {"model": "x", "choices": [{"index": 0, "delta": {"reasoning": "think"}}]}
    server.on(ALPHA, sse(thinking, delta(finish="stop")))
    server.on(BETA, sse(delta("ok"), delta(finish="stop")))
    chunks = list(make_ai().stream("hi"))
    assert "".join(c.text for c in chunks) == "ok"
    assert server.models_called == [ALPHA, BETA]


def test_stream_keeps_wire_served_model_across_model_less_events(make_ai, server):
    content = {"model": "real/served:free", "choices": [{"index": 0, "delta": {"content": "hi"}}]}
    finish = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    seen = []
    server.on(ALPHA, sse(content, finish))
    chunks = list(make_ai(on_attempt=seen.append).stream("hi"))
    assert [c.model for c in chunks] == ["real/served:free", "real/served:free"]
    assert seen[-1].served_model == "real/served:free"


def test_empty_string_wire_model_does_not_poison_sticky(make_ai, server):
    server.on(
        ALPHA,
        sse(
            {"model": "", "choices": [{"index": 0, "delta": {"content": "a"}}]},
            {"choices": [{"index": 0, "delta": {"content": "b"}, "finish_reason": "stop"}]},
        ),
    )
    assert [c.model for c in make_ai().stream("hi")] == [ALPHA, ALPHA]


def test_stream_validates_arguments_eagerly(make_ai):
    with pytest.raises(TypeError):
        make_ai().stream("hi", stream=True)
