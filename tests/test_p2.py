"""P2 surfaces: aliases, the OpenAI-shaped facade, the local proxy (real socket), CLI, OTel mapping."""

import asyncio
import json
import logging
import threading
from contextlib import ExitStack, closing, redirect_stdout
from http.client import HTTPConnection
from io import StringIO

import httpx
import pytest

from freeai import ExhaustedError, FailureKind, FreeAI, OpenRouter, Provider
from freeai import server as server_module
from freeai.__main__ import main
from freeai.aio import AsyncFreeAI
from freeai.compat import AsyncOpenAI, OpenAI, parse_model
from freeai.otel import attempt_attributes
from freeai.server import MAX_BODY_BYTES, ProxyServer
from freeai.types import Attempt, StreamChunk

from .conftest import ALPHA_MODELS, FakeServer, delta, error, ok, sse

ALPHA, BETA = "alpha/one:free", "beta/two:free"


def plain(server: FakeServer, models, api_key: str = "k") -> Provider:
    return Provider("p", "https://p.example/v1", api_key=api_key, models=list(models), http_client=server.client())


# -- aliases and facade ------------------------------------------------------------------------


def test_aliases_order_without_excluding(server):
    ai = FreeAI(plain(server, ["other", "big-120b", "tiny-flash-lite"]), max_wait=0)
    assert ai.chat("hi", model="fast").requested_model == "tiny-flash-lite"
    assert ai.chat("hi", model="smart").requested_model == "big-120b"
    assert ai.chat("hi", model="auto").requested_model == "other"
    only_other = FreeAI(plain(FakeServer(), ["other"]), max_wait=0)
    assert only_other.chat("hi", model="coding").requested_model == "other"  # alias never blocks a request
    custom = FreeAI(plain(FakeServer(), ["a", "b"]), max_wait=0, aliases={"mine": ["b"]})
    assert custom.chat("hi", model="mine").requested_model == "b"


def test_parse_model():
    assert parse_model(None) is None
    assert parse_model("auto") == "auto"
    assert parse_model("a, b") == ("a", "b")
    assert parse_model(["x"]) == ("x",)


def test_openai_facade(make_ai, server):
    server.on(ALPHA, error(500, "down"))
    client = OpenAI(make_ai())
    reply = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "hi"}], temperature=0)
    assert reply["object"] == "chat.completion"
    assert reply["choices"][0]["message"]["content"] == "hello"
    assert reply["x_freeai"] == {"provider": "openrouter", "requested_model": BETA, "attempts": 2}

    server.on(BETA, sse(delta("o"), delta("k")))
    chunks = list(client.chat.completions.create(model=BETA, messages=[{"role": "user", "content": "hi"}], stream=True))
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == "ok"
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    assert client.models.list()["data"][0]["id"] == f"openrouter:{ALPHA}"


def test_openai_facade_stream_close_releases_slot(clock, server, monkeypatch, request):
    server.on("m1", sse(delta("x"), delta("y"), delta(finish="stop")), ok(text="second"))
    provider = Provider(
        "p",
        "https://p.example/v1",
        api_key="k",
        models=["m1"],
        max_concurrency=1,
        http_client=server.client(),
    )
    ai = FreeAI([provider], clock=clock, sleep=clock.sleep, max_wait=0)
    actual_stream = ai.stream

    def retain_stream(*args, **kwargs):
        chunks = actual_stream(*args, **kwargs)
        request.addfinalizer(chunks.close)  # Retain the iterator so GC cannot release the slot for the facade.
        return chunks

    monkeypatch.setattr(ai, "stream", retain_stream)
    stream = OpenAI(ai).chat.completions.create(messages=[{"role": "user", "content": "hi"}], stream=True)
    assert next(stream)["choices"][0]["delta"]["content"] == "x"
    with pytest.raises(ExhaustedError):
        ai.chat("hi")
    assert server.models_called == ["m1"]
    stream.close()
    assert ai.chat("hi").text == "second"
    assert server.models_called == ["m1", "m1"]


def test_async_openai_facade_stream_aclose_releases_slot(clock, server):
    server.on("m1", sse(delta("x"), delta("y"), delta(finish="stop")), ok(text="second"))
    provider = Provider(
        "p",
        "https://p.example/v1",
        api_key="k",
        models=["m1"],
        max_concurrency=1,
        http_client=server.client(),
        async_http_client=server.aclient(),
    )

    async def asleep(seconds: float) -> None:
        clock.sleep(seconds)

    async def main() -> str:
        ai = AsyncFreeAI([provider], clock=clock, sleep=asleep, max_wait=0)
        stream = await AsyncOpenAI(ai).chat.completions.create(
            messages=[{"role": "user", "content": "hi"}], stream=True
        )
        assert (await stream.__anext__())["choices"][0]["delta"]["content"] == "x"
        await stream.aclose()
        try:
            return (await ai.chat("hi")).text
        finally:
            await ai.aclose()

    assert asyncio.run(main()) == "second"


def test_async_openai_models_list(server, clock):
    provider = OpenRouter(api_key="sk-test", http_client=server.client(), async_http_client=server.aclient())

    async def main() -> dict:
        client = AsyncOpenAI(AsyncFreeAI([provider], clock=clock, max_wait=0))
        try:
            return await client.models.list()
        finally:
            await client.close()

    listed = asyncio.run(main())
    assert listed["object"] == "list"
    assert {row["id"] for row in listed["data"]} >= {f"openrouter:{ALPHA}", f"openrouter:{BETA}"}


# -- proxy over a real socket ------------------------------------------------------------------


@pytest.fixture
def proxy(make_ai):
    with ExitStack() as cleanup:

        def start(ai=None, token=None):
            instance = cleanup.enter_context(ProxyServer(ai or make_ai(), ("127.0.0.1", 0), token=token))
            threading.Thread(target=instance.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
            cleanup.callback(instance.shutdown)
            return instance

        yield start


@pytest.mark.parametrize("error", [BrokenPipeError, KeyboardInterrupt])
def test_proxy_startup_output_failure_closes_the_client(monkeypatch, error):
    provider = Provider("p", "https://p.example", keyless=True, models=["m1"])
    ai = FreeAI(provider)
    failure = error()

    def fail_output(*args, **kwargs):
        raise failure

    monkeypatch.setattr(server_module, "print", fail_output, raising=False)
    monkeypatch.setattr(ProxyServer, "serve_forever", lambda self: pytest.fail("server started after output failure"))
    with closing(provider._client()) as http:
        if error is KeyboardInterrupt:
            close = ai.close

            def faulty_close():
                close()
                raise ValueError("secondary failure")

            monkeypatch.setattr(ai, "close", faulty_close)
        with pytest.raises(error) as caught:
            server_module.serve(ai, port=0)
        assert http.is_closed and caught.value is failure
        if error is KeyboardInterrupt:
            assert any("ValueError" in note for note in failure.__notes__)


def test_proxy_chat_models_and_stream(proxy, server):
    url = proxy().url
    with httpx.Client(base_url=url, timeout=10) as http:
        models = http.get("/models").json()
        assert models["object"] == "list" and models["data"][0]["owned_by"] == "openrouter"

        reply = http.post("/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
        assert reply.status_code == 200
        assert reply.headers["x-freeai-provider"] == "openrouter"
        assert reply.json()["choices"][0]["message"]["content"] == "hello"

        server.on(ALPHA, sse(delta(role=True), delta("str"), delta("eam"), delta(finish="stop")))
        with http.stream(
            "POST", "/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True}
        ) as response:
            assert response.headers["content-type"] == "text/event-stream"
            lines = [line for line in response.iter_lines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        text = "".join(json.loads(line[6:])["choices"][0]["delta"].get("content", "") for line in lines[:-1])
        assert text == "stream"


@pytest.mark.parametrize(
    ("phase", "error", "close_fails"),
    [
        ("headers", BrokenPipeError, False),
        ("headers", ConnectionResetError, True),
        ("headers", TimeoutError, False),
        ("headers", KeyboardInterrupt, True),
        ("second", KeyboardInterrupt, False),
        ("first", SystemExit, True),
    ],
)
def test_proxy_releases_stream_when_write_is_interrupted(server, monkeypatch, phase, error, close_fails):
    server.on("m1", sse(delta("first"), delta("second")), ok("next"))
    provider = Provider(
        "p", "https://p.example", keyless=True, models=["m1"], max_concurrency=1, http_client=server.client()
    )
    with FreeAI(provider, max_wait=0) as ai, ProxyServer(ai, ("127.0.0.1", 0)) as proxy:
        handler = object.__new__(server_module._Handler)
        handler.server = proxy
        failure = error(f"{phase} write interrupted")

        def start(status, headers):
            assert headers["X-FreeAI-Model"] == "x"  # the first chunk has arrived
            if phase == "headers":
                raise failure

        def event(payload):
            if payload["choices"][0]["delta"]["content"] == phase:
                raise failure

        if close_fails:
            stream = ai.stream

            def faulty_close(*args, **kwargs):
                try:
                    yield from stream(*args, **kwargs)
                finally:
                    raise ValueError("cleanup failed")

            monkeypatch.setattr(ai, "stream", faulty_close)
        monkeypatch.setattr(handler, "_start", start)
        monkeypatch.setattr(handler, "_event", event)
        with pytest.raises(error) as caught:
            handler._stream([{"role": "user", "content": "hi"}], None, {})
        assert caught.value is failure  # retain the traceback while reusing the only slot
        if close_fails:
            assert any("ValueError" in note for note in failure.__notes__)
        assert ai.chat("hi").text == "next"


def test_proxy_stream_interrupted_omits_done(proxy, server):
    received = threading.Event()
    failing = {
        "error": {"code": 502, "message": "provider crashed"},
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
    }

    def frames():
        yield f"data: {json.dumps(delta('partial'))}\n\n".encode()
        if received.wait(5):  # fail upstream only after the client can dispatch the first event
            yield f"data: {json.dumps(failing)}\n\n".encode()

    server.on(ALPHA, httpx.Response(200, content=frames(), headers={"Content-Type": "text/event-stream"}))
    url = proxy().url
    with (
        httpx.Client(base_url=url, timeout=10) as http,
        http.stream(
            "POST", "/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True}
        ) as response,
    ):
        assert response.status_code == 200
        lines = response.iter_lines()
        first = next(lines)
        assert first.startswith("data: ") and json.loads(first[6:])["choices"][0]["delta"]["content"] == "partial"
        assert next(lines, None) == ""
        received.set()
        last, delimiter = lines
    assert last.startswith("data: ") and delimiter == ""
    payload = json.loads(last[6:])
    assert payload["error"]["type"] == "server_error"
    assert "interrupted" in payload["error"]["message"].lower() or "crashed" in payload["error"]["message"].lower()


def test_proxy_delivers_reasoning_before_the_output_limit_error(proxy, server):
    received = threading.Event()
    timed_out = threading.Event()
    thinking = {"model": "x", "choices": [{"index": 0, "delta": {"reasoning": "..."}}]}

    def frames():
        yield f"data: {json.dumps(thinking)}\n\n".encode()
        if not received.wait(5):
            timed_out.set()
            return
        yield f"data: {json.dumps(delta(finish='length'))}\n\ndata: [DONE]\n\n".encode()

    server.on(ALPHA, httpx.Response(200, content=frames(), headers={"Content-Type": "text/event-stream"}))
    url = proxy().url
    with (
        httpx.Client(base_url=url, timeout=10) as http,
        http.stream(
            "POST",
            "/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 16},
        ) as response,
    ):
        assert response.status_code == 200
        lines = response.iter_lines()
        payload = {}
        try:
            for line in lines:
                if not line.startswith("data: "):
                    continue
                assert line != "data: [DONE]" and next(lines, None) == ""
                payload = json.loads(line[6:])
                if any(choice.get("delta", {}).get("reasoning") == "..." for choice in payload.get("choices", [])):
                    received.set()
            assert received.is_set() and not timed_out.is_set()
        finally:
            received.set()  # release the upstream generator even on a framing assertion
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["code"] == "output_limit"
    assert server.models_called == [ALPHA]


def test_proxy_maps_exhaustion_to_429_with_retry_after(proxy, server):
    for model in (ALPHA, BETA, "gamma/three:free", "openrouter/free"):
        server.on(model, error(429, "busy", headers={"Retry-After": "120"}, provider_name="X"))
    url = proxy().url
    reply = httpx.post(f"{url}/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}, timeout=10)
    assert reply.status_code == 429
    assert reply.headers["retry-after"] == "120"
    body = reply.json()["error"]
    assert body["type"] == "rate_limit_error"
    assert [a["kind"] for a in body["x_freeai"]["attempts"]] == [FailureKind.RATE_LIMIT] * 4


def test_proxy_lets_a_client_shorten_the_wait_but_not_extend_it(proxy, make_ai, server, clock):
    for model in ALPHA_MODELS:
        server.on(model, error(429, "busy", headers={"Retry-After": "120"}, provider_name="X"))
    messages = [{"role": "user", "content": "hi"}]
    url = proxy(make_ai(max_wait=0.0)).url  # this proxy never waits
    with httpx.Client(base_url=url, timeout=20) as http:
        reply = http.post("/chat/completions", json={"messages": messages, "max_wait": 3600})
        assert reply.status_code == 429  # at once, although the client asked to wait an hour
        reply = http.post("/chat/completions", json={"messages": messages, "max_wait": "long"})
        assert (reply.status_code, reply.json()["error"]["code"]) == (400, "invalid_parameter")
        for wait in ("1" + "0" * 400, "Infinity", "1e400", "-5"):
            body = '{"messages": [{"role": "user", "content": "hi"}], "max_wait": ' + wait + "}"
            reply = http.post("/chat/completions", content=body, headers={"Content-Type": "application/json"})
            assert reply.status_code == 429, wait
        reply = http.post("/chat/completions", json={"messages": messages, "max_wait": 3600, "stream": True})
        assert reply.status_code == 429  # streaming requests are bounded the same way
    assert clock.sleeps == []

    patient = FakeServer()
    patient.on("m1", error(429, "busy", headers={"Retry-After": "120"}), ok("resumed"))
    waiting = FreeAI(plain(patient, ["m1"]), max_wait=300.0, clock=clock, sleep=clock.sleep)
    with httpx.Client(base_url=proxy(waiting).url, timeout=5) as http:
        for budget in (0, -(10**400), 60):
            reply = http.post("/chat/completions", json={"messages": messages, "max_wait": budget})
            assert reply.status_code == 429 and reply.headers["retry-after"] == "120"
            assert patient.models_called == ["m1"] and clock.sleeps == []
        reply = http.post("/chat/completions", json={"messages": messages, "max_wait": 150})
        assert reply.status_code == 200 and reply.json()["choices"][0]["message"]["content"] == "resumed"
        assert patient.models_called == ["m1", "m1"] and clock.sleeps == [120.0]


def test_proxy_request_validation(proxy, monkeypatch):
    url = proxy().url
    assert httpx.post(f"{url}/chat/completions", json={"messages": []}).status_code == 400
    assert (
        httpx.post(
            f"{url}/chat/completions", content=b"{not json", headers={"content-type": "application/json"}
        ).status_code
        == 400
    )
    # Raw JSON so stream stays a string; httpx would coerce Python bools.
    fake_stream = httpx.post(
        f"{url}/chat/completions",
        content=b'{"messages":[{"role":"user","content":"x"}],"stream":"false"}',
        headers={"content-type": "application/json"},
    )
    assert fake_stream.status_code == 400 and fake_stream.json()["error"]["code"] == "invalid_stream"
    bad = httpx.post(
        f"{url}/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "models": ["paid"]}
    )
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_parameter"
    nomatch = httpx.post(
        f"{url}/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "model": "nope/*"}
    )
    assert nomatch.status_code == 400 and nomatch.json()["error"]["code"] == "model_not_found"
    assert httpx.get(f"{url}/nowhere").status_code == 404
    monkeypatch.setattr(server_module, "MAX_BODY_BYTES", 50)
    big = httpx.post(f"{url}/chat/completions", json={"messages": [{"role": "user", "content": "x" * 100}]})
    assert big.status_code == 413


def test_proxy_keep_alive_connection_survives_errors(proxy):
    url = proxy().url
    message = {"messages": [{"role": "user", "content": "hi"}]}
    with httpx.Client(base_url=url, timeout=5) as http:  # one persistent connection, like OpenAI SDKs
        assert http.post("/chat/completions", json=message).status_code == 200
        assert http.post("/chat/completions", json={"messages": []}).status_code == 400  # error after a success
        assert http.post("/nowhere", json=message).status_code == 404  # unread body: connection is closed
        assert http.post("/chat/completions", json=message).status_code == 200


def test_proxy_rejected_token_does_not_poison_the_connection(proxy):
    url = proxy(token="s3cret").url
    with httpx.Client(base_url=url, timeout=5) as http:
        wrong = http.post("/chat/completions", json={"messages": [{"role": "user", "content": "x" * 1000}]})
        assert wrong.status_code == 401
        right = http.get("/models", headers={"Authorization": "Bearer s3cret"})
        assert right.status_code == 200


def test_proxy_announces_every_connection_it_closes(proxy):
    # Without "Connection: close" a keep-alive client may reuse the socket the server is closing
    # and get "Server disconnected without sending a response" (seen on CI, timing dependent).
    instance = proxy(token="s3cret")
    auth = {"Authorization": "Bearer s3cret"}
    message = {"messages": [{"role": "user", "content": "hi"}]}
    with httpx.Client(base_url=instance.url, timeout=5) as http:
        kept = http.get("/models", headers=auth)
        unauthorized = http.post("/chat/completions", json=message)
        no_route = http.post("/nowhere", json=message, headers=auth)
        no_length = http.post("/chat/completions", content=iter([b"{}"]), headers=auth)  # chunked
    assert kept.status_code == 200 and kept.headers.get("connection") != "close"
    for reply, status in ((unauthorized, 401), (no_route, 404), (no_length, 411)):
        assert reply.status_code == status
        assert reply.headers.get("connection") == "close", status
    # A declared body over the limit is refused before it is sent (httpx will not send a short one).
    host, port = instance.server_address[:2]
    with closing(HTTPConnection(host, port, timeout=5)) as conn:
        conn.request("POST", "/v1/chat/completions", headers=auth | {"Content-Length": str(MAX_BODY_BYTES + 1)})
        with conn.getresponse() as reply:
            assert reply.version == 11 and reply.status == 413
            assert reply.getheader("Connection", "").lower() == "close"


def test_proxy_token_and_bind_policy(proxy, make_ai):
    url = proxy(token="s3cret").url
    assert httpx.get(f"{url}/models").status_code == 401
    assert httpx.get(f"{url}/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert httpx.get(f"{url}/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    with pytest.raises(ValueError, match="without a token"):
        ProxyServer(make_ai(), ("0.0.0.0", 0))
    for blank in ("", " ", "\t", "  \n"):
        with pytest.raises(ValueError, match="without a token"):
            ProxyServer(make_ai(), ("0.0.0.0", 0), token=blank)
    # Whitespace-only token on loopback is treated as no token (open to local clients).
    assert httpx.get(f"{proxy(token=' ').url}/models").status_code == 200


def test_proxy_redacts_provider_keys(proxy):
    upstream = FakeServer()
    upstream.on("m1", error(401, "Incorrect API key provided: sk-live-0123456789"))
    ai = FreeAI(plain(upstream, ["m1"], api_key="sk-live-0123456789"), max_wait=0)
    url = proxy(ai).url
    reply = httpx.post(f"{url}/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 503
    assert "sk-live-0123456789" not in reply.text and "[redacted]" in reply.text


def test_proxy_redacts_provider_keys_in_post_start_error_logs(make_ai, caplog):
    # After headers are sent, _error only logs; that path must still redact keys.
    ai = FreeAI(plain(FakeServer(), ["m1"], api_key="sk-live-0123456789"), max_wait=0)
    server = ProxyServer(ai, ("127.0.0.1", 0))
    try:
        handler = object.__new__(server_module._Handler)
        handler.server = server
        handler._started = True
        with caplog.at_level(logging.WARNING, logger="freeai"):
            handler._error(500, "Incorrect API key provided: sk-live-0123456789", "server_error", "x")
    finally:
        server.server_close()
    assert "sk-live-0123456789" not in caplog.text
    assert "[redacted]" in caplog.text


def test_proxy_skips_redacting_very_short_api_keys(proxy):
    # Keys shorter than 4 chars would blank huge swaths of error text if redacted as substrings.
    upstream = FakeServer()
    upstream.on("m1", error(401, "ab is not a valid key; about to fail"))
    ai = FreeAI(plain(upstream, ["m1"], api_key="ab"), max_wait=0)
    url = proxy(ai).url
    reply = httpx.post(f"{url}/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 503
    assert "about to fail" in reply.text
    assert reply.text.count("[redacted]") == 0


# -- CLI and OTel --------------------------------------------------------------------------------


def test_cli_errors_without_network(monkeypatch, capsys):
    from freeai import PRESETS

    for preset in PRESETS.values():
        for name in preset.env:
            monkeypatch.delenv(name, raising=False)
    assert main(["--no-keyless", "models"]) == 2
    assert "no provider API key" in capsys.readouterr().err
    assert main(["models"]) == 0  # without any key: OVHcloud's anonymous endpoints, which do not train
    listed = capsys.readouterr().out.split()
    assert listed and all(key.startswith("ovh:") for key in listed)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert main(["serve", "--host", "0.0.0.0", "--port", "0"]) == 2  # no token: refused before binding
    assert "without a token" in capsys.readouterr().err
    assert main(["models"]) == 0
    assert "groq:openai/gpt-oss-120b" in capsys.readouterr().out


def test_cli_stream_flushes_visible_text_as_it_arrives(server, monkeypatch):
    class Output(StringIO):
        flushed = None

        def flush(self):
            self.flushed = self.getvalue()

    out = Output()

    def frame(event):
        return f"data: {json.dumps(event)}\n\n".encode()

    def chunks():
        yield frame({"choices": [{"delta": {"reasoning": "private"}}]})
        assert out.getvalue() == "" and out.flushed is None
        yield frame(delta("first"))
        assert out.flushed == "first"
        yield frame(delta(" second", finish="stop"))
        assert out.flushed == "first second"
        yield b"data: [DONE]\n\n"

    server.on("m1", httpx.Response(200, content=chunks(), headers={"content-type": "text/event-stream"}))
    monkeypatch.setattr(FreeAI, "from_env", lambda **kw: FreeAI(plain(server, ["m1"])))
    with redirect_stdout(out):
        assert main(["chat", "hi", "--stream"]) == 0
    assert out.getvalue() == "first second\n"
    assert server.models_called == ["m1"]


@pytest.mark.parametrize("close_fails", [False, True])
def test_cli_closes_stream_before_client_when_output_fails(server, monkeypatch, close_fails):
    events = []
    failure = BrokenPipeError("output closed")

    class Output(StringIO):
        def flush(self):
            raise failure

    def stream():
        try:
            yield StreamChunk("first", "p", "m1")
            pytest.fail("output failure must not consume the tail")
        finally:
            events.append("stream")
            if close_fails:
                raise ValueError("private cleanup details")

    chunks = stream()  # A retained reference keeps GC from doing the CLI's cleanup.
    ai = FreeAI(plain(server, ["m1"]))
    monkeypatch.setattr(FreeAI, "from_env", lambda **kw: ai)
    monkeypatch.setattr(ai, "stream", lambda *args, **kw: chunks)
    monkeypatch.setattr(ai, "close", lambda: events.append("client"))
    with redirect_stdout(Output()), pytest.raises(BrokenPipeError) as caught:
        main(["chat", "hi", "--stream"])
    assert caught.value is failure
    assert events == ["stream", "client"]
    if close_fails:
        assert any("ValueError" in note for note in failure.__notes__)
        assert all("private cleanup details" not in note for note in failure.__notes__)


def test_cli_max_tokens_zero_is_forwarded(server, monkeypatch, capsys):
    monkeypatch.setattr(FreeAI, "from_env", lambda **kw: FreeAI(plain(server, ["m1"])))
    assert main(["chat", "hi", "--max-tokens", "0"]) == 0
    assert capsys.readouterr().out == "hello\n"
    assert server.models_called == ["m1"]
    value = server.calls[0]["max_tokens"]
    assert type(value) is int and value == 0


def test_attempt_attributes_follow_genai_conventions():
    ok = Attempt("groq", "m", True, 0.5, served_model="m-2026", usage={"prompt_tokens": 3, "completion_tokens": 2})
    attributes = attempt_attributes(ok)
    assert attributes["gen_ai.operation.name"] == "chat"
    assert attributes["gen_ai.provider.name"] == "groq"
    assert attributes["gen_ai.response.model"] == "m-2026"
    assert (attributes["gen_ai.usage.input_tokens"], attributes["gen_ai.usage.output_tokens"]) == (3, 2)
    floated = attempt_attributes(
        Attempt("groq", "m", True, 0.1, usage={"prompt_tokens": 3.0, "completion_tokens": 2.0})
    )
    assert (floated["gen_ai.usage.input_tokens"], floated["gen_ai.usage.output_tokens"]) == (3, 2)
    as_str = attempt_attributes(
        Attempt("groq", "m", True, 0.1, usage={"prompt_tokens": "3", "completion_tokens": "2.0"})
    )
    assert (as_str["gen_ai.usage.input_tokens"], as_str["gen_ai.usage.output_tokens"]) == (3, 2)
    assert "gen_ai.usage.input_tokens" not in attempt_attributes(
        Attempt("groq", "m", True, 0.1, usage={"prompt_tokens": True})
    )
    failed = attempt_attributes(Attempt("p", "m", False, 0.1, kind=FailureKind.RATE_LIMIT, status=429, cooldown=7))
    assert failed["error.type"] == "rate_limit" and failed["http.response.status_code"] == 429


def test_attempt_attributes_preserve_int64_token_counts():
    usage = {"prompt_tokens": 2**53 + 1, "completion_tokens": 2**63 - 1}
    attrs = attempt_attributes(Attempt("p", "m", True, 0.1, usage=usage))
    assert attrs["gen_ai.usage.input_tokens"] == usage["prompt_tokens"]
    assert attrs["gen_ai.usage.output_tokens"] == usage["completion_tokens"]


def test_otel_spans_per_attempt(make_ai, server):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from freeai.otel import instrument

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    seen = []
    server.on(ALPHA, error(500, "down"))
    ai = make_ai(on_attempt=seen.append)
    instrument(ai, tracer_provider=provider)
    ai.chat("hi")
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == [f"chat {ALPHA}", f"chat {BETA}"]
    assert spans[0].status.status_code.name == "ERROR"
    assert spans[1].attributes["gen_ai.response.model"] == BETA
    assert len(seen) == 2  # the previous callback still runs
