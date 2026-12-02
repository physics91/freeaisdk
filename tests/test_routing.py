"""Routing policy: privacy, response checks, health ordering, probes, retry budget, deadlines."""

import gc
import random
import weakref
from contextlib import closing

import httpx
import pytest

from freeai import (
    ExhaustedError,
    FailureKind,
    FreeAI,
    Gemini,
    Groq,
    ModelInfo,
    Provider,
    ProviderFailure,
    RateSnapshot,
    RetryBudget,
    StreamInterrupted,
)
from freeai._core import Wait
from freeai._messages import content_text, to_chunk, to_response
from freeai._plan import Plan
from freeai._routing_types import _total_tokens
from freeai._sse import EventReader
from freeai.health import HealthStats
from freeai.limits import rpd, rpm, tpm
from freeai.providers._catalog import _catalog_model
from freeai.types import Requirements

from .conftest import FakeClock, FakeServer, delta, error, ok, sse

ALPHA, BETA = "alpha/one:free", "beta/two:free"


def plain(server: FakeServer, name: str = "p", models=("m1", "m2", "m3"), **kwargs) -> Provider:
    return Provider(
        name, f"https://{name}.example/v1", api_key="k", models=list(models), http_client=server.client(), **kwargs
    )


def make(clock: FakeClock, *providers: Provider, **kwargs) -> FreeAI:
    kwargs.setdefault("max_wait", 0.0)
    return FreeAI(list(providers), clock=clock, sleep=clock.sleep, **kwargs)


def test_allow_training_false_filters_models_and_asks_openrouter(make_ai, server):
    gemini = Gemini(api_key="k", http_client=FakeServer().client())
    groq_server = FakeServer()
    groq = Groq(api_key="k", http_client=groq_server.client())
    ai = make_ai(gemini, groq, allow_training=False)
    providers = {m.provider for m in ai.models()}
    assert providers == {"openrouter", "groq"}  # Gemini trains on free-tier prompts

    ai.chat("hi", tools=[{"type": "function", "function": {"name": "w", "parameters": {}}}])
    assert server.calls[0]["provider"] == {"require_parameters": True, "data_collection": "deny"}

    with pytest.raises(ExhaustedError, match="allow_training=False"):
        make_ai(gemini, allow_training=False).chat("hi", model="gemini:*")


def test_reject_response_fails_over_without_cooldown(make_ai, server):
    server.on(ALPHA, ok("I cannot help with that"))
    ai = make_ai(reject_response=lambda r: "refusal" if "cannot" in r.text else None)
    response = ai.chat("hi")
    assert response.requested_model == BETA
    first = response.attempts[0]
    assert (first.kind, first.cooldown) == (FailureKind.REJECTED, 0)
    assert "refusal" in (first.message or "")
    assert ai.status()["models"] == {}


def test_long_explicit_list_uses_first_matching_spelling_on_failover(clock, server):
    others = [f"x{i}" for i in range(70)]
    models = ["a", "p:a", "first", *others]
    # "p:a" matches both the qualified name of "a" and the literal ID "p:a".
    names = ["p:a", "first", *reversed(others), "a", "p:p:a", "p:a"]
    server.on("a", error(503, "temporarily unavailable"))
    with make(clock, plain(server, models=models), strategy="quota") as ai:
        assert ai.chat("hi", model=names).requested_model == "p:a"
    assert server.models_called == ["a", "p:a"]


def test_reject_response_exception_keeps_request_quota(clock):
    server = FakeServer()
    server.on("m1", ok("x"), ok("y"))
    n = {"i": 0}

    def hook(_response):
        n["i"] += 1
        if n["i"] == 1:
            raise RuntimeError("hook boom")
        return False

    ai = make(clock, plain(server, models=["m1"], limits=[rpm(1)]), reject_response=hook)
    with pytest.raises(ExhaustedError) as info:
        ai.chat("hi")
    assert info.value.attempts[0].kind is FailureKind.REJECTED
    assert "hook boom" in (info.value.attempts[0].message or "")
    with pytest.raises(ExhaustedError) as again:
        ai.chat("hi")
    assert again.value.next_available_in == pytest.approx(61.0)


def test_custom_shuffle_keeps_input_models_alive_across_groups(server, monkeypatch):
    class Tracked(ModelInfo):
        pass

    class Snapshot(tuple):
        def __iter__(self):
            return (Tracked(m.provider, m.id) for m in super().__iter__())

    provider = plain(server, models=["a", "b"])
    snapshot = Snapshot(provider.models_snapshot())
    monkeypatch.setattr(provider, "models_snapshot", lambda: snapshot)
    first = None

    def shuffle(group):
        nonlocal first
        if first is None:
            first = weakref.ref(group[0])
            group.clear()
        else:
            gc.collect()
            if first() is None:
                group.clear()

    rng = random.Random(7)
    monkeypatch.setattr(rng, "shuffle", shuffle)
    with FreeAI(provider, prefer=["a"], strategy="random", rng=rng) as ai:
        assert [m.id for m in ai.models()] == ["b"]


def test_health_strategy_sinks_failing_models(clock):
    server = FakeServer()
    server.on("m1", error(500, "down"))
    ai = make(clock, plain(server), strategy="health", rng=random.Random(7), cooldowns=None)
    for _ in range(6):
        clock.now += 60  # let cooldowns expire so m1 stays a candidate
        ai.chat("hi")
    health = ai.health()
    assert health["p:m1"]["success"] < 0.5
    server.calls.clear()
    picks = []
    for _ in range(20):
        clock.now += 60
        picks.append(ai.chat("hi").requested_model)
    assert picks.count("m1") == 0  # P2C never prefers the failing model over a healthy one


def test_router_success_credits_the_served_model(make_ai, server):
    server.on("openrouter/free", ok(model="meta/llama:free"))
    ai = make_ai()
    ai.chat("hi", model="openrouter/free")
    assert "openrouter:meta/llama:free" in ai.health()


def test_half_open_admits_one_probe(clock):
    server = FakeServer()
    server.on("m1", error(429, "slow", headers={"Retry-After": "5"}))
    ai = make(clock, plain(server, models=["m1"]), max_wait=10)
    with pytest.raises(ExhaustedError):
        ai.chat("hi", max_attempts=1)
    clock.now += 6  # cooldown over: next request is a probe
    router = ai._router
    probe = router.plan(router.prepare("hi", None, None, (), None, {}), ai.models(), max_attempts=None, deadline=None)
    other = router.plan(router.prepare("hi", None, None, (), None, {}), ai.models(), max_attempts=None, deadline=None)
    assert isinstance(probe.next(), ModelInfo)
    assert other.next() == Wait(0.25)  # the second caller waits for the probe's verdict
    probe.release(ai.models()[0])
    assert isinstance(other.next(), ModelInfo)


@pytest.mark.parametrize("limits", [(), (rpd(10),)])
def test_closing_older_stream_preserves_same_model_probe(clock, server, limits):
    server.on("m1", sse(delta("first")), error(429, headers={"Retry-After": "5"}), sse(delta("probe")), ok())
    with make(clock, plain(server, models=["m1"], limits=limits)) as ai, closing(ai.stream("first")) as first:
        assert next(first).text == "first"
        with pytest.raises(ExhaustedError):
            ai.chat("failure", max_attempts=1)
        clock.now += 6
        with closing(ai.stream("probe")) as probe:
            assert next(probe).text == "probe"
            first.close()
            with pytest.raises(ExhaustedError) as blocked:
                ai.chat("overlap")
            assert not blocked.value.attempts
        assert ai.chat("after probe").text == "hello"
    assert [body["messages"][0]["content"] for body in server.calls] == ["first", "failure", "probe", "after probe"]


@pytest.mark.parametrize("scope", ["model", "provider"])
def test_older_stream_success_cannot_bypass_an_active_probe(clock, server, scope):
    from freeai._routing_types import _model_key, _provider_key

    provider = plain(server, models=["m1"])
    key = _model_key(provider.state_id, "m1") if scope == "model" else _provider_key(provider.state_id)
    server.on("m1", sse(delta("first")), sse(delta("probe")), ok())
    with make(clock, provider) as ai, closing(ai.stream("first")) as first:
        assert next(first).text == "first"
        with ai._router.store.transaction() as tx:
            tx[key] = {"until": clock.now - 1, "failures": 1}
        with closing(ai.stream("probe")) as probe:
            assert next(probe).text == "probe"
            assert list(first) == []  # success clears the expired row, but the probe is still open
            with ai._router.store.transaction() as tx:
                assert key not in tx
            with pytest.raises(ExhaustedError) as blocked:
                ai.chat("overlap")
            assert not blocked.value.attempts and blocked.value.next_available_in == 0.25
        assert ai.chat("after probe").text == "hello"
    assert [body["messages"][0]["content"] for body in server.calls] == ["first", "probe", "after probe"]


def test_half_open_release_keeps_peer_provider_probe(clock):
    from freeai._routing_types import _model_key, _provider_key

    server = FakeServer()
    provider = plain(server, models=["m1", "m2", "m3"])
    ai = make(clock, provider, max_wait=10)
    sid = provider.state_id
    model_key = _model_key(sid, "m1")
    provider_key = _provider_key(sid)
    with ai._router.store.transaction() as tx:
        tx[model_key] = {"until": 0.0, "failures": 1}
    request = ai._router.prepare("hi", None, None, (), None, {})
    models = {m.id: m for m in ai.models()}
    first, _, reservation = ai._router._admission.reserve([models["m1"]], request)
    assert first is not None and model_key in ai._router._probing
    with ai._router.store.transaction() as tx:
        tx[provider_key] = {"until": 0.0, "failures": 1}
    second, _, _ = ai._router._admission.reserve([models["m2"]], request)
    assert second is not None and provider_key in ai._router._probing
    ai._router.release(first, reservation)
    assert ai._router._probing == {provider_key}
    third, ready, _ = ai._router._admission.reserve([models["m3"]], request)
    assert third is None and ready == pytest.approx(clock.now + 0.25)


def test_max_concurrency_limits_inflight_requests(clock):
    server = FakeServer()
    ai = make(clock, plain(server, models=["m1"], max_concurrency=1), max_wait=1)
    router = ai._router
    request = router.prepare("hi", None, None, (), None, {})
    first = router.plan(request, ai.models(), max_attempts=None, deadline=None)
    second = router.plan(request, ai.models(), max_attempts=None, deadline=None)
    target = first.next()
    assert isinstance(target, ModelInfo)
    assert second.next() == Wait(0.25)
    first.succeeded(target, clock.now)
    assert isinstance(second.next(), ModelInfo)


def test_retry_budget_stops_failover_during_outages(clock):
    server = FakeServer()
    for model in ("m1", "m2", "m3"):
        server.on(model, error(503, "overloaded"))
    ai = make(clock, plain(server), retry_budget=RetryBudget(max_tokens=4), max_attempts=3)
    with pytest.raises(ExhaustedError, match="retry budget"):
        ai.chat("hi")
    assert len(server.calls) == 2
    clock.now += 600
    with pytest.raises(ExhaustedError, match="retry budget") as info:
        ai.chat("hi")
    assert len(info.value.attempts) == 1  # one try, no sweep across the remaining endpoints

    disabled = make(clock, plain(FakeServer()), retry_budget=False)
    assert disabled._router.retry_budget is None


@pytest.mark.parametrize(("successes", "ratio", "can_retry"), [(4, 0.25, False), (3, 0.5, True)])
def test_successes_can_restore_the_retry_budget(clock, server, successes, ratio, can_retry):
    server.on("bad", error(503, "overloaded"))
    budget = RetryBudget(max_tokens=4, token_ratio=ratio, tokens=2)
    with make(clock, plain(server, models=["bad", "good"]), retry_budget=budget) as ai:
        for _ in range(successes):
            ai.chat("hi", model="good")
        # The 503 spends one token: exactly half remains in the first case, more in the second.
        if can_retry:
            assert ai.chat("hi", model=["bad", "good"]).requested_model == "good"
        else:
            with pytest.raises(ExhaustedError, match="retry budget"):
                ai.chat("hi", model=["bad", "good"])
    assert server.models_called == ["good"] * successes + ["bad"] + (["good"] if can_retry else [])


def test_deadline_bounds_waiting_and_http_timeout(clock):
    timeouts = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions.get("timeout"))
        return error(429, "slow", headers={"Retry-After": "20"})

    provider = Provider(
        "p",
        "https://p.example/v1",
        api_key="k",
        models=["m1"],
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    ai = make(clock, provider, max_wait=60)
    with pytest.raises(ExhaustedError, match="cooling down") as info:
        ai.chat("hi", deadline=10)
    assert info.value.next_available_in == pytest.approx(20)
    assert timeouts[0]["read"] == pytest.approx(10)
    assert clock.sleeps == []  # a 20 s wait cannot fit a 10 s deadline


def test_deadline_leftover_under_one_tenth_second_is_honored(clock):
    timeouts = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions.get("timeout"))
        return error(429, "slow", headers={"Retry-After": "20"})

    provider = Provider(
        "p",
        "https://p.example/v1",
        api_key="k",
        models=["m1"],
        timeout=30,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    ai = make(clock, provider, max_wait=60)
    clock.now = 0.0
    with pytest.raises(ExhaustedError):
        ai.chat("hi", deadline=0.05)
    assert timeouts[0]["read"] == pytest.approx(0.05)
    assert timeouts[0]["read"] < 0.1


def test_first_token_timeout_counts_only_data_events():
    fake = FakeClock()
    provider = Provider("p", "https://p.example")
    reader = EventReader("p", httpx.Headers(), 5.0, classify=provider.classify, clock=fake)
    assert reader.feed(": OPENROUTER PROCESSING") == []
    fake.now += 6
    with pytest.raises(Exception, match="no streamed output within 5s"):
        reader.feed(": OPENROUTER PROCESSING")

    fake2 = FakeClock()
    reader = EventReader("p", httpx.Headers(), 5.0, classify=provider.classify, clock=fake2)
    reader.feed('data: {"choices": [{"delta": {"content": "hi"}}]}')
    assert reader.feed("") == [{"choices": [{"delta": {"content": "hi"}}]}]
    fake2.now += 60
    assert reader.feed(": keepalive") == []  # real output started: no first-token deadline


def test_first_token_timeout_ignores_role_only_and_empty_choices():
    fake = FakeClock()
    provider = Provider("p", "https://p.example")
    reader = EventReader("p", httpx.Headers(), 5.0, classify=provider.classify, clock=fake)
    reader.feed('data: {"choices":[{"delta":{"role":"assistant"}}]}')
    assert reader.feed("") == [{"choices": [{"delta": {"role": "assistant"}}]}]
    fake.now += 6
    with pytest.raises(Exception, match="no streamed output within 5s"):
        reader.feed(": keepalive")

    fake2 = FakeClock()
    reader = EventReader("p", httpx.Headers(), 5.0, classify=provider.classify, clock=fake2)
    reader.feed('data: {"choices":[]}')
    assert reader.feed("") == [{"choices": []}]
    fake2.now += 6
    with pytest.raises(Exception, match="no streamed output within 5s"):
        reader.feed(": ping")


def test_stream_early_exit_releases_the_slot(clock):
    server = FakeServer()
    chunks = [{"model": "x", "choices": [{"index": 0, "delta": {"content": c}}]} for c in "ab"]
    server.on("m1", sse(*chunks), ok())
    ai = make(clock, plain(server, models=["m1"], max_concurrency=1))
    for chunk in ai.stream("hi"):
        assert chunk.text == "a"
        break
    gc.collect()
    assert ai.chat("hi").text == "hello"  # the abandoned stream did not keep the only slot


def test_transport_failure_refunds_request_quota(clock):
    n = {"n": 0}

    def handler(request: httpx.Request):
        if request.url.path.endswith(("/models", "/models/user")):
            return httpx.Response(200, json={"data": []})
        n["n"] += 1
        if n["n"] == 1:
            raise httpx.ConnectError("boom")
        return ok()

    ai = make(
        clock,
        Provider(
            "p",
            "https://p.example/v1",
            api_key="k",
            models=["m1"],
            limits=[rpm(1)],
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        ),
    )
    with pytest.raises(ExhaustedError):
        ai.chat("hi")
    clock.now += 16  # past UNAVAILABLE cooldown; request charge must not still block
    assert ai.chat("hi").text == "hello"
    assert n["n"] == 2


def test_http_error_keeps_request_quota_after_cooldown(clock):
    server = FakeServer()
    server.on("m1", error(503, "busy"), ok())
    ai = make(clock, plain(server, models=["m1"], limits=[rpm(1)]))
    with pytest.raises(ExhaustedError):
        ai.chat("hi")
    clock.now += 16
    with pytest.raises(ExhaustedError) as info:
        ai.chat("hi")
    assert info.value.next_available_in == pytest.approx(45.0)  # rpm TAT still held
    assert server.models_called == ["m1"]


def test_failed_attempt_applies_one_shot_snapshot_to_next_request(clock):
    server = FakeServer()
    ai = make(clock, plain(server, models=["m1"]))
    plan = ai._plan(ai._request("hi", None, None, (), None, {}), None, None)
    target = plan.next()
    assert isinstance(target, ModelInfo)
    readings = iter([RateSnapshot("day", "requests", 5, 0, reset_in=90)])
    plan.failed(target, ProviderFailure(FailureKind.BAD_REQUEST, "rejected"), clock.now, readings)

    with pytest.raises(ExhaustedError) as info:
        ai.chat("next")
    assert info.value.next_available_in == pytest.approx(91)
    assert server.models_called == []


@pytest.mark.parametrize("outcome", ["failed", "succeeded"])
def test_snapshot_iterator_error_does_not_strand_a_probe(clock, outcome):
    ai = make(clock, plain(FakeServer(), models=["m1"], limits=[rpd(1, estimate=True)], max_concurrency=1))
    ai.chat("use the declared allowance")
    plan = ai._plan(ai._request("probe", None, None, (), None, {}), None, None)
    target = plan.next()
    assert isinstance(target, ModelInfo) and plan._probed
    error = ValueError("incomplete readings")

    def readings():
        yield RateSnapshot("day", "requests", 5, 0)
        raise error

    with pytest.raises(ValueError) as info:
        if outcome == "failed":
            plan.failed(target, ProviderFailure(FailureKind.BAD_REQUEST, "rejected"), clock.now, readings())
        else:
            plan.succeeded(target, clock.now, snapshots=readings())
    assert info.value is error
    with ai._router.store.transaction() as tx:
        assert not any(key.startswith("p:") for key in tx)
    assert ai.chat("another probe").text == "hello"


def test_empty_completion_keeps_request_quota(clock):
    server = FakeServer()
    server.on("m1", ok(""), ok(text="later"))
    ai = make(clock, plain(server, models=["m1"], limits=[rpm(1)]))
    with pytest.raises(ExhaustedError):
        ai.chat("hi")
    clock.now += 6  # past EMPTY cooldown; rpm charge must still block
    with pytest.raises(ExhaustedError) as info:
        ai.chat("hi")
    assert info.value.next_available_in == pytest.approx(55.0)
    assert server.models_called == ["m1"]


def test_stream_abandon_after_output_keeps_request_quota(clock):
    server = FakeServer()
    server.on("m1", sse({"model": "x", "choices": [{"index": 0, "delta": {"content": "a"}}]}), ok())
    ai = make(clock, plain(server, models=["m1"], limits=[rpm(1)]))
    it = ai.stream("hi")
    assert next(it).text == "a"
    it.close()
    with pytest.raises(ExhaustedError) as info:
        ai.chat("hi")
    assert info.value.next_available_in == pytest.approx(61.0)


def test_accepted_stream_failure_without_usage_keeps_token_estimate(clock):
    failing = {
        "error": {"code": 502, "message": "crash"},
        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}],
    }
    server = FakeServer()
    server.on("m1", sse(delta("hi"), failing), ok())
    ai = make(clock, plain(server, models=["m1"], limits=[tpm(100)]))
    with pytest.raises(StreamInterrupted):
        list(ai.stream("hi", max_tokens=80))
    clock.now += 16  # past UNAVAILABLE cooldown; token estimate must still block
    with pytest.raises(ExhaustedError) as info:
        ai.chat("hi", max_tokens=80)
    assert info.value.next_available_in == pytest.approx(21.0)
    assert server.models_called == ["m1"]


@pytest.mark.parametrize(
    "body", [{}, {"choices": []}, {"choices": [None]}, {"choices": ["x"]}, {"choices": "bad"}, {"choices": 1}]
)
def test_to_response_missing_choices_is_unavailable(body):
    model = ModelInfo(provider="p", id="m")
    with pytest.raises(ProviderFailure) as info:
        to_response(model, body, retry_on_empty=True)
    assert info.value.kind is FailureKind.UNAVAILABLE


def test_tool_calls_require_list_of_dicts():
    model = ModelInfo(provider="p", id="m")
    chunk = to_chunk(model, {"choices": [{"delta": {"tool_calls": {"id": "x", "type": "function"}}}]})
    assert chunk.tool_calls == ()
    chunk = to_chunk(
        model,
        {"choices": [{"delta": {"tool_calls": [{"id": "c1", "type": "function"}, "skip", 1]}}]},
    )
    assert chunk.tool_calls == ({"id": "c1", "type": "function"},)
    with pytest.raises(ProviderFailure) as info:
        to_response(
            model,
            {"choices": [{"message": {"content": "", "tool_calls": {"id": "x"}}, "finish_reason": "stop"}]},
            retry_on_empty=True,
        )
    assert info.value.kind is FailureKind.EMPTY


def test_non_dict_message_or_delta_is_empty():
    model = ModelInfo(provider="p", id="m")
    with pytest.raises(ProviderFailure) as info:
        to_response(model, {"choices": [{"message": "hello", "finish_reason": "stop"}]}, retry_on_empty=True)
    assert info.value.kind is FailureKind.EMPTY
    chunk = to_chunk(model, {"choices": [{"delta": "x", "finish_reason": "stop"}]})
    assert chunk.text == "" and chunk.tool_calls == ()


def test_json_as_stream_string_message_becomes_content():
    from freeai._http import Headers

    provider = Provider("p", "https://example/v1", api_key="k", models=["m"])
    events = list(
        provider._json_as_stream(Headers(), {"model": "m", "choices": [{"message": "hello", "finish_reason": "stop"}]})
    )
    assert events[0]["choices"][0]["delta"] == {"content": "hello"}
    assert to_chunk(ModelInfo(provider="p", id="m"), events[0]).text == "hello"


def test_completion_requires_list_choices():
    from freeai._http import Headers

    provider = Provider("p", "https://example/v1", api_key="k", models=["m"])
    for body in ({"choices": "bad"}, {"choices": 1}, {"choices": []}):
        with pytest.raises(ProviderFailure):
            provider._completion(200, Headers(), body)
        with pytest.raises(ProviderFailure):
            list(provider._json_as_stream(Headers(), body))


def test_content_text_ignores_null_and_non_str_parts():
    assert content_text([{"type": "text", "text": None}, {"type": "text", "text": "hi"}]) == "hi"
    assert content_text([{"type": "text", "text": 1}]) == ""
    assert content_text("plain") == "plain"


def test_normalize_messages_rejects_non_mapping_items():
    from freeai._messages import _normalize_messages

    with pytest.raises(TypeError, match="messages\\[1\\] must be a mapping"):
        _normalize_messages([{"role": "user", "content": "ok"}, "x"], None)
    with pytest.raises(TypeError, match="system must be a string"):
        _normalize_messages("hi", 123)  # type: ignore[arg-type]
    assert _normalize_messages("hi", "sys") == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]


def test_estimate_tokens_skips_null_text_parts(clock):
    ai = make(clock, plain(FakeServer()))
    messages = [{"role": "user", "content": [{"type": "text", "text": None}]}]
    # Default output reserve only; null text must not become len("None").
    assert ai._request(messages, None, None, (), None, {}).cost.tokens == 512


def test_estimate_tokens_honors_zero_max_tokens(clock):
    ai = make(clock, plain(FakeServer()))

    def estimate(**params):
        return ai._request("hi", None, None, (), None, params).cost.tokens

    assert estimate(max_tokens=0) == 0.0
    assert estimate(max_completion_tokens=0) == 0.0
    assert estimate(max_tokens="100") == 100.0
    assert estimate(max_tokens=True) == 512
    assert estimate() == 512


def test_prepare_coerces_string_token_limits():
    from freeai._prepare import ALIASES, PreparePolicy

    prepare = PreparePolicy(aliases=ALIASES, allow_training=True, by_name={})
    request = prepare.prepare("hi", None, None, (), None, {"max_tokens": "50"})
    assert request.payload["max_tokens"] == 50
    assert request.cost.tokens == 50
    both = prepare.prepare("hi", None, None, (), None, {"max_tokens": "1", "max_completion_tokens": "2.0"})
    assert both.payload["max_tokens"] == 1
    assert both.payload["max_completion_tokens"] == 2
    sampled = prepare.prepare(
        "hi", None, None, (), None, {"temperature": "0.2", "top_p": "0.9", "top_k": "40", "seed": "7"}
    )
    assert sampled.payload["temperature"] == 0.2
    assert sampled.payload["top_p"] == 0.9
    assert sampled.payload["top_k"] == 40
    assert sampled.payload["seed"] == 7


@pytest.mark.parametrize("seed", [2**63 - 1, str(2**63 - 1), -(2**53 + 1), str(-(2**53 + 1))])
def test_large_integer_seed_reaches_provider_exactly(clock, server, seed):
    with make(clock, plain(server)) as ai:
        ai.chat("hi", seed=seed)
    assert server.calls[0]["seed"] == int(seed)
    assert type(server.calls[0]["seed"]) is int


def test_catalog_empty_supported_parameters_means_unknown():
    model = _catalog_model("p", {"id": "x", "supported_parameters": []})
    assert model.supported_parameters is None
    assert model.satisfies(Requirements(parameters=frozenset({"tools"})))


def test_catalog_context_length_accepts_float_rejects_bool():
    assert _catalog_model("p", {"id": "x", "context_length": 128000.0}).context_length == 128000
    assert _catalog_model("p", {"id": "x", "context_window": 8192.0}).context_length == 8192
    assert _catalog_model("p", {"id": "x", "context_length": "64000"}).context_length == 64000
    assert _catalog_model("p", {"id": "x", "context_length": "8192.0"}).context_length == 8192
    assert _catalog_model("p", {"id": "x", "context_length": "1.5"}).context_length is None
    assert _catalog_model("p", {"id": "x", "context_length": True}).context_length is None


def test_openrouter_quota_accepts_float_rejects_bool():
    from freeai import OpenRouter

    provider = OpenRouter(api_key="k")
    snaps = provider._parse_quota({"data": {"free_model_daily_requests": {"used": 5.0, "limit": 50.0}}})
    assert len(snaps) == 1 and snaps[0].remaining == 45
    assert provider._parse_quota({"data": {"free_model_daily_requests": {"used": True, "limit": 50}}}) == []


def test_needed_context_treats_zero_length_as_known():
    class _Req:
        cost = type("C", (), {"tokens": 99.0})()

    class _Holder:
        request = _Req()

    assert Plan._needed_context(_Holder(), ModelInfo(provider="p", id="m", context_length=0)) == 1
    assert Plan._needed_context(_Holder(), ModelInfo(provider="p", id="m")) == 99


def test_total_tokens_sums_partial_usage_fields():
    assert _total_tokens({"total_tokens": 15}) == 15.0
    assert _total_tokens({"prompt_tokens": 10, "completion_tokens": 5}) == 15.0
    assert _total_tokens({"prompt_tokens": 10}) == 10.0
    assert _total_tokens({"completion_tokens": 0}) == 0.0
    assert _total_tokens({"total_tokens": "15.0"}) == 15.0
    assert _total_tokens({"total_tokens": 10**500, "prompt_tokens": 3, "completion_tokens": 2}) == 5
    assert _total_tokens({"prompt_tokens": "10", "completion_tokens": "5"}) == 15.0
    assert _total_tokens({"total_tokens": True}) is None
    assert _total_tokens({}) is None
    assert _total_tokens(None) is None


@pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens", "temperature"])
def test_out_of_range_request_options_do_not_reach_provider(clock, name):
    server = FakeServer()
    ai = make(clock, plain(server))
    with pytest.raises(OverflowError):
        ai.chat("hi", **{name: 10**500})
    assert not server.calls


def test_health_latency_seeds_from_first_success_after_failures():
    health = HealthStats(alpha=0.3)
    health.record("m", False, 0.5)
    health.record("m", True, 0.2)
    snap = health.snapshot()["m"]
    assert snap["latency"] == pytest.approx(0.2)
    assert snap["success"] == pytest.approx(0.3)
    assert health.score("m") == pytest.approx(0.3 / 1.2)
