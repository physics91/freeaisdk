"""Quota windows, header snapshots and the shared state store."""

import asyncio
import fnmatch
import json
import math
import sqlite3
import traceback
from contextlib import AsyncExitStack, closing, contextmanager

import httpx
import pytest

from freeai import (
    OVH,
    AsyncFreeAI,
    ExhaustedError,
    FailureKind,
    FreeAI,
    Gemini,
    Groq,
    Limit,
    ModelInfo,
    OpenRouter,
    Provider,
    RateSnapshot,
    Scope,
    SQLiteStore,
    rpd,
    rpm,
    tpd,
    tpm,
)
from freeai._core import Wait, _learned_key, _rank
from freeai._routing_types import _model_key
from freeai.limits import (
    EDGE_MARGIN,
    Cost,
    cooldown_snapshot,
    pending_add,
    quota_charge,
    quota_observe,
    quota_ready_at,
    quota_used,
    seconds_until,
)
from freeai.state import MemoryStore

from .conftest import FakeClock, FakeServer, delta, error, ok, sse

DAY = 86400.0


def make_provider(server: FakeServer, *, name: str = "p", models=("m1", "m2"), **kwargs) -> Provider:
    return Provider(
        name, "https://p.example/v1", api_key="k", models=list(models), http_client=server.client(), **kwargs
    )


def make(server: FakeServer, clock: FakeClock, *providers: Provider, **kwargs) -> FreeAI:
    kwargs.setdefault("max_wait", 0.0)
    return FreeAI(list(providers) or [make_provider(server)], clock=clock, sleep=clock.sleep, **kwargs)


def test_rolling_window_is_gcra_and_uses_refilled_quota_a_margin_late():
    tx: dict = {}
    limits = [rpm(2)]
    cost = Cost(1, 0)
    for _ in range(2):  # a burst out of a whole window is not delayed
        assert quota_ready_at(tx, limits, "p", "m", cost, 1000.0, "UTC") == 1000.0
        quota_charge(tx, limits, "p", "m", cost, 1000.0, "UTC")
    ready = 1030.0 + EDGE_MARGIN  # the slot regained after 30 s, used a margin late
    assert quota_ready_at(tx, limits, "p", "m", cost, 1030.0, "UTC") > 1030.0  # not exactly at the edge
    assert quota_ready_at(tx, limits, "p", "m", cost, 1000.0, "UTC") == pytest.approx(ready)
    assert quota_ready_at(tx, limits, "p", "m", cost, 1030.0, "UTC") == pytest.approx(ready)
    assert quota_ready_at(tx, limits, "p", "m", cost, ready, "UTC") == ready
    quota_charge(tx, limits, "p", "m", cost, ready, "UTC")
    assert quota_ready_at(tx, limits, "p", "m", cost, ready, "UTC") == pytest.approx(1060.0 + EDGE_MARGIN)


def test_fixed_daily_window_resets_at_the_zone_boundary():
    tx: dict = {}
    limits = [rpd(1)]
    now = 1_700_000_000.0  # 2023-11-14T22:13:20Z
    quota_charge(tx, limits, "p", "m", Cost(), now, "UTC")
    ready = quota_ready_at(tx, limits, "p", "m", Cost(), now, "UTC")
    assert ready == pytest.approx(now + seconds_until("day", now, "UTC"))
    assert quota_ready_at(tx, limits, "p", "m", Cost(), ready, "UTC") == ready  # new day, fresh budget
    la = quota_ready_at(tx, limits, "p", "m", Cost(), now, "America/Los_Angeles")
    assert la != ready  # same counter, but Pacific midnight is a different instant


def test_server_reset_replaces_the_calendar_boundary():
    tx: dict = {}
    now = 1_700_000_000.0
    snapshot = RateSnapshot("day", "requests", limit=1000, remaining=0, reset_in=179.56)
    limit = quota_observe(tx, "p", "m", snapshot, now, "UTC")
    ready = now + 179.56 + EDGE_MARGIN  # the server's reset is rounded, so it is honored a margin late
    assert quota_ready_at(tx, [limit], "p", "m", Cost(), now, "UTC") == pytest.approx(ready, abs=1e-6)
    assert quota_ready_at(tx, [limit], "p", "m", Cost(), now + 180, "UTC") == pytest.approx(ready, abs=1e-6)
    assert quota_ready_at(tx, [limit], "p", "m", Cost(), ready, "UTC") == ready


def test_per_model_daily_limit_blocks_only_that_model(server, clock):
    ai = make(server, clock, make_provider(server, limits=[rpd(2)]))
    for _ in range(2):
        ai.chat("hi", model="m1")
    assert ai.chat("hi").requested_model == "m2"  # m1 is out for the day, m2 still has budget
    with pytest.raises(ExhaustedError, match="cooling down or rate limited") as info:
        ai.chat("hi", model="m1")
    assert info.value.next_available_in == pytest.approx(seconds_until("day", clock.now, "UTC"))


def test_provider_scope_limit_is_shared_by_models(server, clock):
    ai = make(server, clock, make_provider(server, rpd=1))
    ai.chat("hi")
    with pytest.raises(ExhaustedError):
        ai.chat("hi", model="m2")
    assert server.models_called == ["m1"]


def test_token_window_uses_estimate_then_usage(server, clock):
    # 1000 TPM: the 512-token output reserve plus the prompt fits once, then usage (4 tokens) refunds it.
    ai = make(server, clock, make_provider(server, models=["m1"], limits=[tpm(1000)]))
    ai.chat("hi")
    ai.chat("hi")  # without settling, two 512+ token estimates would exceed 1000 per minute
    assert len(server.calls) == 2
    assert clock.sleeps == []


def test_tool_history_respects_the_remaining_token_budget(server, clock):
    call = {"id": "1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    messages = [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "1", "content": "done"},
    ]
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    with make(server, clock, make_provider(server, models=["m1"], limits=[tpd(49)])) as ai:
        ai.chat("warm", max_tokens=1)  # 4 tokens spent, 45 left
        # The call history, tool definition and "done" together reserve 44 input tokens.
        with pytest.raises(ExhaustedError):
            ai.chat(messages, tools=tools, max_tokens=2)
        assert server.models_called == ["m1"]
        ai.chat(messages, tools=tools, max_tokens=1)
        assert server.models_called == ["m1", "m1"]


def test_groq_headers_overwrite_counters(server, clock):
    # Groq gives a daily request back per 86.4 s since the previous request; reset is 86.4 s per
    # request used. Once the count is spent, the next request waits one interval after the reading.
    headers = {
        "x-ratelimit-limit-requests": "1000",
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-requests": "24h0m0s",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": "7990",
    }
    groq = Groq(api_key="k", http_client=server.client())
    first, second = groq.list_models()[:2]
    server.on(first.id, ok(headers=headers))
    ai = make(server, clock, groq)
    ai.chat("hi", model=first.id)
    assert ai.chat("hi").requested_model == second.id  # the first model's daily window is spent
    with pytest.raises(ExhaustedError) as info:
        ai.chat("hi", model=first.id)
    assert info.value.next_available_in == pytest.approx(86.4 + EDGE_MARGIN, abs=1e-6)  # one refilled, not 24 h


def test_groq_request_too_large_skips_the_model_for_that_request_only(server, clock):
    # A 429 seen on 2026-11-06: one qwen request without max_tokens needed more output tokens than
    # the model's 1000 per minute. Waiting would not help, and the model still serves other requests.
    too_large = error(
        429,
        "Request too large for model `qwen/qwen3.8-27b` in organization `org_x` service tier `on_demand` on "
        "output tokens per minute (OTPM): Limit 1000, Requested 1206, please reduce your message size and try again.",
    )
    groq = Groq(api_key="k", http_client=server.client())
    first, second = groq.list_models()[:2]
    failure = groq.classify(429, {}, too_large.json())
    assert (failure.kind, failure.scope) == (FailureKind.BAD_REQUEST, Scope.REQUEST)
    busy = groq.classify(429, {"retry-after": "2"}, error(429, "Rate limit reached for model `m` on tokens").json())
    assert busy.kind is FailureKind.RATE_LIMIT  # an ordinary 429 still benches the model

    server.on(first.id, too_large, ok(model=first.id))
    ai = make(server, clock, groq)
    assert ai.chat("hi", model=[first.id, second.id]).requested_model == second.id
    assert ai.chat("hi", model=first.id).requested_model == first.id  # not cooled down


def test_groq_daily_window_is_read_as_a_rolling_window():
    # Headers recorded on 2026-11-06 (docs/research/2026-11-06-chat-app-load-test/data/groq-probe.jsonl): 2 used, 2 * 86.4 s to full.
    snapshots = Groq(api_key="k").rate_snapshots(
        {
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": "998",
            "x-ratelimit-reset-requests": "2m52.8s",
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "7807",
            "x-ratelimit-reset-tokens": "1.447s",
        }
    )
    day = next(s for s in snapshots if s.per == "day")
    assert day.rolling is True and day.reset_in == pytest.approx(172.8)
    tx: dict = {}
    now = 1_700_000_000.0
    limit = quota_observe(tx, "groq", "m", day, now, "UTC")
    assert tx[limit.key("groq", "m")]["tat"] == pytest.approx(now + day.reset_in, abs=1e-6)  # GCRA agrees


def test_ovh_kong_headers_are_a_fixed_minute():
    headers = {
        "x-ratelimit-limit-minute": "2",
        "x-ratelimit-remaining-minute": "1",
        "ratelimit-limit": "2",
        "ratelimit-remaining": "1",
        "ratelimit-reset": "44",
    }  # as OVHcloud sent them on 2026-11-06
    [snapshot] = OVH().rate_snapshots(headers)
    assert (snapshot.per, snapshot.unit, snapshot.limit, snapshot.remaining) == ("minute", "requests", 2, 1)
    assert (snapshot.reset_in, snapshot.rolling) == (44, False)


def test_fixed_minute_window_waits_for_its_reset_and_repeats():
    tx: dict = {}
    now = 1000.0
    quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", 2, 0, reset_in=44.0, rolling=False), now, "UTC")
    limits, cost = [rpm(2)], Cost(1, 0)  # the declared window shares the learned one's counter
    end = now + 44
    assert quota_ready_at(tx, limits, "p", "m", cost, now + 31, "UTC") == end + EDGE_MARGIN  # not GCRA's 30 s
    at = end + EDGE_MARGIN
    for _ in range(2):  # the next minute is whole
        assert quota_ready_at(tx, limits, "p", "m", cost, at, "UTC") == at
        quota_charge(tx, limits, "p", "m", cost, at, "UTC")
    assert quota_ready_at(tx, limits, "p", "m", cost, at, "UTC") == end + 60 + EDGE_MARGIN
    later = end + 190  # two quiet minutes later
    assert quota_ready_at(tx, limits, "p", "m", cost, later, "UTC") == later
    for _ in range(2):
        quota_charge(tx, limits, "p", "m", cost, later, "UTC")
    assert quota_ready_at(tx, limits, "p", "m", cost, later, "UTC") == end + 240 + EDGE_MARGIN


def test_fixed_minute_without_a_reset_stays_rolling():
    tx: dict = {}
    limit = quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", 2, 0, rolling=False), 1000.0, "UTC")
    assert "tat" in tx[limit.key("p", "m")]


def _kong_minute(clock: FakeClock, limit: int, start: float):
    """OVHcloud-like platform: fixed minutes from ``start``, counted on acceptance, Kong headers."""
    counts: dict[int, int] = {}

    def reply(body: dict) -> httpx.Response:
        window = math.floor((clock.now - start) / 60)
        counts[window] = counts.get(window, 0) + 1
        left = start + (window + 1) * 60 - clock.now
        if counts[window] > limit:
            return error(429, "API rate limit exceeded", headers={"Retry-After": str(math.ceil(left))})
        response = ok(model=body["model"])
        remaining = str(limit - counts[window])
        response.headers.update(
            {
                "x-ratelimit-limit-minute": str(limit),
                "x-ratelimit-remaining-minute": remaining,
                "ratelimit-remaining": remaining,
                "ratelimit-reset": str(int(left)),  # whole seconds, rounded down: the worst case
            }
        )
        return response

    return reply


def test_ovh_requests_wait_for_the_fixed_minute(clock):
    server = FakeServer()
    ovh = OVH(http_client=server.client())
    model = ovh.list_models()[0].id
    server.on(model, _kong_minute(clock, 2, start=clock.now - 15.3))  # 44.7 s left in this minute
    ai = make(server, clock, ovh, max_wait=120)
    for _ in range(4):
        ai.chat("hi", model=model)
    assert len(server.calls) == 4  # no 429: a rolling window would have tried again after 31 s
    assert clock.sleeps == [pytest.approx(44 + EDGE_MARGIN)]


def _kong(remaining: int, reset: int, limit: int = 2) -> dict[str, str]:
    return {
        "x-ratelimit-limit-minute": str(limit),
        "x-ratelimit-remaining-minute": str(remaining),
        "ratelimit-reset": str(reset),
    }


def test_negative_kong_limit_falls_back_to_reported_request_window(server, clock):
    headers = _kong(0, 42, limit=-1)
    headers.update({"x-ratelimit-limit-requests-minute": "1", "x-ratelimit-remaining-requests-minute": "0"})
    server.on("m", ok(model="m", headers=headers))
    with make(server, clock, OVH(models=["m"], http_client=server.client())) as ai:
        assert ai.chat("hi").text == "hello"
        with pytest.raises(ExhaustedError) as info:
            ai.chat("hi")
    assert info.value.next_available_in == pytest.approx(60 + EDGE_MARGIN)
    assert len(server.calls) == 1


def _ovh_plans(server: FakeServer, clock: FakeClock):
    ovh = OVH(http_client=server.client())
    model = ovh.list_models()[0].id
    ai = make(server, clock, ovh, max_wait=120)
    router = ai._router

    def plan():
        request = router.prepare("hi", None, model, (), None, {})
        return router.plan(request, router.order(request, ai._pools(), turn=0), max_attempts=None, deadline=None)

    return ovh, plan


def test_late_headers_of_a_fixed_minute_do_not_free_it(server, clock):
    ovh, plan = _ovh_plans(server, clock)
    first, second = plan(), plan()
    assert not isinstance(first.next(), Wait) and not isinstance(second.next(), Wait)
    # The platform counted the first request before the second, but the responses come back swapped,
    # and a third request goes out in between.
    second.admitted(ovh.rate_snapshots(_kong(2, 40, limit=4)))
    assert not isinstance(plan().next(), Wait)
    first.admitted(ovh.rate_snapshots(_kong(3, 40, limit=4)))
    assert not isinstance(plan().next(), Wait)  # the fourth and last request of this minute
    fifth = plan().next()
    assert isinstance(fifth, Wait) and fifth.delay == pytest.approx(40 + EDGE_MARGIN)


def test_late_headers_of_an_ended_fixed_minute_are_ignored(server, clock):
    ovh, plan = _ovh_plans(server, clock)
    late, current = plan(), plan()
    assert not isinstance(late.next(), Wait)
    clock.now += 0.5
    assert not isinstance(current.next(), Wait)  # the minute turned over while the first was on its way
    current.admitted(ovh.rate_snapshots(_kong(1, 59)))  # counted in the new minute
    late.admitted(ovh.rate_snapshots(_kong(0, 0)))  # counted in the old one, handled afterwards
    assert not isinstance(plan().next(), Wait)  # the new minute's second request
    fourth = plan().next()
    assert isinstance(fourth, Wait) and fourth.delay == pytest.approx(59 + EDGE_MARGIN)


def test_late_request_readings_of_a_rolling_window_are_ignored():
    tx: dict = {}
    now, limits, cost = 1000.0, [rpm(10)], Cost(1, 0)
    # The platform counted two concurrent requests as the 5th and the 6th of the window.
    key = quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", 10, 4), now, "UTC").key("p", "m")
    quota_charge(tx, limits, "p", "m", cost, now, "UTC")  # a 7th goes out meanwhile
    pending_add(tx, "seventh", [(key, 1.0)], now + 300)
    quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", 10, 5), now + 0.01, "UTC")  # the 5th's, late
    at = now + 0.02
    for _ in range(3):
        assert quota_ready_at(tx, limits, "p", "m", cost, at, "UTC") == at
        quota_charge(tx, limits, "p", "m", cost, at, "UTC")
    assert quota_ready_at(tx, limits, "p", "m", cost, at, "UTC") > at + 1  # an 11th would be one too many


def test_lower_token_readings_are_taken_unless_their_window_ended():
    """Platforms hand unused output back, so a token count can drop for real within a window."""
    tx: dict = {}
    now = 1000.0
    rolling = quota_observe(tx, "p", "m1", RateSnapshot("minute", "tokens", 8000, 2000), now, "UTC")
    quota_observe(tx, "p", "m1", RateSnapshot("minute", "tokens", 8000, 7000), now + 1, "UTC")
    assert tx[rolling.key("p", "m1")]["tat"] == pytest.approx(now + 1 + 1000 * 60 / 8000)

    def minute(remaining: float, reset: float) -> RateSnapshot:
        return RateSnapshot("minute", "tokens", 8000, remaining, reset_in=reset, rolling=False)

    key = quota_observe(tx, "p", "m2", minute(7000, 59.0), now, "UTC").key("p", "m2")  # a new minute
    quota_observe(tx, "p", "m2", minute(0, 0.0), now + 0.1, "UTC")  # the previous minute's, handled late
    assert tx[key]["used"] == 1000
    quota_observe(tx, "p", "m2", minute(7500, 58.0), now + 1, "UTC")  # unused output handed back
    assert tx[key]["used"] == 500


def test_same_window_token_until_does_not_move_backward():
    """Token seen may drop, but a same-window until must not reopen the day early."""
    tx: dict = {}
    now = 10_000.0
    key = quota_observe(tx, "p", "m", RateSnapshot("day", "tokens", 1000, 100, reset_in=3600), now, "UTC").key("p", "m")
    assert tx[key]["until"] == pytest.approx(now + 3600)
    quota_observe(tx, "p", "m", RateSnapshot("day", "tokens", 1000, 200, reset_in=-50), now, "UTC")
    assert tx[key]["seen"] == 800  # unused tokens handed back
    assert tx[key]["until"] == pytest.approx(now + 3600)
    assert quota_ready_at(tx, [tpd(1000)], "p", "m", Cost(0, 500), now, "UTC") > now


def test_month_readings_keep_seen_across_short_until_drift():
    """Month half-window is weeks, so a 2-day until drift is still the same calendar month."""
    tx: dict = {}
    now = 1_000_000.0
    key = quota_observe(
        tx,
        "p",
        "*",
        RateSnapshot("month", "requests", 1000, 10, scope="provider", reset_in=20 * 86400),
        now,
        "UTC",
    ).key("p", "*")
    assert tx[key]["seen"] == 990
    quota_observe(
        tx,
        "p",
        "*",
        RateSnapshot("month", "requests", 1000, 900, scope="provider", reset_in=20 * 86400 + 2 * 86400),
        now + 10,
        "UTC",
    )
    assert tx[key]["seen"] == 990


def test_rolling_request_served_survives_limit_amount_change():
    """A later header with a different limit amount must not forget requests already counted."""
    tx: dict = {}
    now = 1000.0
    key = quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", 10, 5, rolling=True), now, "UTC").key("p", "m")
    served = tx[key]["served"]
    assert served == pytest.approx(now + 5 * 6.0)
    quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", 60, 60, rolling=True), now + 1, "UTC")
    assert tx[key]["amount"] == 60
    assert tx[key]["served"] == pytest.approx(served)
    assert tx[key]["tat"] >= served


def test_groq_charges_its_chat_template_too(server, clock):
    groq = Groq(api_key="k", http_client=server.client())
    model = groq.list_models()[0].id
    ai = make(server, clock, groq)
    router, prompt = ai._router, "x" * 40  # 10 tokens by the generic estimate

    def cost(provider: Provider, **params) -> float:
        return router.cost(provider, router.prepare(prompt, None, model, (), None, params)).tokens

    assert cost(groq) == 10 + 80 + 512  # Groq's reserve without max_tokens is unpredictable (2-961 seen)
    assert cost(groq, max_tokens=100) == 10 + 80 + 100
    assert cost(groq, max_tokens=0) == 10 + 80  # zero output reserve still needs the chat template
    assert cost(make_provider(server)) == 10 + 512  # other platforms keep the generic estimate

    ai.chat(prompt, model=model)  # the fake reports 4 tokens of usage and no limit headers
    with router.store.transaction() as tx:
        minute = tx[f"q:{groq.state_id}:{model}:minute:tokens"]
        day = tx[f"q:{groq.state_id}:{model}:day:tokens"]
    assert minute["tat"] == pytest.approx(clock.now + 4 * 60 / 8000, abs=1e-6)  # settled from what was charged
    assert day["used"] == 4


def test_suffixed_headers_name_their_window():
    snapshots = Provider("c", "https://c.example").rate_snapshots(
        {
            "x-ratelimit-limit-requests-day": "14400",
            "x-ratelimit-remaining-requests-day": "14399",
            "x-ratelimit-limit-tokens-minute": "30000",
            "x-ratelimit-remaining-tokens-minute": "29000",
            "x-ratelimit-limit-requests": "30",  # unsuffixed: window unknown for a generic provider
            "x-ratelimit-remaining-requests": "29",
        }
    )
    assert sorted((s.per, s.unit, s.limit, s.remaining) for s in snapshots) == [
        ("day", "requests", 14400, 14399),
        ("minute", "tokens", 30000, 29000),
    ]


def test_limit_metadata_and_globs():
    limit = Limit(20, "day", models=("gpt-oss-*",), source="docs", last_verified="2026-11-06")
    assert limit.applies_to("gpt-oss-120b")
    assert not limit.applies_to("llama")
    assert limit.key("p", "gpt-oss-120b") == "q:p:gpt-oss-120b:day:requests"
    assert Limit(1, "minute", scope="provider").key("p", "x") == "q:p:*:minute:requests"


def test_observe_upserts_learned_limits_by_identity(clock):
    store = MemoryStore()
    provider = Provider("p", "https://p.example/v1", api_key="k", models=["m1"])
    ai = make(FakeServer(), clock, provider, store=store)
    first = [RateSnapshot("minute", "requests", 10, 9), RateSnapshot("day", "tokens", 1000, 900, scope="provider")]
    second = [RateSnapshot("minute", "requests", 20, 19)]  # same identity, new amount
    ai._router.observe("p", "m1", first)
    ai._router.observe("p", "m1", second)
    with store.transaction() as tx:
        registry = list(tx[_learned_key(provider.state_id)])
    assert registry == [
        {"per": "day", "unit": "tokens", "scope": "provider", "model": None, "amount": 1000},
        {"per": "minute", "unit": "requests", "scope": "model", "model": "m1", "amount": 20},
    ]


def test_malformed_learned_limits_do_not_hide_valid_windows(clock):
    provider = make_provider(FakeServer())
    ai = make(FakeServer(), clock, provider)
    key = _learned_key(provider.state_id)
    valid = {"per": "day", "unit": "requests", "scope": "model", "model": "m1", "amount": 8}
    with ai._router.store.transaction() as tx:
        malformed = [valid | {field: value} for field in ("per", "unit", "scope") for value in ([], {})]
        tx[key] = [*malformed, valid | {"amount": 10**400}, valid]
        limits = ai._router._limits(tx, provider, "m1")
        assert [(limit.per, limit.amount) for limit in limits] == [("day", 8)]
    ai._router.observe("p", "m1", [RateSnapshot("day", "requests", 12, 11)])
    with ai._router.store.transaction() as tx:
        assert tx[key] == [valid | {"amount": 12}]


def test_compiled_globs_match_fnmatchcase():
    patterns = ("*flash*", "provider:exact", "a_b%", "*-mini*", "CASE", "")
    samples = (
        "xflashy",
        "flash",
        "provider:exact",
        "a_b%",
        "foo-mini-bar",
        "CASE",
        "case",
        "plain",
        "",
    )
    assert Limit(1, "minute").applies_to("anything")  # models is None
    for pattern in patterns:
        limit = Limit(1, "minute", models=(pattern,))
        for sample in samples:
            assert limit.applies_to(sample) is fnmatch.fnmatchcase(sample, pattern)
    models = [
        ModelInfo(provider="p", id="flash-lite"),
        ModelInfo(provider="p", id="other"),
        ModelInfo(provider="provider", id="exact"),
    ]
    for model in models:
        expected = next(
            (
                i
                for i, pattern in enumerate(patterns)
                if fnmatch.fnmatchcase(model.key, pattern) or fnmatch.fnmatchcase(model.id, pattern)
            ),
            len(patterns),
        )
        assert _rank(model, patterns) == expected
        assert _rank(model, []) == 0


def test_order_reuses_explicit_model_ranks(clock):
    """Explicit ``models`` filter and prefer-order share the same ``_rank`` values."""
    provider = make_provider(FakeServer(), name="p", models=["flash-lite", "other", "flash"])
    ai = make(FakeServer(), clock, provider)
    request = ai._router.prepare("hi", None, ["*flash*", "other"], (), None, {})
    ordered = ai._router.order(request, ai._pools(), turn=0)
    assert [m.id for m in ordered] == ["flash-lite", "flash", "other"]


def test_status_single_pass_reads_models_for_all_providers(clock):
    store = MemoryStore()
    first = make(FakeServer(), clock, make_provider(FakeServer(), name="a", models=["m1"]), store=store)
    second = make(FakeServer(), clock, make_provider(FakeServer(), name="b", models=["m2"]), store=store)
    with store.transaction() as tx:
        tx[f"cd:m:{first.providers[0].state_id}|m1"] = {"until": clock.now + 10, "failures": 1}
        tx[f"cd:m:{second.providers[0].state_id}|m2"] = {"until": clock.now + 20, "failures": 1}
        tx[f"cd:m:{second.providers[0].state_id}|broken"] = {"until": 10**500}
        tx[f"cd:p:{first.providers[0].state_id}"] = {"until": clock.now + 5, "failures": 1}
    combined = FreeAI(
        [first.providers[0], second.providers[0]], clock=clock, sleep=clock.sleep, store=store, max_wait=0.0
    )
    assert combined.status() == {"models": {"a:m1": 10.0, "b:m2": 20.0}, "providers": {"a": 5.0}}


def test_clients_share_quota_when_the_supplied_store_starts_empty(clock, server):
    class SizedStore(MemoryStore):
        def __len__(self):
            with self.transaction() as tx:
                return len(tx)

    store = SizedStore()

    def client():
        return make(server, clock, make_provider(server, models=["m1"], limits=[rpm(1)]), store=store)

    with client() as first, client() as second:
        first.chat("one")
        with pytest.raises(ExhaustedError):
            second.chat("two")
    assert server.models_called == ["m1"]


def test_sqlite_store_shares_cooldowns_between_clients(tmp_path, clock):
    path = tmp_path / "state.db"
    server = FakeServer()
    server.on("m1", error(429, "slow down", headers={"Retry-After": "40"}))
    first = make(server, clock, make_provider(server), store=SQLiteStore(path))
    assert first.chat("hi").requested_model == "m2"

    other = FakeServer()
    second = make(other, clock, make_provider(other), store=SQLiteStore(path))  # another process
    assert second.status()["models"] == {"p:m1": 40}
    assert second.chat("hi").requested_model == "m2"
    assert other.models_called == ["m2"]


@pytest.mark.parametrize("until", ["NaN", math.nan])
def test_nan_model_cooldown_preserves_provider_wait(until, clock, server):
    provider = make_provider(server, models=["m1"])
    store = MemoryStore()
    with make(server, clock, provider, store=store) as ai:
        with store.transaction() as tx:
            tx[f"cd:m:{provider.state_id}|m1"] = {"until": until, "failures": 2}
            tx[f"cd:p:{provider.state_id}"] = {"until": clock.now + 10}
        assert ai.status() == {"models": {}, "providers": {"p": 10}}
        with pytest.raises(ExhaustedError) as blocked:
            ai.chat("hi")
        assert blocked.value.next_available_in == 10
        assert not server.calls
        clock.now += 10
        assert ai.chat("hi").requested_model == "m1"
        assert ai.status() == {"models": {}, "providers": {}}


def test_stream_header_write_rollback_clears_pending_but_keeps_charge(tmp_path, clock):
    server = FakeServer().on(
        "m1", ok(headers={"x-ratelimit-limit-requests-day": "50", "x-ratelimit-remaining-requests-day": "49"})
    )
    store = SQLiteStore(tmp_path / "state.db")
    provider = make_provider(server, models=["m1"], limits=[rpm(1)])
    store._conn().execute(
        "CREATE TRIGGER fail_registry BEFORE INSERT ON freeai_state WHEN NEW.key LIKE 'ql:%' "
        "BEGIN SELECT RAISE(ABORT, 'registry unavailable'); END"
    )
    try:
        with make(server, clock, provider, store=store) as ai:
            with pytest.raises(sqlite3.IntegrityError, match="registry unavailable"):
                list(ai.stream("hi"))
            with store.transaction() as tx:
                assert not any(key.startswith("p:") for key in tx)
            with pytest.raises(ExhaustedError) as info:
                ai.chat("next", max_wait=0)
            assert info.value.next_available_in == pytest.approx(61)
        assert server.models_called == ["m1"]
    finally:
        store.close()


def test_sqlite_store_keeps_infinite_auth_cooldown_and_isolates_keys(tmp_path, clock):
    path = tmp_path / "state.db"
    server = FakeServer()
    server.on("m1", error(401, "bad key"))
    with closing(SQLiteStore(path)) as store, pytest.raises(ExhaustedError, match="check the API keys"):
        make(server, clock, make_provider(server, models=["m1"]), store=store).chat("hi")

    with closing(SQLiteStore(path)) as store:
        reopened = make(server, clock, make_provider(server, models=["m1"]), store=store)
        assert math.isinf(reopened.status()["providers"]["p"])

    fresh = Provider("p", "https://p.example/v1", api_key="new-key", models=["m1"], http_client=FakeServer().client())
    with closing(SQLiteStore(path)) as store:
        assert make(server, clock, fresh, store=store).status()["providers"] == {}  # a new key is a new account


def test_failure_kind_rejected_has_no_cooldown():
    from freeai import CooldownPolicy

    assert CooldownPolicy().duration(FailureKind.REJECTED, 3, None) == 0


@pytest.mark.parametrize(
    ("fault", "error", "message"),
    [
        ("malformed", sqlite3.DatabaseError, "not a database"),
        ("schema", sqlite3.OperationalError, "index named freeai_state"),
    ],
)
def test_sqlite_setup_failure_closes_owned_connection(tmp_path, monkeypatch, fault, error, message):
    path = tmp_path / "state.db"
    if fault == "malformed":
        path.write_bytes(b"not a SQLite database" * 20)
    else:
        with closing(sqlite3.connect(path)) as setup:
            setup.execute("CREATE TABLE existing (value TEXT)")
            setup.execute("CREATE INDEX freeai_state ON existing(value)")

    connect = sqlite3.connect
    opened = []

    def track(*args, **kwargs):
        conn = connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", track)
    with pytest.raises(error, match=message):
        SQLiteStore(path)
    (conn,) = opened
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")


@pytest.mark.parametrize("late", [False, True], ids=["initial", "after-catalog"])
@pytest.mark.parametrize("failure_type", [KeyboardInterrupt, OSError])
def test_failed_quota_read_retries_before_next_chat(server, late, failure_type):
    failure = failure_type()

    class Target(OpenRouter):
        def quota_may_fetch(self):
            return not late

        def refresh_quota(self):
            snapshots = super().refresh_quota()
            if server.paths.count("/target/key") == 1:
                raise failure
            return snapshots

    with server.client() as http:
        target = Target("k", models=["m"], base_url="https://test.example/target", http_client=http)
        providers = [target]
        if late:
            providers.append(
                OpenRouter("k", name="early", models=["other"], base_url="https://test.example/early", http_client=http)
            )
        with FreeAI(providers, max_wait=0) as ai:
            with pytest.raises(failure_type) as caught:
                ai.chat("first", model="m")
            assert caught.value is failure
            server.daily.update(used=50, limit=50, remaining=0)
            for _ in range(2):
                with pytest.raises(ExhaustedError, match="rate limited"):
                    ai.chat("next", model="m")
    assert server.paths == (["/early/key"] if late else []) + ["/target/key"] * 2
    assert not server.calls


def test_quota_warmup_retries_after_a_busy_store(server, clock, tmp_path):
    path = tmp_path / "quota.db"
    with closing(SQLiteStore(path, timeout=0)) as store, closing(SQLiteStore(path)) as peer, server.client() as http:
        provider = OpenRouter("k", models=["m"], http_client=http)
        with FreeAI(provider, store=store, clock=clock, max_wait=0) as ai:
            with peer.transaction(), pytest.raises(sqlite3.OperationalError) as busy:
                ai.chat("first")
            assert busy.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            server.daily.update(used=50, limit=50, remaining=0)
            with pytest.raises(ExhaustedError, match="rate limited"):
                ai.chat("next")
    assert server.paths == ["/api/v1/key"] * 2
    assert not server.calls


def test_quota_warmup_does_not_repeat_after_unacknowledged_commit(server):
    failure = OSError("commit acknowledgement lost")

    class Store(MemoryStore):
        fail_once = True

        @contextmanager
        def transaction(self):
            with super().transaction() as tx:
                yield tx
            if self.fail_once:
                self.fail_once = False
                raise failure

    with server.client() as http:
        provider = OpenRouter("k", models=["m"], http_client=http)
        with FreeAI(provider, store=Store(), max_wait=0) as ai:
            with pytest.raises(OSError) as caught:
                ai.chat("first")
            assert caught.value is failure
            assert ai.chat("next").requested_model == "m"
    assert server.paths == ["/api/v1/key"]
    assert server.models_called == ["m"]


def test_sqlite_view_setup_interrupt_releases_writer(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    interrupted = KeyboardInterrupt()

    def interrupt(conn):
        raise interrupted

    with closing(SQLiteStore(path)) as store, closing(SQLiteStore(path, timeout=0)) as peer:
        with monkeypatch.context() as patch:
            patch.setattr("freeai.state._SQLiteView", interrupt)
            with pytest.raises(KeyboardInterrupt) as caught, store.transaction():
                pytest.fail("transaction body ran after setup failed")
            assert caught.value is interrupted
        with peer.transaction() as tx:
            tx["peer"] = "committed"
        with store.transaction() as tx:
            assert tx["peer"] == "committed"


def test_sqlite_completed_close_preserves_transaction_interrupt(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "state.db"
    failure = KeyboardInterrupt()
    with (
        closing(SQLiteStore(path)) as store,
        closing(SQLiteStore(path, timeout=0)) as peer,
        ThreadPoolExecutor(1) as pool,
    ):
        with store.transaction() as tx:
            tx["previous"] = 1
        with pytest.raises(KeyboardInterrupt) as caught, store.transaction() as tx:
            del tx["previous"]
            tx.flush()  # the delete reached SQLite but has not committed
            with pytest.raises(sqlite3.OperationalError) as busy, peer.transaction():
                pytest.fail("peer acquired the active write transaction")
            assert busy.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
            pool.submit(store.close).result(timeout=5)
            raise failure
        assert caught.value is failure
        with peer.transaction() as tx:
            assert tx["previous"] == 1
            tx["next"] = 2


def test_sqlite_full_preserves_the_write_error_and_rolls_back(tmp_path):
    path = tmp_path / "state.db"
    with closing(SQLiteStore(path)) as store, closing(SQLiteStore(path, timeout=0)) as peer:
        with store.transaction() as tx:
            tx["previous"] = 1
        conn = store._conn()
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={pages}")
        with pytest.raises(sqlite3.OperationalError) as caught, store.transaction() as tx:
            del tx["previous"]
            tx["large"] = "x" * (2 * page_size)
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_FULL
        with peer.transaction() as tx:
            assert dict(tx) == {"previous": 1}
            tx["next"] = 2
        with store.transaction() as tx:
            assert tx["next"] == 2


def test_sqlite_json_error_rolls_back_and_releases_writer(tmp_path):
    path = tmp_path / "state.db"
    with closing(SQLiteStore(path)) as store, closing(SQLiteStore(path, timeout=0)) as peer:
        with store.transaction() as tx:
            tx["previous"] = 1
        with pytest.raises(TypeError, match="not JSON serializable"), store.transaction() as tx:
            del tx["previous"]
            tx["invalid"] = object()
        with peer.transaction() as tx:
            assert dict(tx) == {"previous": 1}
            tx["next"] = 2
        with store.transaction() as tx:
            assert tx["next"] == 2


def test_sqlite_flush_stores_compact_json(tmp_path):
    store = SQLiteStore(tmp_path / "compact.db")
    try:
        payload = {"until": 100.0, "failures": 2}
        with store.transaction() as tx:
            tx["k"] = payload
        row = store._conn().execute("SELECT value FROM freeai_state WHERE key = ?", ("k",)).fetchone()
        assert row is not None
        assert row[0] == json.dumps(payload, separators=(",", ":"))
        with store.transaction() as tx:
            assert tx["k"] == payload
    finally:
        store.close()


def test_sqlite_key_order_is_stable_after_a_value_update(tmp_path):
    path = tmp_path / "state.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA encoding='UTF-16le'")
        conn.execute("CREATE TABLE existing (id INTEGER)")  # persist the encoding before opening the store
    with closing(SQLiteStore(path)) as store:
        with store.transaction() as tx:
            tx["\u0100"] = 1
            tx["A"] = 2
        with store.transaction() as tx:
            # UTF-16LE byte order puts U+0100 before A; both views use Python string order.
            assert list(tx) == ["A", "\u0100"]
            tx["A"] = 3
            assert list(tx) == ["A", "\u0100"]


def test_sqlite_literal_prefix_reads_include_transaction_changes(tmp_path):
    store = SQLiteStore(tmp_path / "prefix.db")
    try:
        with store.transaction() as tx:
            tx["cd:m:sid|alpha"] = {"until": 100.0, "failures": 1}
            tx["cd:m:sid|beta"] = {"until": 100.0, "failures": 1}
            tx["cd:m:other|gamma"] = {"until": 100.0, "failures": 1}
            tx["cd:m:sid_x|delta"] = {"until": 100.0, "failures": 1}
            tx["plain%one"] = {"until": 100.0, "failures": 1}
            tx["plainXone"] = {"until": 100.0, "failures": 1}
            tx["CaseKey"] = {"until": 100.0, "failures": 1}

        with store.transaction() as tx:
            prefix = "cd:m:sid|"
            assert list(tx.keys_with_prefix(prefix)) == ["cd:m:sid|alpha", "cd:m:sid|beta"]
            assert sorted(k for k in tx if k.startswith(prefix)) == list(tx.keys_with_prefix(prefix))
            assert [k for k, _ in tx.items_with_prefix(prefix)] == list(tx.keys_with_prefix(prefix))
            assert cooldown_snapshot(tx, prefix, now=50.0) == {"alpha": 50.0, "beta": 50.0}
            for key, entry in tx.items_with_prefix(prefix):
                assert entry == tx[key]

            assert list(tx.keys_with_prefix("plain%")) == ["plain%one"]
            assert "plainXone" not in tx.keys_with_prefix("plain%")
            assert list(tx.keys_with_prefix("case")) == []
            assert list(tx.keys_with_prefix("cd:m:sid_")) == ["cd:m:sid_x|delta"]

            tx["cd:m:sid|dirty"] = {"until": 100.0, "failures": 1}
            del tx["cd:m:sid|alpha"]
            assert list(tx.keys_with_prefix(prefix)) == ["cd:m:sid|beta", "cd:m:sid|dirty"]
            assert sorted(k for k in tx if k.startswith(prefix)) == list(tx.keys_with_prefix(prefix))
            assert [k for k, _ in tx.items_with_prefix(prefix)] == list(tx.keys_with_prefix(prefix))
            assert cooldown_snapshot(tx, prefix, now=50.0) == {"beta": 50.0, "dirty": 50.0}
    finally:
        store.close()


def test_sqlite_prefix_scan_omits_corrupt_rows_and_commits_their_removal(tmp_path):
    path = tmp_path / "state.db"
    with closing(SQLiteStore(path)) as store, closing(sqlite3.connect(path)) as peer:
        peer.executemany("INSERT INTO freeai_state VALUES (?, ?)", [("p:a", "1"), ("p:b", "{"), ("p:c", "3")])
        peer.commit()
        with store.transaction() as tx:
            assert list(tx.items_with_prefix("p:")) == [("p:a", 1), ("p:c", 3)]
        assert peer.execute("SELECT COUNT(*) FROM freeai_state WHERE key = 'p:b'").fetchone() == (0,)


def test_sqlite_cooldown_scan_skips_oversized_neighbor(server, clock, tmp_path):
    provider = make_provider(server, models=["cool", "ready"])
    pending_key = "p:q:peer:m:day:requests"
    pending = {str(i): [1, 1500, 990] for i in range(250)}
    with closing(SQLiteStore(tmp_path / "state.db")) as store, make(server, clock, provider, store=store) as ai:
        with store.transaction() as tx:
            tx[_model_key(provider.state_id, "cool")] = {"until": clock.now + 30}
            tx[pending_key] = pending
        conn = store._conn()
        previous = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1024)
        try:
            assert ai.status() == {"models": {"p:cool": 30}, "providers": {}}
            assert ai.chat("hello").text == "hello"
            assert server.models_called == ["ready"]
        finally:
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, previous)
        with store.transaction() as tx:
            assert tx[pending_key] == pending


def test_memory_keys_with_prefix_matches_iter():
    store = MemoryStore()
    with store.transaction() as tx:
        tx["cd:m:sid|alpha"] = {"until": 100.0, "failures": 1}
        tx["cd:m:sid|beta"] = {"until": 100.0, "failures": 1}
        tx["cd:m:other|gamma"] = {"until": 100.0, "failures": 1}
        tx["q:sid|*:minute:requests"] = {"used": 1}
        prefix = "cd:m:sid|"
        assert list(tx.keys_with_prefix(prefix)) == ["cd:m:sid|alpha", "cd:m:sid|beta"]
        assert sorted(k for k in tx if k.startswith(prefix)) == list(tx.keys_with_prefix(prefix))
        assert [k for k, _ in tx.items_with_prefix(prefix)] == list(tx.keys_with_prefix(prefix))
        assert cooldown_snapshot(tx, prefix, now=50.0) == {"alpha": 50.0, "beta": 50.0}
        for key, entry in tx.items_with_prefix(prefix):
            assert entry == tx[key]
        del tx["cd:m:sid|alpha"]
        tx["cd:m:sid|dirty"] = {"until": 100.0, "failures": 1}
        assert list(tx.keys_with_prefix(prefix)) == ["cd:m:sid|beta", "cd:m:sid|dirty"]
        assert cooldown_snapshot(tx, prefix, now=50.0) == {"beta": 50.0, "dirty": 50.0}


# -- header snapshots and requests the platform has not counted yet -----------------------------


def _counting(limit: int, on_request=None):
    """A platform that counts each request when it accepts it and reports what is left."""
    accepted: list[dict] = []

    def reply(body: dict) -> httpx.Response:
        if on_request is not None:
            on_request(accepted)
        accepted.append(body)
        left = {"x-ratelimit-limit-requests-minute": str(limit)}
        left["x-ratelimit-remaining-requests-minute"] = str(max(0, limit - len(accepted)))
        response = sse(delta("hi"), delta(finish="stop")) if body.get("stream") else ok(model=body["model"])
        response.headers.update(left)
        return response

    return reply


def _pending(ai) -> list[str]:
    """Reservations still recorded in the store (none once every request is over)."""
    with ai._router.store.transaction() as tx:
        return [key for key in tx if key.startswith("p:")]


def test_snapshot_keeps_reservations_the_platform_has_not_accepted(server, clock):
    # One request is still on its way (reserved here, not yet counted there) while two others are
    # answered. Overwriting the counter with the server's view would forget the first one.
    outcomes: list[str] = []
    entered: list[bool] = []

    def meanwhile(accepted: list[dict]) -> None:
        if entered:
            return  # one of the inner requests
        entered.append(True)
        for _ in range(3):
            try:
                ai.chat("inner")
                outcomes.append("sent")
            except ExhaustedError:
                outcomes.append("blocked")

    server.on("m1", _counting(3, meanwhile))
    ai = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(3)]))
    ai.chat("outer")
    assert outcomes == ["sent", "sent", "blocked"]  # the outer request still holds the third slot
    assert _pending(ai) == []


def test_accepted_streams_are_counted_once(server, clock):
    # Stream headers mean the platform accepted (and counted) the request, so the next headers
    # already include it. Ending a stream must not re-apply its older headers either.
    server.on("m1", _counting(3))
    ai = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(3)]))
    first, second = ai.stream("hi"), ai.stream("hi")
    next(first)
    next(second)
    ai.chat("hi")  # third of three
    for finish in (lambda: None, lambda: (list(first), list(second))):
        finish()
        with pytest.raises(ExhaustedError) as info:
            ai.chat("hi")
        assert info.value.next_available_in == pytest.approx(20.0 + EDGE_MARGIN)  # three used, not five or one
    assert _pending(ai) == []


def test_ending_a_stream_does_not_reapply_its_token_reading(server, clock):
    # A stale request count is ignored anyway (counts never drop), but token counts can drop for
    # real when unused output is handed back, so an older token reading would be taken as is.
    left = iter(["7000", "5000"])

    def reply(body: dict) -> httpx.Response:
        response = sse(delta("hi"), delta(finish="stop"))
        response.headers.update(
            {"x-ratelimit-limit-tokens-minute": "8000", "x-ratelimit-remaining-tokens-minute": next(left)}
        )
        return response

    server.on("m1", reply)
    provider = make_provider(server, models=["m1"], limits=[tpm(8000)])
    ai = make(server, clock, provider)
    key = f"q:{provider.state_id}:m1:minute:tokens"

    def tat() -> float:
        with ai._router.store.transaction() as tx:
            return float(tx[key]["tat"])

    first, second = ai.stream("hi"), ai.stream("hi")
    next(first)  # 1000 tokens used
    next(second)  # 3000 tokens used: the platform's latest count
    assert tat() == pytest.approx(clock.now + 3000 * 60 / 8000)
    list(first)  # ends after the second stream's headers arrived
    assert tat() == pytest.approx(clock.now + 3000 * 60 / 8000)  # not back to 1000 used
    list(second)
    assert tat() == pytest.approx(clock.now + 3000 * 60 / 8000)


def test_async_streams_report_acceptance_too(server, clock):
    server.on("m1", _counting(3))
    provider = Provider(
        "p", "https://p.example/v1", api_key="k", models=["m1"], limits=[rpm(3)], async_http_client=server.aclient()
    )

    async def main():
        async with AsyncFreeAI([provider], clock=clock, max_wait=0.0) as ai:
            first, second = ai.stream("hi"), ai.stream("hi")
            await anext(first)
            await anext(second)
            await ai.chat("hi")
            for stream in (first, second):
                async for _ in stream:
                    pass
            with pytest.raises(ExhaustedError) as info:
                await ai.chat("hi")
            return info.value.next_available_in, _pending(ai)

    wait, pending = asyncio.run(main())
    assert wait == pytest.approx(20.0 + EDGE_MARGIN)
    assert pending == []


def test_observe_adds_unaccepted_reservations_to_the_server_count():
    now = 1_700_000_000.0
    key = "q:p:m:minute:requests"
    tx: dict = {key: {"tat": now + 9 * 6, "amount": 10}}  # local estimate: 9 of 10
    pending_add(tx, "elsewhere", [(key, 3.0)], expires_at=now + 300)
    snapshot = RateSnapshot("minute", "requests", limit=10, remaining=8)
    quota_observe(tx, "p", "m", snapshot, now, "UTC")
    assert tx[key]["tat"] - now == pytest.approx(5 * 6)  # 2 counted by the server + 3 not accepted yet


def test_reservations_of_a_dead_process_expire():
    now = 1_700_000_000.0
    key = "q:p:m:minute:requests"
    tx: dict = {}
    pending_add(tx, "dead", [(key, 3.0)], expires_at=now + 300)
    snapshot = RateSnapshot("minute", "requests", limit=10, remaining=8)
    quota_observe(tx, "p", "m", snapshot, now + 299, "UTC")
    assert tx[key]["tat"] - (now + 299) == pytest.approx(5 * 6)
    quota_observe(tx, "p", "m", snapshot, now + 301, "UTC")
    assert tx[key]["tat"] - (now + 301) == pytest.approx(2 * 6)
    assert "p:" + key not in tx  # pruned


@pytest.mark.parametrize("peers", [{}, {"other": [1, 1300, 1000]}], ids=["alone", "shared"])
def test_completion_drops_its_null_reservation(server, clock, tmp_path, peers):
    limit = rpd(5)
    provider = make_provider(server, models=["m"], limits=[limit])
    pending_key = "p:" + limit.key(provider.state_id, "m")
    path = tmp_path / "state.db"
    with closing(SQLiteStore(path)) as store, closing(SQLiteStore(path)) as peer:

        def reply(_request):
            with peer.transaction() as tx:
                (owner,) = tx[pending_key]
                tx[pending_key] = {owner: None, **peers}
            return ok()

        server.on("m", reply)
        with make(server, clock, provider, store=store) as ai:
            assert ai.chat("hi").text == "hello"
        with peer.transaction() as tx:
            if peers:
                assert tx[pending_key] == peers
            else:
                assert pending_key not in tx
            assert quota_used(tx, limit, provider.state_id, "m", clock.now, "UTC") == 1


def test_corrupt_pending_map_is_replaced():
    now = 1_700_000_000.0
    key = "q:p:m:minute:requests"
    pending_key = "p:" + key
    tx: dict = {pending_key: ["not", "a", "map"]}
    pending_add(tx, "r1", [(key, 2.0)], expires_at=now + 300)
    assert tx[pending_key] == {"r1": [2.0, now + 300]}
    tx[pending_key] = "corrupt"
    snapshot = RateSnapshot("minute", "requests", limit=10, remaining=8)
    quota_observe(tx, "p", "m", snapshot, now, "UTC")
    assert pending_key not in tx
    assert tx[key]["tat"] - now == pytest.approx(2 * 6)


def test_corrupt_pending_rows_are_skipped():
    from freeai.limits import _pending_total

    now = 1_700_000_000.0
    key = "q:p:m:minute:requests"
    pending_key = "p:" + key
    tx: dict = {
        pending_key: {
            "ok": [3.0, now + 300],
            "short": [1.0],
            "text": "nope",
            "expired": [9.0, now - 1],
            "oversized_amount": [10**400, now + 300],
            "oversized_expiry": [1.0, 10**400],
            "unknown_sent_at": [2.0, now + 300, -(10**400)],
        }
    }
    assert _pending_total(tx, key, now, reading_sent_at=now) == 5.0
    assert tx[pending_key] == {"ok": [3.0, now + 300], "unknown_sent_at": [2.0, now + 300]}


def test_oversized_reported_capacity_preserves_usage_and_enforces_the_declared_limit():
    now = 1_700_000_000.0
    limit = rpd(2)
    cost = Cost(1, 0)
    tx: dict = {}
    quota_observe(tx, "p", "m", RateSnapshot("day", "requests", 2, 1), now, "UTC")
    row = tx[limit.key("p", "m")]
    row["amount"] = 10**400

    assert quota_ready_at(tx, [limit], "p", "m", cost, now, "UTC") == now
    quota_charge(tx, [limit], "p", "m", cost, now, "UTC")
    assert tx[limit.key("p", "m")] == {"period": row["period"], "used": 2, "seen": 1}
    assert quota_ready_at(tx, [limit], "p", "m", cost, now, "UTC") > now


def test_corrupt_quota_and_observe_rows_are_ignored():
    import threading

    from freeai._observe import Observe
    from freeai._routing_types import _learned_key, _provider_key

    now = 1_700_000_000.0
    key = "q:p:m:minute:requests"
    tx: dict = {key: "corrupt"}
    quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", limit=10, remaining=8), now, "UTC")
    assert isinstance(tx[key], dict) and "tat" in tx[key]

    provider = Provider("p", "https://p.example/v1", api_key="k", models=["m"])
    store = MemoryStore()
    with store.transaction() as raw:
        raw[_learned_key(provider.state_id)] = "nope"
        raw[_provider_key(provider.state_id)] = "bad"
        raw[f"cd:m:{provider.state_id}|m"] = "bad"
    observe = Observe(
        lock=threading.Lock(),
        store=store,
        by_name={"p": provider},
        providers=[provider],
        clock=lambda: 50.0,
    )
    assert observe.status() == {"models": {}, "providers": {}}
    observe.observe("p", "m", [RateSnapshot("minute", "requests", limit=10, remaining=9)])
    with store.transaction() as raw:
        assert isinstance(raw[_learned_key(provider.state_id)], list)

    with store.transaction() as raw:
        raw[_learned_key(provider.state_id)] = [{"per": "minute"}]
    observe.observe("p", "m", [RateSnapshot("hour", "tokens", limit=100, remaining=50)])
    with store.transaction() as raw:
        rows = raw[_learned_key(provider.state_id)]
        assert all("unit" in row and "amount" in row for row in rows)


def test_unaccepted_reservations_are_shared_between_processes(tmp_path, clock):
    # Process A has sent a request the platform has not counted yet while process B, sharing the
    # store, gets two answers. B must add A's reservation, or it would wipe it from the shared count.
    outcomes: list[str] = []
    entered: list[bool] = []

    def meanwhile(accepted: list[dict]) -> None:
        if entered:
            return
        entered.append(True)
        for _ in range(3):
            try:
                other.chat("b")
                outcomes.append("sent")
            except ExhaustedError:
                outcomes.append("blocked")

    server = FakeServer()
    server.on("m1", _counting(3, meanwhile))
    path = tmp_path / "state.db"
    first = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(3)]), store=SQLiteStore(path))
    other = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(3)]), store=SQLiteStore(path))
    first.chat("a")
    assert outcomes == ["sent", "sent", "blocked"]
    assert _pending(first) == []


def test_observe_fixed_window_trusts_the_server_plus_pending():
    now = 1_700_000_000.0
    key = "q:p:m:day:requests"
    tx: dict = {key: {"period": "2023-11-14", "used": 900.0, "amount": 1000}}
    snapshot = RateSnapshot("day", "requests", limit=1000, remaining=995, reset_in=60.0)  # server reset early
    pending_add(tx, "elsewhere", [(key, 2.0)], expires_at=now + 300)
    quota_observe(tx, "p", "m", snapshot, now, "UTC")
    assert tx[key]["used"] == 7.0
    assert tx[key]["until"] - now == pytest.approx(60.0)


# -- presets and HTTP clients ---------------------------------------------------------------------


def test_gemini_declares_free_tier_limits_per_model(server, clock):
    gemini = Gemini(api_key="k", http_client=server.client())
    ai = make(server, clock, gemini)
    for _ in range(5):
        ai.chat("hi", model="gemini-3.8-flash")
    with pytest.raises(ExhaustedError) as info:
        ai.chat("hi", model="gemini-3.8-flash")  # Flash: 5 RPM
    assert info.value.next_available_in == pytest.approx(12.0 + EDGE_MARGIN)
    for _ in range(10):
        ai.chat("hi", model="gemini-3.5-flash-lite")  # Flash-Lite: 10 RPM
    with pytest.raises(ExhaustedError):
        ai.chat("hi", model="gemini-3.5-flash-lite")
    unlimited = make(server, clock, Gemini(api_key="k", http_client=server.client(), limits=[]))
    for _ in range(6):
        unlimited.chat("hi", model="gemini-3.8-flash")  # a paid project opts out


def test_provider_http_clients_allow_many_concurrent_streams():
    provider = Provider("p", "https://p.example/v1", api_key="k", models=["m"])
    for client in (provider._client(), provider._async_client()):
        pool = client._transport._pool  # type: ignore[attr-defined]
        assert (pool._max_connections, pool._max_keepalive_connections) == (1000, 100)
        assert client.follow_redirects is False


@pytest.mark.parametrize(
    ("error", "borrowed", "sync_fails"),
    [
        (OSError, False, False),
        (asyncio.CancelledError, False, False),
        (OSError, False, True),
        (asyncio.CancelledError, False, True),
        (OSError, True, False),
    ],
)
def test_provider_aclose_handles_async_failure(server, monkeypatch, error, borrowed, sync_fails):
    p = Provider("p", "https://p.example/v1", keyless=True, http_client=server.client() if borrowed else None)
    http, ahttp = p._client(), p._async_client()
    failure = error("async close failed")
    if error is asyncio.CancelledError and sync_fails:
        failure.__notes__ = ("caller note",)  # readable by traceback, not appendable

    async def fail_async():
        raise failure

    close = http.close

    def fail_sync():
        close()
        raise ValueError("private transport details")

    try:
        with monkeypatch.context() as m:
            m.setattr(ahttp, "aclose", fail_async)
            if sync_fails:
                m.setattr(http, "close", fail_sync)
            with pytest.raises(error) as caught:
                asyncio.run(p.aclose())
        assert caught.value is failure
        assert http.is_closed == (not borrowed)
        if sync_fails:
            if error is asyncio.CancelledError:
                assert failure.__notes__ == ("caller note",)
            else:
                assert failure.__notes__ == ["Closing the synchronous client also failed: ValueError"]
            assert "private transport details" not in "".join(traceback.format_exception(failure))
    finally:
        close()
        asyncio.run(ahttp.aclose())


def test_client_close_continues_after_provider_failures(monkeypatch):
    first, second, last = [Provider(name, "https://p.example", keyless=True) for name in ("a", "b", "c")]
    failure = OSError("first failure")

    def fail_first():
        raise failure

    def fail_second():
        raise ValueError("private transport details")

    monkeypatch.setattr(first, "close", fail_first)
    monkeypatch.setattr(second, "close", fail_second)
    with closing(last._client()) as http:
        with pytest.raises(OSError) as caught:
            FreeAI([first, second, last]).close()
        assert http.is_closed and caught.value is failure
        assert any("ValueError" in note for note in failure.__notes__)
        assert all("private transport details" not in note for note in failure.__notes__)


@pytest.mark.parametrize("close_fails", [False, True])
def test_client_close_does_not_resume_a_failed_provider_iterator(monkeypatch, close_fails):
    p = Provider("p", "https://p.example", keyless=True)
    ai = FreeAI(p)
    close_error, read_error = OSError("close"), LookupError("read")
    visits = []

    def read(index):
        visits.append(index)
        if index == 1:
            raise read_error
        return p

    def close():
        if close_fails:
            raise close_error

    monkeypatch.setattr(FreeAI, "providers", property(lambda self: map(read, range(3))))
    monkeypatch.setattr(p, "close", close)
    expected = close_error if close_fails else read_error
    with pytest.raises(type(expected)) as caught:
        ai.close()
    assert caught.value is expected and visits == [0, 1]


@pytest.mark.parametrize("raw", ["{not-json", "\ufeff{}"])
def test_sqlite_corrupt_json_row_raises_keyerror_and_is_deleted(tmp_path, raw):
    path = tmp_path / "corrupt.db"
    with closing(SQLiteStore(path)) as store, closing(sqlite3.connect(path)) as peer:
        peer.execute("INSERT INTO freeai_state (key, value) VALUES (?, ?)", ("bad", raw))
        peer.commit()
        with pytest.raises(json.JSONDecodeError) as expected:
            json.loads(raw)
        with store.transaction() as tx:
            with pytest.raises(KeyError) as missing:
                _ = tx["bad"]
            assert isinstance(missing.value.__context__, json.JSONDecodeError)
            assert str(missing.value.__context__) == str(expected.value)
            tx["ok"] = {"n": 1}
        rows = dict(peer.execute("SELECT key, value FROM freeai_state"))
        assert "bad" not in rows
        assert json.loads(rows["ok"]) == {"n": 1}


def test_sqlite_store_stays_closed_after_close(tmp_path):
    store = SQLiteStore(tmp_path / "closed.db")
    with store.transaction() as tx:
        tx["a"] = 1
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.version()
    with pytest.raises(RuntimeError, match="closed"), store.transaction():
        pass


def _burst(ai: FreeAI, tries: int = 10) -> int:
    sent = 0
    for _ in range(tries):
        try:
            ai.chat("hi")
        except ExhaustedError:
            break
        sent += 1
    return sent


def test_a_changed_declared_limit_replaces_the_stored_size(tmp_path, clock):
    """A stored row must not keep the size its limit declared when the row was written."""
    path = tmp_path / "state.db"
    server = FakeServer()
    old = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(2)]), store=SQLiteStore(path))
    assert _burst(old) == 2
    clock.now += 3600  # later, a release that declares the new number runs on the same state file
    new = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(5)]), store=SQLiteStore(path))
    assert _burst(new) == 5


def test_a_reported_size_outlives_charges_and_beats_the_declared_one():
    tx: dict = {}
    now = 1000.0
    declared = [rpm(5)]
    key = declared[0].key("p", "m")
    quota_observe(tx, "p", "m", RateSnapshot("minute", "requests", 3, 3), now, "UTC")
    for _ in range(3):
        assert quota_ready_at(tx, declared, "p", "m", Cost(1.0), now, "UTC") == now
        quota_charge(tx, declared, "p", "m", Cost(1.0), now, "UTC")
        assert (tx[key]["amount"], tx[key]["srv"]) == (3, 1)  # the platform said 3, whatever was declared
    assert quota_ready_at(tx, declared, "p", "m", Cost(1.0), now, "UTC") > now

    fixed = [rpd(50)]
    quota_observe(tx, "p", "m", RateSnapshot("day", "requests", 2, 1), now, "UTC")
    quota_charge(tx, fixed, "p", "m", Cost(1.0), now, "UTC")
    assert tx[fixed[0].key("p", "m")]["amount"] == 2
    assert quota_ready_at(tx, fixed, "p", "m", Cost(1.0), now, "UTC") > now


def test_a_size_copied_by_an_older_version_is_not_taken_for_a_reading():
    now = 1000.0
    declared = [rpm(4)]
    key = declared[0].key("p", "m")
    tx: dict = {key: {"tat": now + 30, "amount": 2, "since": now - 30}}  # two requests, written when it was rpm(2)
    assert quota_ready_at(tx, declared, "p", "m", Cost(1.0), now, "UTC") == now  # 2 of 4 used, not 2 of 2
    quota_charge(tx, declared, "p", "m", Cost(1.0), now, "UTC")
    assert "amount" not in tx[key]  # a charge stores no size of its own


# -- a reading already counts requests that were sent well before the one it came back with -----


def test_a_reading_leaves_out_reservations_it_already_counts():
    from freeai.limits import ACCEPT_MARGIN, _pending_total

    now = 1_700_000_000.0
    key = "q:p:m:minute:requests"
    snapshot = RateSnapshot("minute", "requests", limit=10, remaining=7)  # the platform counted 3

    def used_after(reading_sent_at: float | None) -> float:
        tx: dict = {}
        pending_add(tx, "old", [(key, 1.0)], now + 300, now - 20)  # still being answered
        pending_add(tx, "young", [(key, 1.0)], now + 300, now - 1)  # reserved after the reading's request
        pending_add(tx, "legacy", [(key, 1.0)], now + 300)  # a row of an older version: no send time
        quota_observe(tx, "p", "m", snapshot, now, "UTC", reading_sent_at)
        assert set(tx["p:" + key]) == {"old", "young", "legacy"}  # reservations stay until their request ends
        return (tx[key]["tat"] - now) / 6.0

    assert used_after(None) == pytest.approx(6)  # a quota endpoint: every reservation is added
    assert used_after(now - 3) == pytest.approx(5)  # "old" was at the platform before this request
    assert used_after(now - 20 + ACCEPT_MARGIN - 0.1) == pytest.approx(6)  # not long enough before it
    assert used_after(now - 20 + ACCEPT_MARGIN) == pytest.approx(5)

    fixed: dict = {}
    day = "q:p:m:day:requests"
    pending_add(fixed, "old", [(day, 1.0)], now + 300, now - 20)
    quota_observe(fixed, "p", "m", RateSnapshot("day", "requests", 50, 48), now, "UTC", now - 3)
    assert fixed[day]["used"] == 2  # the fixed window as well
    assert _pending_total(fixed, day, now) == 1.0  # nothing is dropped by reading


def test_the_margin_covers_how_long_a_request_takes_to_arrive():
    from freeai.limits import ACCEPT_MARGIN
    from freeai.providers._transport_mixin import _CONNECT_TIMEOUT

    assert ACCEPT_MARGIN >= _CONNECT_TIMEOUT + EDGE_MARGIN


def _slow_request_then(clock: FakeClock, later: float):
    """Answer the first request only after ``later`` seconds, in which three more requests are tried."""
    outcomes: list[str] = []
    entered: list[bool] = []
    state: dict = {}

    def meanwhile(accepted: list[dict]) -> None:
        if entered:
            return  # one of the inner requests
        entered.append(True)
        accepted.append({})  # the platform counts the slow request the moment it arrives
        clock.now += later
        for _ in range(3):
            try:
                state["ai"].chat("inner")
                outcomes.append("sent")
            except ExhaustedError:
                outcomes.append("blocked")
        accepted.pop()  # _counting appends it itself when this returns

    return outcomes, meanwhile, state


def test_a_request_still_being_answered_is_counted_once(clock):
    # A slow request holds one of four slots. Ten seconds on, another request's headers say "2 of 4
    # used": the slow one and itself. Adding the slow one's reservation again would make it 3.
    outcomes, meanwhile, state = _slow_request_then(clock, later=10.0)
    server = FakeServer().on("m1", _counting(4, meanwhile))
    state["ai"] = ai = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(4)]))
    ai.chat("slow")
    assert outcomes == ["sent", "sent", "sent"]  # all four slots were used
    assert _pending(ai) == []


def test_a_request_sent_just_before_is_still_added_to_a_reading(clock):
    # Two seconds are not enough to know that the first request has arrived: it stays reserved on
    # top of the reading (it could still be on its way), which costs a slot until it answers.
    outcomes, meanwhile, state = _slow_request_then(clock, later=2.0)
    server = FakeServer().on("m1", _counting(4, meanwhile))
    state["ai"] = ai = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(4)]))
    ai.chat("slow")
    assert outcomes == ["sent", "sent", "blocked"]


def test_another_process_request_being_answered_is_counted_once(tmp_path, clock):
    path = tmp_path / "state.db"
    outcomes: list[str] = []
    entered: list[bool] = []
    shared = _counting(4)  # one platform account behind both processes

    def first_process(body: dict) -> httpx.Response:
        reply = shared(body)  # counted on arrival
        if not entered:
            entered.append(True)
            clock.now += 10.0
            other = FakeServer().on("m1", shared)
            second = make(other, clock, make_provider(other, models=["m1"], limits=[rpm(4)]), store=SQLiteStore(path))
            for _ in range(4):
                try:
                    second.chat("from the other process")
                    outcomes.append("sent")
                except ExhaustedError:
                    outcomes.append("blocked")
        return reply

    server = FakeServer().on("m1", first_process)
    first = make(server, clock, make_provider(server, models=["m1"], limits=[rpm(4)]), store=SQLiteStore(path))
    first.chat("slow")
    assert outcomes == ["sent", "sent", "sent", "blocked"]  # three more fit beside the slow one, not two


def test_a_reading_taken_earlier_does_not_replace_a_later_one():
    # Request A is sent, then B. B answers first; A's headers arrive afterwards but hold the count
    # from when A was accepted, before B existed. Applying them would forget what B used.
    now = 1_700_000_000.0
    key = "q:p:m:minute:tokens"
    tx: dict = {}

    def used() -> float:
        return (tx[key]["tat"] - now) * 8000 / 60

    def read(remaining: float, sent_at: float | None) -> None:
        quota_observe(tx, "p", "m", RateSnapshot("minute", "tokens", 8000, remaining), now, "UTC", sent_at)

    read(7000, now - 1)  # B: sent a second ago
    assert used() == pytest.approx(1000)
    read(7400, now - 3)  # A: sent before B, answered after it
    assert used() == pytest.approx(1000)
    quota_charge(tx, [tpm(8000)], "p", "m", Cost(1.0, 500.0), now, "UTC")
    read(7400, now - 3)
    assert used() == pytest.approx(1500)  # a charge in between does not lose track of that
    read(7900, now)  # a later request's reading is taken, lower or not: unused output came back
    assert used() == pytest.approx(100)
    read(7400, None)  # and so is one without a send time
    assert used() == pytest.approx(600)
    read(7000, now - 3)  # which also ends the comparison
    assert used() == pytest.approx(1000)


def test_a_window_declared_twice_uses_the_later_declaration(clock):
    # A preset's default and the caller's rpm= name the same window. Charging both counted every
    # request twice in one row, which made rpm=10 behave like 20 and, with sizes kept apart, 20 like 13.
    def burst_with(**kwargs) -> int:
        server = FakeServer()
        defaults = [rpm(40, scope="provider"), rpd(1000)]
        return _burst(make(server, clock, make_provider(server, models=["m1"], limits=defaults, **kwargs)), 70)

    assert burst_with() == 40
    assert burst_with(rpm=20) == 20
    assert burst_with(rpm=10) == 10
    assert burst_with(rpm=60) == 60  # the caller knows better than the preset, in either direction
    assert burst_with(rpd=3) == 3  # a provider-wide day next to the preset's per-model day: both apply


def test_a_clock_set_back_does_not_leave_readings_ignored():
    now = 1_700_000_000.0
    key = "q:p:m:minute:tokens"
    tx: dict = {}

    def read(remaining: float, at: float, sent_at: float) -> float:
        quota_observe(tx, "p", "m", RateSnapshot("minute", "tokens", 8000, remaining), at, "UTC", sent_at)
        return (tx[key]["tat"] - at) * 8000 / 60

    assert read(7000, now, now - 1) == pytest.approx(1000)
    back = now - 3600  # the wall clock is set back an hour: the reading above now lies in the future
    assert read(7900, back, back - 1) == pytest.approx(100)  # taken all the same
    applied = dict(tx[key])
    read(7400, back + 0.1, back - 2)
    assert tx[key] == applied  # and readings are told apart by their order again from here


def test_a_commit_that_fails_leaves_no_slot_or_probe_taken(clock, server, tmp_path):
    path = tmp_path / "state.db"
    limit = rpd(5)
    p = make_provider(server, models=["m1"], limits=[limit], max_concurrency=1)
    key = _model_key(p.state_id, "m1")
    expired = {"failures": 1, "until": clock.now - 1}

    def deny_commit(action, arg, *_):
        if action == sqlite3.SQLITE_TRANSACTION and arg == "COMMIT":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with (
        closing(SQLiteStore(path)) as store,
        closing(SQLiteStore(path, timeout=0)) as peer,
        make(server, clock, p, store=store) as ai,
    ):
        with store.transaction() as tx:
            tx[key] = expired  # the reservation would claim the model's probe as well as the slot
        conn = store._conn()
        before = conn.total_changes
        conn.set_authorizer(deny_commit)
        try:
            with pytest.raises(sqlite3.DatabaseError) as error:
                ai.chat("hi")
        finally:
            conn.set_authorizer(None)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
        assert conn.total_changes >= before + 2  # both quota and pending writes reached SQLite
        assert server.models_called == [] and not any(ai._router._inflight.values())
        assert not ai._router._probing and not ai._router._admission._limit_probes
        with peer.transaction() as tx:  # acquires the writer immediately
            assert dict(tx) == {key: expired}
        assert ai.chat("retry").text == "hello"
        assert server.models_called == ["m1"]
        with peer.transaction() as tx:
            assert set(tx) == {limit.key(p.state_id, "m1")}
            assert quota_used(tx, limit, p.state_id, "m1", clock.now, p.reset_tz) == 1


@pytest.mark.parametrize("async_client", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["chat", "stream"])
def test_clock_failure_releases_an_unsent_attempt(server, async_client, stream):
    failure = RuntimeError("clock interrupted at attempt start")
    store = MemoryStore()
    limit = rpd(1)

    async def main():
        fail_once = True

        def clock():
            nonlocal fail_once
            if fail_once and ai._router._inflight.get("p"):
                fail_once = False
                raise failure
            return 1000.0

        async with AsyncExitStack() as stack:
            provider = Provider(
                "p",
                "https://p.example",
                keyless=True,
                models=["m"],
                limits=[limit],
                max_concurrency=1,
                http_client=stack.enter_context(server.client()),
                async_http_client=await stack.enter_async_context(server.aclient()),
            )
            options = {"clock": clock, "store": store, "max_wait": 0}
            ai = (
                await stack.enter_async_context(AsyncFreeAI(provider, **options))
                if async_client
                else stack.enter_context(FreeAI(provider, **options))
            )
            with pytest.raises(RuntimeError) as caught:
                first = ai.stream("first") if stream else ai.chat("first")
                if async_client:
                    await (anext(first) if stream else first)
                elif stream:
                    next(first)
            assert caught.value is failure and not server.calls
            with store.transaction() as tx:
                assert not any(k.startswith("p:") for k in tx)
                assert quota_used(tx, limit, provider.state_id, "m", 1000, "UTC") == 0
            result = await ai.chat("next") if async_client else ai.chat("next")
            assert result.text == "hello" and server.models_called == ["m"]

    asyncio.run(main())


@pytest.mark.parametrize("learned", [rpd(5), tpd(2000)], ids=["requests", "tokens"])
@pytest.mark.parametrize("failure", [InterruptedError, httpx.ConnectError], ids=["abort", "transport"])
def test_unsent_attempt_refunds_only_windows_charged_at_reservation(server, clock, learned, failure):
    store = MemoryStore()
    declared = Limit(20, "month")
    reported = {
        f"x-ratelimit-limit-{learned.unit}-day": str(learned.amount),
        f"x-ratelimit-remaining-{learned.unit}-day": "0",
    }
    server.on("m", ok(headers=reported))
    with (
        make(server, clock, make_provider(server, models=["m"], limits=[declared]), store=store) as peer,
        server.client() as http,
    ):

        def interrupt(request):
            if json.loads(request.content)["messages"][0]["content"] == "park":
                assert peer.chat("peer").text == "hello"  # reports a full window after this call reserved
                raise failure("before sending")

        http.event_hooks["request"].append(interrupt)
        provider = Provider("p", "https://p.example/v1", api_key="k", models=["m"], limits=[declared], http_client=http)
        with make(server, clock, provider, store=store) as ai:
            expected = InterruptedError if failure is InterruptedError else ExhaustedError
            with pytest.raises(expected, match="before sending"):
                ai.chat("park", max_tokens=4, max_attempts=1)
            clock.now += 16  # the transport cooldown must not be what blocks the next request
            with store.transaction() as tx:
                assert quota_used(tx, declared, provider.state_id, "m", clock.now, "UTC") == 1
                assert quota_used(tx, learned, provider.state_id, "m", clock.now, "UTC") == learned.amount
                assert not any(k.startswith("p:") for k in tx)
            with pytest.raises(ExhaustedError, match="rate limited"):
                ai.chat("next", max_tokens=4)
    assert server.models_called == ["m"]


@pytest.mark.parametrize("reported_scope", ["model", "provider"])
def test_token_header_settles_only_its_own_scope(server, clock, reported_scope):
    store = MemoryStore()
    limits = [tpd(100, scope=scope) for scope in ("model", "provider")]
    provider = make_provider(server, models=["m"], limits=limits)
    provider.header_scope = reported_scope
    server.on("m", ok(headers={"x-ratelimit-limit-tokens-day": "100", "x-ratelimit-remaining-tokens-day": "97"}))
    with make(server, clock, provider, store=store) as ai:
        assert ai.chat("hello", max_tokens=60).text == "hello"
        with store.transaction() as tx:
            for limit in limits:
                used = quota_used(tx, limit, provider.state_id, "m", clock.now, "UTC")
                assert used == (3 if limit.scope == reported_scope else 4)
        assert ai.chat("again", max_tokens=60).text == "hello"


def test_http_failure_without_usage_keeps_a_peer_reported_token_window(server, clock):
    store = MemoryStore()
    requests = Limit(20, "month")
    reserved_tokens = Limit(2000, "month", "tokens")
    tokens = tpd(40)
    provider = make_provider(server, models=["m"], limits=[requests, reserved_tokens])
    with make(server, clock, provider, store=store) as ai:

        def reject(_body):
            assert ai.chat("peer").text == "hello"  # learns the token window while the first request is in flight
            return error(503)

        server.on(
            "m", reject, ok(headers={"x-ratelimit-limit-tokens-day": "40", "x-ratelimit-remaining-tokens-day": "0"})
        )
        with pytest.raises(ExhaustedError) as caught:
            ai.chat("first", max_tokens=4, max_attempts=1)
        assert [a.status for a in caught.value.attempts] == [503]
        with store.transaction() as tx:
            assert quota_used(tx, tokens, provider.state_id, "m", clock.now, "UTC") == 40
            assert quota_used(tx, requests, provider.state_id, "m", clock.now, "UTC") == 2
            assert quota_used(tx, reserved_tokens, provider.state_id, "m", clock.now, "UTC") == 4


@pytest.mark.parametrize("status", [200, 429])
@pytest.mark.parametrize("interrupted", [False, True], ids=["item-error", "interrupt"])
def test_pending_cleanup_error_does_not_hide_interrupt_or_resume_batch(server, tmp_path, status, interrupted):
    primary = KeyboardInterrupt() if interrupted else ExhaustedError("settlement stopped", [])
    results = []
    if status == 429:
        server.on("m", error(429, "rate limited"))

    def deny_delete(action, table, *_):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_DELETE and table == "freeai_state" else sqlite3.SQLITE_OK

    with closing(SQLiteStore(tmp_path / "state.db")) as store:

        def clock():
            if server.calls:
                store._conn().set_authorizer(deny_delete)
                raise primary
            return 1000.0

        provider = make_provider(server, models=["m"], limits=[rpd(10)])
        with (
            FreeAI(provider, store=store, clock=clock) as ai,
            pytest.raises(KeyboardInterrupt if interrupted else sqlite3.DatabaseError) as caught,
        ):
            ai.batch(["first", "second"], concurrency=1, max_wait=0, on_result=lambda i, _: results.append(i))
    assert server.models_called == ["m"] and not results
    if interrupted:
        assert caught.value is primary
        assert any("DatabaseError" in note for note in primary.__notes__)
    else:
        assert caught.value.__context__ is primary
