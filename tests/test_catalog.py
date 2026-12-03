import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest

from freeai import AsyncFreeAI, CatalogDrift, ExhaustedError, FreeAI, Groq, OpenRouter, Provider, Requesty
from freeai.providers import _catalog_mixin
from freeai.types import ModelInfo

from .conftest import FakeServer, catalog_model


def keys(models):
    return [m.key for m in models]


def test_discovers_only_free_text_chat_models(make_ai):
    ai = make_ai()
    assert keys(ai.models()) == [
        "openrouter:alpha/one:free",
        "openrouter:beta/two:free",
        "openrouter:gamma/three:free",
        "openrouter:openrouter/free",  # routers are the last resort
    ]


def test_zero_priced_non_free_ids_are_opt_in(make_ai):
    ai = make_ai(openrouter={"include_zero_priced": True, "include_routers": False})
    assert "openrouter:stealth/zero" in keys(ai.models())
    assert "openrouter:openrouter/free" not in keys(ai.models())
    assert "openrouter:paid/model" not in keys(ai.models())


def test_discovery_requires_both_prices_to_be_confirmed_zero():
    prices = [
        ("unknown-input", None, "0"),
        ("unknown-output", 0, {}),
        ("tiny-price", "1e-400", "0"),
        ("invalid-price", "0__0", "0"),
        ("large-price", 10**500, 0),
        ("free", "-0.0e-40", 0),
    ]
    server = FakeServer(
        {"data": [{"id": name + ":free", "pricing": {"prompt": a, "completion": b}} for name, a, b in prices]}
    )
    with FreeAI(OpenRouter(api_key="k", http_client=server.client())) as ai:
        assert keys(ai.models()) == ["openrouter:free:free"]


@pytest.mark.parametrize("malformed", [{"type": "audio"}, ["image"]])
def test_malformed_output_modality_does_not_keep_stale_free_model(malformed):
    old = catalog_model("old:free")
    server = FakeServer({"data": [old]})
    with server.client() as http:
        provider = OpenRouter(api_key="k", http_client=http)
        with FreeAI(provider) as ai:
            assert [m.id for m in ai.models()] == ["old:free"]
            old["pricing"]["completion"] = "1"
            unsupported = catalog_model("mixed:free")
            unsupported["architecture"]["output_modalities"].append(malformed)
            server.catalog["data"].extend([unsupported, catalog_model("ready:free", outputs=("text", "text"))])
            provider.invalidate()
            assert ai.chat("after refresh").requested_model == "ready:free"
    assert server.models_called == ["ready:free"] and server.catalog_fetches == 2


@pytest.mark.parametrize("preset", [OpenRouter, Requesty])
def test_catalog_does_not_round_nonzero_wire_prices_to_free(preset):
    # Use wire bytes: a Python literal 1e-400 would already be zero when serialized.
    body = b"""{"data":[
        {"id":"paid:free","pricing":{"prompt":0,"completion":0,"image":1e-400},"output_price":-1e-400,"input_price":0},
        {"id":1e-400,"pricing":{"prompt":0,"completion":0},"input_price":0,"output_price":0},
        {"id":"zero:free","pricing":{"prompt":0.0e-500,"completion":0,"discount":1e-400},
         "input_price":0,"output_price":-0.0e-500,"supported_parameters":[1e-400]}
    ]}"""
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))) as http:
        (model,) = preset(api_key="k", http_client=http).list_models()
    assert model.id == "zero:free"
    (metadata,) = model.supported_parameters
    assert type(metadata) is float and metadata == 0.0


def test_price_catalog_respects_custom_response_decoder():
    calls = []

    class CatalogResponse(httpx.Response):
        def json(self):
            calls.append(self.status_code)
            return [{"id": "custom", "input_price": 0, "output_price": 0}]

    with httpx.Client(transport=httpx.MockTransport(lambda _: CatalogResponse(200))) as http:
        (model,) = Requesty(api_key="k", http_client=http).list_models()
    assert model.id == "custom" and calls == [200]


def test_refreshed_models_compare_the_modality_returned_by_the_decoder():
    decoded = []

    class CatalogResponse(httpx.Response):
        def json(self):
            rows = super().json()
            decoded.append(rows[0]["architecture"]["input_modalities"][0])
            return rows

    ids = iter(["old:free", "new:free"])
    transport = httpx.MockTransport(lambda _: CatalogResponse(200, json=[catalog_model(next(ids))]))
    with httpx.Client(transport=transport) as http, FreeAI(OpenRouter("k", http_client=http)) as ai:
        (old,) = ai.models()
        (prior,) = old.input_modalities

        class PriorModality(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                return self is other or other is prior

        probe = PriorModality(prior)
        assert keys(ai.models(input_modalities=[probe])) == ["openrouter:old:free"]
        result = ai.models(refresh=True, input_modalities=[probe])
        assert keys(result) == (["openrouter:new:free"] if probe == decoded[1] else [])


def test_unreadable_context_length_does_not_hide_other_free_models():
    pricing = {"prompt": "0", "completion": "0"}
    server = FakeServer(
        {
            "data": [
                {"id": "unknown:free", "context_length": "①", "pricing": pricing},
                {"id": "known:free", "context_length": "١٢٣", "pricing": pricing},
            ]
        }
    )
    with FreeAI(OpenRouter(api_key="k", http_client=server.client())) as ai:
        assert [(m.id, m.context_length) for m in ai.models()] == [("unknown:free", None), ("known:free", 123)]


def test_catalog_preserves_integer_context_lengths_beyond_float_range():
    length = 10**309 + 1
    pricing = {"prompt": "0", "completion": "0"}
    server = FakeServer(
        {
            "data": [
                {"id": "small:free", "context_length": 4096, "pricing": pricing},
                {"id": "large:free", "context_length": length, "pricing": pricing},
            ]
        }
    )
    with server.client() as http, FreeAI(OpenRouter(api_key="k", http_client=http)) as ai:
        assert [m.id for m in ai.models(min_context=length)] == ["large:free"]
        assert ai.models(min_context=length + 1) == []


def test_catalog_drops_nested_capabilities_without_granting_missing_ones():
    def row(name, inputs, params):
        return {
            "id": name,
            "input_price": 0,
            "output_price": 0,
            "architecture": {"input_modalities": inputs},
            "supported_parameters": params,
        }

    server = FakeServer(
        {
            "data": [
                row("partial", ["image", {"type": "audio"}], ["tools", ["reasoning"]]),
                row("invalid", [["image"]], [{"tools": True}]),
                row("unknown", [], []),
            ]
        }
    )
    with server.client() as http, FreeAI(Requesty(api_key="k", http_client=http)) as ai:
        partial, invalid, unknown = ai.models()
        assert partial.input_modalities == {"image"} and partial.supported_parameters == {"tools"}
        assert invalid.input_modalities == invalid.supported_parameters == frozenset()
        assert unknown.input_modalities is unknown.supported_parameters is None
        assert [m.id for m in ai.models(input_modalities=["image"], require=["tools"])] == ["partial", "unknown"]
        assert [m.id for m in ai.models(input_modalities=["audio"], require=["reasoning"])] == ["unknown"]


def test_capability_filters(make_ai):
    ai = make_ai()
    assert keys(ai.models(require=["tools"])) == ["openrouter:alpha/one:free", "openrouter:openrouter/free"]
    assert keys(ai.models(input_modalities=["image"])) == ["openrouter:beta/two:free", "openrouter:openrouter/free"]
    assert "openrouter:gamma/three:free" not in keys(ai.models(min_context=16000))


def test_exclusions_can_be_disabled(make_ai):
    ai = make_ai(exclude=())
    assert "openrouter:nvidia/x-content-safety:free" in keys(ai.models())


def test_catalog_is_cached(server: FakeServer):
    ai = FreeAI(OpenRouter(api_key="k", http_client=server.client()))
    ai.models()
    ai.models()
    assert server.catalog_fetches == 1
    ai.models(refresh=True)
    assert server.catalog_fetches == 2


@pytest.mark.parametrize("ttl", [3600.0, float("inf")])
def test_chat_caches_empty_catalog_after_only_model_becomes_paid(ttl):
    model = {"id": "m", "input_price": 0, "output_price": 0}
    server = FakeServer({"data": [model]})
    with server.client() as http:
        provider = Requesty(api_key="k", http_client=http, catalog_ttl=ttl)
        with FreeAI(provider, max_wait=0) as ai:
            assert ai.chat("free").requested_model == "m"
            model["input_price"] = 1
            provider.invalidate()
            for _ in range(2):
                with pytest.raises(ExhaustedError, match="no free model matches") as blocked:
                    ai.chat("now paid")
                assert not blocked.value.attempts
    assert server.catalog_fetches == 2
    assert server.models_called == ["m"]


@pytest.mark.parametrize("pending_status", [200, 503])
def test_invalidation_during_catalog_refresh_forces_another_read(pending_status):
    started, release = threading.Event(), threading.Event()
    reads = []

    def catalog(request):
        assert request.method == "GET"  # the newly paid model must not receive a chat request
        reads.append(request.url.path)
        if len(reads) == 2:
            started.set()
            assert release.wait(5)
            if pending_status == 503:
                return httpx.Response(503)
        price = 1 if len(reads) >= 3 else 0
        return httpx.Response(200, json={"data": [{"id": "m", "input_price": price, "output_price": 0}]})

    with httpx.Client(transport=httpx.MockTransport(catalog)) as http:
        provider = Requesty(api_key="k", http_client=http)
        with FreeAI(provider, max_wait=0) as ai, ThreadPoolExecutor(1) as pool:
            assert [m.id for m in ai.models()] == ["m"]
            pending = pool.submit(provider.list_models, refresh=True)
            try:
                assert started.wait(5)
                provider.invalidate()
            finally:
                release.set()
            assert [m.id for m in pending.result(timeout=5)] == ["m"]
            with pytest.raises(ExhaustedError, match="no free model matches"):
                ai.chat("after invalidation")
    assert reads == ["/v1/models"] * 3


def test_late_sync_catalog_cannot_replace_newer_async_prices():
    model = {"id": "m", "input_price": 0, "output_price": 0}
    server = FakeServer({"data": [model]})
    started, release = threading.Event(), threading.Event()

    def delayed(request):
        response = server(request)  # freeze the old price before the async refresh
        if request.method == "GET" and server.catalog_fetches == 1:
            started.set()
            assert release.wait(5)
        return response

    async def check():
        async with server.aclient() as ahttp:
            with httpx.Client(transport=httpx.MockTransport(delayed)) as http, ThreadPoolExecutor(1) as pool:
                provider = Requesty(api_key="k", http_client=http, async_http_client=ahttp)
                with FreeAI(provider, max_wait=0) as ai:
                    pending = pool.submit(provider.list_models)
                    try:
                        assert started.wait(5)
                        model["input_price"] = 1
                        provider.invalidate()
                        assert await provider.alist_models() == []
                    finally:
                        release.set()
                    pending.result(timeout=5)
                    with pytest.raises(ExhaustedError, match="no free model matches"):
                        ai.chat("after both reads")

    asyncio.run(check())
    assert server.catalog_fetches == 2
    assert server.models_called == []


@pytest.mark.parametrize("ttl", [600.0, 1e30, float("inf")])
def test_stale_catalog_retries_after_failed_refresh_finishes(clock, monkeypatch, ttl):
    monkeypatch.setattr(_catalog_mixin, "time", SimpleNamespace(monotonic=clock))
    start = clock.now
    reads = []
    replies = iter(("old", None, "new"))

    def catalog(request):
        assert request.method == "GET" and request.url.path == "/models"
        reads.append(clock.now)
        model = next(replies)
        if model is None:
            clock.now += 20  # time spent waiting for the failed refresh
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"id": model}]})

    with httpx.Client(transport=httpx.MockTransport(catalog)) as http:
        provider = Provider("p", "https://p.example", keyless=True, http_client=http, catalog_ttl=ttl)
        with FreeAI(provider) as ai:
            assert keys(ai.models()) == ["p:old"]
            clock.now += 601
            if ttl > 601:
                provider.invalidate()
            assert keys(ai.models()) == ["p:old"]
            clock.now += 60
            assert keys(ai.models()) == ["p:old"]
            clock.now += 1
            assert keys(ai.models()) == ["p:new"]
    assert reads == [start, start + 601, start + 682]


@pytest.mark.parametrize("new_ttl", [0, 700])
def test_chat_honors_a_ttl_change_after_catalog_fallback(clock, monkeypatch, new_ttl):
    monkeypatch.setattr(_catalog_mixin, "time", SimpleNamespace(monotonic=clock))
    reads = []

    def catalog(request):
        assert request.method == "GET"  # the model is paid by the time chat is called
        reads.append(request.url.path)
        if len(reads) == 2:
            return httpx.Response(503)
        price = 0 if len(reads) == 1 else 1
        return httpx.Response(200, json={"data": [{"id": "m", "input_price": price, "output_price": 0}]})

    with httpx.Client(transport=httpx.MockTransport(catalog)) as http:
        provider = Requesty(api_key="k", http_client=http, catalog_ttl=600)
        with FreeAI(provider, max_wait=0) as ai:
            assert [m.id for m in ai.models()] == ["m"]
            assert [m.id for m in ai.models(refresh=True)] == ["m"]
            provider.catalog_ttl = new_ttl
            if new_ttl == 700:
                clock.now += 160  # 60 seconds from the failure plus the 100-second extension
                assert [m.id for m in ai.models()] == ["m"]
                clock.now += 1
            with pytest.raises(ExhaustedError, match="no free model matches"):
                ai.chat("after the TTL changed")
    assert reads == ["/v1/models"] * 3


def test_list_models_copy_isolates_cache_and_snapshot_is_shared(server: FakeServer):
    provider = OpenRouter(api_key="k", http_client=server.client())
    first = provider.list_models()
    snapshot = provider.models_snapshot()
    first.clear()
    assert provider.list_models()  # public copy mutation must not empty the cache
    assert provider.models_snapshot() is snapshot  # routing reuses the immutable snapshot
    assert tuple(provider.list_models()) == snapshot


def test_sync_catalog_single_flight_and_lock_not_held_during_discover():
    fetches = {"n": 0}
    started = threading.Event()
    release = threading.Event()

    class Slow(Provider):
        def __init__(self) -> None:
            super().__init__("p", "https://example.test", api_key="k", keyless=False)

        def _discover(self) -> list[ModelInfo]:
            fetches["n"] += 1
            started.set()
            assert release.wait(1.0)
            return [ModelInfo(self.name, "m")]

    provider = Slow()

    def snapshot() -> tuple[ModelInfo, ...]:
        return provider.models_snapshot()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(snapshot) for _ in range(4)]
        assert started.wait(1.0)
        acquired = provider._catalog_lock.acquire(timeout=0.05)
        assert acquired  # discover must not hold _catalog_lock across I/O
        provider._catalog_lock.release()
        release.set()
        results = [future.result() for future in futures]
    assert fetches["n"] == 1
    assert all(result == (ModelInfo("p", "m"),) for result in results)


def test_sync_pools_fetches_cold_catalogs_in_parallel():
    class Slow(Provider):
        def __init__(self, name: str) -> None:
            super().__init__(name, "https://example.test", api_key="k", keyless=False)

        def _discover(self) -> list[ModelInfo]:
            reads.wait()
            return [ModelInfo(self.name, "m")]

    ai = FreeAI([Slow("a"), Slow("b")], max_wait=0.0)
    reads = threading.Barrier(2, action=ai.providers.reverse, timeout=5)
    pools = ai._pools()
    assert {name: keys(models) for name, models in pools.items()} == {"a": ["a:m"], "b": ["b:m"]}


def test_sync_plan_overlaps_pools_with_quota_refresh():
    from freeai.limits import RateSnapshot

    reads = threading.Barrier(2, timeout=5)
    refreshed = threading.Event()

    class Both(Provider):
        def __init__(self, name: str) -> None:
            super().__init__(name, "https://example.test", api_key="k", keyless=False)

        def _discover(self) -> list[ModelInfo]:
            reads.wait()
            return [ModelInfo(self.name, "m")]

        def _quota_path(self) -> str | None:
            return "/quota"

        def refresh_quota(self):
            reads.wait()
            refreshed.set()
            return [RateSnapshot("day", "requests", 10, 9, "provider")]

    ai = FreeAI([Both("a")], max_wait=0.0)
    request = ai._request("hi", None, None, (), None, {})
    plan = ai._plan(request, None, None)
    assert keys(plan.ordered) == ["a:m"]
    assert refreshed.is_set()


def test_sync_warmups_refresh_quota_in_parallel():
    from freeai.limits import RateSnapshot

    reads = threading.Barrier(2, timeout=5)
    refreshed = []

    class SlowQuota(Provider):
        def __init__(self, name: str) -> None:
            super().__init__(name, "https://example.test", api_key="k", models=[ModelInfo(name, "m")], keyless=False)

        def _quota_path(self) -> str | None:
            return "/quota"

        def refresh_quota(self):
            reads.wait()
            refreshed.append(self.name)
            return [RateSnapshot("day", "requests", 10, 9, "provider")]

    ai = FreeAI([SlowQuota("a"), SlowQuota("b")], max_wait=0.0)
    warmups = ai._router.claim_warmups({"a", "b"})
    ai._observe_warmups(warmups)
    assert sorted(refreshed) == ["a", "b"]


def test_quota_hint_allows_health_reads(make_ai, server, monkeypatch):
    with make_ai(openrouter={"models": ["m"]}) as ai, ThreadPoolExecutor(1) as reader:

        def hint():
            # A separate thread bounds the failure if the hint holds the router lock.
            reader.submit(ai.health).result(timeout=2)
            return True

        monkeypatch.setattr(ai.providers[0], "quota_may_fetch", hint)
        assert ai.chat("hi").model == "m"
        assert server.models_called == ["m"]


def _listing(*ids: str) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        return httpx.Response(200, json={"data": [{"id": model_id} for model_id in ids]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_audit_reports_where_a_pinned_list_went_stale(clock):
    live = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "new/model-1", "whisper-large-v3", "Qwen3Guard-Gen-8B")
    groq = Groq(api_key="k", http_client=_listing(*live))
    discovering = OpenRouter(api_key="sk-test", http_client=FakeServer().client())
    ai = FreeAI([discovering, groq], clock=clock)

    assert ai.audit() == [
        CatalogDrift(
            "groq",
            pinned=("openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"),
            missing=("openai/gpt-oss-20b",),
            unpinned=("new/model-1",),  # speech and guard models are not chat candidates
        )
    ]
    assert [m.id for m in groq.list_models()] == list(groq.catalog_drift().pinned)  # routing still uses the pins


def test_audit_survives_a_catalog_it_cannot_read(clock):
    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": "nope"})

    groq = Groq(api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(refuse)))
    (drift,) = FreeAI(groq, clock=clock).audit()
    assert (drift.missing, drift.unpinned, drift.changed) == ((), (), False)
    assert "403" in (drift.error or "")


def test_async_audit_and_cli(clock, capsys, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-120b"}, {"id": "new/model-1"}]})

    async def main() -> list[CatalogDrift]:
        groq = Groq(api_key="k", async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        async with AsyncFreeAI(groq) as ai:
            return await ai.audit()

    (drift,) = asyncio.run(main())
    assert drift.missing == ("openai/gpt-oss-20b", "qwen/qwen3.8-27b")
    assert drift.unpinned == ("new/model-1",)

    from freeai import __main__ as cli

    groq = Groq(api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(cli.FreeAI, "from_env", classmethod(lambda cls, **kwargs: FreeAI(groq)))
    assert cli.main(["audit"]) == 1  # a pinned model is gone
    out = capsys.readouterr().out
    assert "groq: 3 pinned, differs from the catalog" in out
    assert "no longer listed: openai/gpt-oss-20b, qwen/qwen3.8-27b" in out
    assert "listed but not pinned (not shown to be free): new/model-1" in out


def test_audit_github_summary_and_annotations(clock, tmp_path, capsys, monkeypatch):
    from freeai import __main__ as cli

    live = ("openai/gpt-oss-120b", "new/model-1")
    groq = Groq(api_key="k", http_client=_listing(*live))
    summary = tmp_path / "summary.md"
    monkeypatch.setattr(cli.FreeAI, "from_env", classmethod(lambda cls, **kwargs: FreeAI(groq, clock=clock)))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    assert cli.main(["audit"]) == 1
    body = summary.read_text(encoding="utf-8")
    assert "### Missing" in body
    assert "`openai/gpt-oss-20b`" in body
    assert "### Unpinned candidates" in body
    assert "`new/model-1`" in body
    assert "do not auto-route" in body
    assert "### Providers compared" in body
    assert "`groq`:" in body

    captured = capsys.readouterr()
    assert "::error title=Pinned model gone (groq)::openai/gpt-oss-20b" in captured.err
    assert "::notice title=Unpinned catalog candidate (groq)::new/model-1" in captured.err
    assert "::error" not in captured.out  # keep --json / stdout parseable


def test_audit_json_stdout_stays_clean_under_github(clock, capsys, monkeypatch):
    from freeai import OVH
    from freeai import __main__ as cli

    groq = Groq(api_key="k", models=["kept", "gone"], http_client=_listing("kept", "new/model-1"))
    monkeypatch.setattr(cli.FreeAI, "from_env", classmethod(lambda cls, **kwargs: FreeAI(groq, clock=clock)))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    assert cli.main(["audit", "--json"]) == 1
    captured = capsys.readouterr()
    (drift,) = json.loads(captured.out)
    assert (drift["provider"], drift["missing"], drift["unpinned"]) == ("groq", ["gone"], ["new/model-1"])
    assert "::error title=Pinned model gone (groq)::gone" in captured.err
    assert "::notice title=Unpinned catalog candidate (groq)::new/model-1" in captured.err

    ovh = OVH(http_client=_listing(*OVH.default_models))
    monkeypatch.setattr(cli.FreeAI, "from_env", classmethod(lambda cls, **kwargs: FreeAI(ovh, clock=clock)))
    assert cli.main(["audit", "--json"]) == 0
    captured = capsys.readouterr()
    json.loads(captured.out)
    assert "coverage: only keyless" in captured.err


def test_audit_fail_on_catalog_error(clock, monkeypatch):
    from freeai import __main__ as cli

    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": "nope"})

    groq = Groq(api_key="k", http_client=httpx.Client(transport=httpx.MockTransport(refuse)))
    monkeypatch.setattr(cli.FreeAI, "from_env", classmethod(lambda cls, **kwargs: FreeAI(groq, clock=clock)))
    assert cli.main(["audit"]) == 0
    assert cli.main(["audit", "--fail-on-catalog-error"]) == 1


def test_audit_filters_non_chat_unpinned_candidates(clock):
    live = (
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "bge-m3",
        "stable-diffusion-xl-base-v10",
        "canopylabs/orpheus-v1-english",
        "Qwen-Embedding-8B",
        "new/model-1",
    )
    groq = Groq(name="GUARD-service", api_key="k", http_client=_listing(*live))  # only model IDs are lowercased
    (drift,) = FreeAI(groq, clock=clock).audit()
    assert drift.missing == ()
    assert drift.unpinned == ("new/model-1",)
