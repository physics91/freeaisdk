"""AsyncFreeAI shares the routing core; these run the async transport path end to end (mocked HTTP)."""

import asyncio
import gc
import sys
from typing import Any

import httpx
import pytest

from freeai import AsyncFreeAI, ExhaustedError, FailureKind, OpenRouter, Provider, StreamInterrupted
from freeai.limits import RateSnapshot
from freeai.types import ModelInfo

from .conftest import FakeClock, FakeServer, delta, error, sse

ALPHA, BETA = "alpha/one:free", "beta/two:free"


def make(server: FakeServer, clock: FakeClock, **kwargs: Any) -> AsyncFreeAI:
    async def sleep(seconds: float) -> None:
        clock.sleep(seconds)

    router = OpenRouter(api_key="sk-test", async_http_client=server.aclient())
    kwargs.setdefault("max_wait", 0.0)
    return AsyncFreeAI(router, clock=clock, sleep=sleep, **kwargs)


def run(coro):
    return asyncio.run(coro)


def test_aclose_continues_after_errors_and_reports_the_first(monkeypatch):
    first, second, last = [Provider(name, "https://p.example", keyless=True) for name in ("a", "b", "c")]
    failure = OSError("first failure")

    async def fail_first():
        raise failure

    async def fail_second():
        raise ValueError("private transport details")

    async def main():
        monkeypatch.setattr(first, "aclose", fail_first)
        monkeypatch.setattr(second, "aclose", fail_second)
        async with last._async_client() as http:
            with pytest.raises(OSError) as caught:
                await AsyncFreeAI([first, second, last]).aclose()
            assert http.is_closed and caught.value is failure
            assert failure.__notes__ == ["Closing another provider also failed: ValueError"]

    run(main())


def test_aclose_remains_cancellable_after_an_ordinary_failure(monkeypatch):
    providers = [Provider(name, "https://p.example", keyless=True) for name in ("a", "b", "c")]
    visits = []

    async def main():
        entered = asyncio.Event()
        unwound = asyncio.Event()

        async def close(provider):
            visits.append(provider.name)
            if provider is providers[0]:
                raise OSError("first failure")
            if provider is providers[1]:
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    unwound.set()

        monkeypatch.setattr(Provider, "aclose", close)
        task = asyncio.create_task(AsyncFreeAI(providers).aclose())
        await asyncio.wait_for(entered.wait(), 3)
        task.cancel("stop closing")
        with pytest.raises(asyncio.CancelledError, match="stop closing"):
            await asyncio.wait_for(task, 3)
        assert unwound.is_set() and visits == ["a", "b"]

    run(main())


def test_async_chat_fails_over_and_syncs_quota(server, clock):
    server.on(ALPHA, error(429, "rate-limited upstream", headers={"Retry-After": "7"}, provider_name="X"))

    async def main():
        async with make(server, clock) as ai:
            return await ai.chat("hi"), ai.status()

    response, status = run(main())
    assert response.requested_model == BETA
    assert [a.kind for a in response.attempts] == [FailureKind.RATE_LIMIT, None]
    assert status["models"] == {f"openrouter:{ALPHA}": 7}
    assert "/api/v1/key" in server.paths and "/api/v1/models/user" in server.paths


def test_async_stream_and_interruption(server, clock):
    server.on(ALPHA, error(503, "no provider"))
    server.on(BETA, sse(delta(role=True), delta("o"), delta("k"), delta(finish="stop")))

    async def collect():
        ai = make(server, clock)
        try:
            return [chunk.text async for chunk in ai.stream("hi")]
        finally:
            await ai.aclose()

    assert "".join(run(collect())) == "ok"

    broken = FakeServer()
    failing = {
        "error": {"code": 502, "message": "crashed"},
        "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
    }
    broken.on(ALPHA, sse(delta("partial"), failing))

    async def interrupted():
        ai = make(broken, clock)
        async for _ in ai.stream("hi"):
            pass

    with pytest.raises(StreamInterrupted) as info:
        run(interrupted())
    assert info.value.partial_text == "partial"


@pytest.mark.skipif(not hasattr(sys, "getrefcount"), reason="requires observable string reference counts")
def test_cancelled_stream_does_not_retain_previously_delivered_text(server, clock):
    sink = []

    async def main():
        waiting = asyncio.Event()

        class WaitingBody(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"content":"first chunk"}}]}\n\n'
                yield b'data: {"choices":[{"delta":{"content":"last chunk"}}]}\n\n'
                waiting.set()
                await asyncio.Event().wait()

        server.on(ALPHA, httpx.Response(200, stream=WaitingBody(), headers={"content-type": "text/event-stream"}))
        async with make(server, clock) as ai:
            stream = ai.stream("hi")
            sink.append((await anext(stream)).text)
            assert (await anext(stream)).text == "last chunk"
            task = asyncio.create_task(anext(stream))
            await asyncio.wait_for(waiting.wait(), 3)
            task.cancel("stop reading")
            with pytest.raises(asyncio.CancelledError, match="stop reading") as caught:
                await task
            del task
            return caught.value

    held = run(main())
    first = sink.pop()
    assert first == "first chunk" and server.models_called == [ALPHA]
    before = sys.getrefcount(first)
    del held
    gc.collect()
    assert sys.getrefcount(first) == before


def test_async_validation_and_exhaustion(server, clock):
    ai = make(server, clock)
    with pytest.raises(TypeError):
        ai.stream("hi", stream=True)

    async def no_match():
        await ai.chat("hi", require=["web_search_options"])

    with pytest.raises(ExhaustedError, match="no free model matches"):
        run(no_match())
    models = run(ai.models())
    assert models[-1].is_router


def test_async_catalog_results_follow_their_providers_after_reorder():
    class Reordering(Provider):
        async def _adiscover(self):
            ai.providers.reverse()
            return [ModelInfo(self.name, "m")]

    a = Reordering("a", "https://example.test", keyless=True)
    b = Provider("b", "https://example.test", keyless=True, models=["m"])
    ai = AsyncFreeAI([a, b], strategy="priority")
    assert [m.provider for m in run(ai.models())] == ["b", "a"]


def test_cancelled_models_call_stays_cancelled_when_provider_returns_cached_models():
    async def main():
        started, release = asyncio.Event(), asyncio.Event()
        caught = False

        class CachedProvider(Provider):
            async def amodels_snapshot(self, *, refresh=False):
                nonlocal caught
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    caught = True
                return (ModelInfo(self.name, "cached"),)

        provider = CachedProvider("p", "https://p.example", keyless=True)
        async with AsyncFreeAI(provider) as ai, asyncio.TaskGroup() as tasks:
            listing = tasks.create_task(ai.models())
            try:
                await started.wait()
                listing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await listing
                assert caught and listing.cancelled()
            finally:
                release.set()

    run(asyncio.wait_for(main(), timeout=5))


def test_async_catalog_single_flight_shares_cold_discover():
    callers = 8
    all_entered = asyncio.Event()
    fetches = 0

    class Counting(Provider):
        def __init__(self) -> None:
            super().__init__("p", "https://example.test", api_key="k", keyless=False)

        async def _adiscover(self):
            nonlocal fetches
            fetches += 1
            await all_entered.wait()
            return [ModelInfo(self.name, "m")]

    async def main():
        provider = Counting()
        entered = 0

        async def snapshot():
            nonlocal entered
            entered += 1
            if entered == callers:
                all_entered.set()
            return await provider.amodels_snapshot()

        return await asyncio.wait_for(asyncio.gather(*(snapshot() for _ in range(callers))), timeout=5)

    results = run(main())
    assert fetches == 1
    assert results == [(ModelInfo("p", "m"),)] * callers


def test_cancelling_a_catalog_waiter_preserves_the_fetch_and_cache():
    async def main():
        fetching, joined, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        reads = []

        async def catalog(request):
            reads.append((request.method, request.url.path))
            fetching.set()
            await release.wait()
            return httpx.Response(200, json={"data": [{"id": "fresh"}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(catalog)) as http:
            provider = Provider("p", "https://p.example", keyless=True, async_http_client=http)

            async def join():
                joined.set()
                return await provider.alist_models()

            async with asyncio.TaskGroup() as tasks:
                leader = tasks.create_task(provider.alist_models())
                await fetching.wait()
                follower = tasks.create_task(join())
                try:
                    await joined.wait()
                    follower.cancel()
                    await asyncio.wait({follower})
                    assert follower.cancelled() and not leader.done()
                finally:
                    release.set()
            assert leader.result() == await provider.alist_models() == [ModelInfo("p", "fresh")]
            assert reads == [("GET", "/models")]

    run(asyncio.wait_for(main(), timeout=5))


def test_cancelling_a_catalog_refresh_allows_the_waiter_to_fetch_fresh_models():
    async def main():
        refreshing, joined = asyncio.Event(), asyncio.Event()
        reads = []

        async def catalog(request):
            reads.append((request.method, request.url.path))
            if len(reads) == 2:
                refreshing.set()
                await asyncio.Event().wait()  # cancelled while the response is outstanding
            model = "old" if len(reads) == 1 else "fresh"
            return httpx.Response(200, json={"data": [{"id": model}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(catalog)) as http:
            provider = Provider("p", "https://p.example", keyless=True, async_http_client=http)
            assert await provider.alist_models() == [ModelInfo("p", "old")]
            provider.invalidate()

            async def join():
                joined.set()
                return await provider.alist_models()

            async with asyncio.TaskGroup() as tasks:
                owner = tasks.create_task(provider.alist_models())
                await refreshing.wait()
                waiter = tasks.create_task(join())
                await joined.wait()
                owner.cancel()
            assert owner.cancelled()
            assert waiter.result() == await provider.alist_models() == [ModelInfo("p", "fresh")]
            assert reads == [("GET", "/models")] * 3

    run(asyncio.wait_for(main(), timeout=5))


def test_catalog_close_and_reuse_shares_the_refresh_with_a_waiting_reader():
    async def main():
        fetching, joined = asyncio.Event(), asyncio.Event()
        reads = []

        async def catalog(request):
            reads.append((request.method, request.url.path))
            if len(reads) == 1:
                fetching.set()
                await joined.wait()
                model = "old"
            else:
                await asyncio.sleep(0)  # let another reader join an outstanding refresh
                model = "fresh"
            return httpx.Response(200, json={"data": [{"id": model}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(catalog)) as http:
            provider = Provider("p", "https://p.example", keyless=True, async_http_client=http)
            old, fresh = [ModelInfo("p", "old")], [ModelInfo("p", "fresh")]

            async def refresh_after_close():
                assert await provider.alist_models() == old
                provider.invalidate()
                await provider.aclose()
                return await provider.alist_models()

            async def join():
                await fetching.wait()
                joined.set()
                return await provider.alist_models()

            refreshed, waiting = await asyncio.gather(refresh_after_close(), join())
            assert refreshed == fresh and waiting in (old, fresh)
            assert reads == [("GET", "/models")] * 2
            assert not http.is_closed

    run(asyncio.wait_for(main(), timeout=5))


@pytest.mark.parametrize("late", [False, True], ids=["initial", "after-catalog"])
def test_cancelled_quota_read_retries_before_next_chat(late):
    async def main():
        started = asyncio.Event()
        reads = []

        async def quota(request):
            assert request.method == "GET" and request.url.path == "/key"
            reads.append(request.url.host)
            if request.url.host == "target.example" and reads.count("target.example") == 1:
                started.set()
                await asyncio.Event().wait()
            return httpx.Response(200, json={"data": {"free_model_daily_requests": {"used": 3, "limit": 3}}})

        class LateQuota(OpenRouter):
            def quota_may_fetch(self):
                return False

        async with httpx.AsyncClient(transport=httpx.MockTransport(quota)) as http:
            preset = LateQuota if late else OpenRouter
            target = preset("k", base_url="https://target.example", models=["m"], async_http_client=http)
            providers = [target]
            if late:
                # This reading is already published when the later phase is cancelled.
                providers.append(
                    OpenRouter(
                        "k", name="early", base_url="https://early.example", models=["other"], async_http_client=http
                    )
                )
            async with AsyncFreeAI(providers, max_wait=0) as ai:
                first = asyncio.create_task(ai.chat("first", model="m"))
                await started.wait()
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                for _ in range(2):
                    with pytest.raises(ExhaustedError, match="rate limited"):
                        await ai.chat("next", model="m")
            assert reads == (["early.example"] if late else []) + ["target.example"] * 2

    run(asyncio.wait_for(main(), timeout=5))


def test_failed_serial_warmup_retries_the_unpublished_batch(server):
    reads = []
    failure = OSError("quota reader failed")

    class Reader(Provider):
        def quota_may_fetch(self):
            return self.name == "early"

        async def arefresh_quota(self):
            reads.append(self.name)
            if self.name == "b" and reads.count("b") == 1:
                raise failure
            return [RateSnapshot("day", "requests", 5, 0, "provider")]

    async def main():
        async with server.aclient() as http:
            providers = [
                Reader(n, "https://p.example", keyless=True, models=[n], async_http_client=http)
                for n in ("early", "a", "b", "c")
            ]
            async with AsyncFreeAI(providers, max_wait=0) as ai:
                with pytest.raises(OSError) as info:
                    await ai.chat("first")
                assert info.value is failure
                for _ in range(2):
                    with pytest.raises(ExhaustedError, match="rate limited"):
                        await ai.chat("next")

    run(main())
    assert reads == ["early", "a", "b", "a", "b", "c"]
    assert not server.calls


def test_failed_late_quota_hint_retries_before_next_chat(server):
    class Late(OpenRouter):
        hints = 0

        def quota_may_fetch(self):
            self.hints += 1
            if self.name == "b" and self.hints == 2:
                raise OSError("quota hint failed")
            return False

    async def main():
        async with server.aclient() as http:
            providers = [
                Late("k", name=n, models=[n], base_url=f"https://test.example/{n}", async_http_client=http)
                for n in ("a", "b")
            ]
            async with AsyncFreeAI(providers, max_wait=0) as ai:
                with pytest.raises(OSError, match="quota hint failed"):
                    await ai.chat("first")
                assert not server.paths
                for name in ("a", "b"):
                    with pytest.raises(ExhaustedError, match="rate limited"):
                        await ai.chat("next", model=name)

    server.daily.update(used=5, limit=5, remaining=0)
    run(main())
    assert server.paths == ["/a/key", "/b/key"]
    assert not server.calls


def test_async_warmups_refresh_quota_in_parallel():
    reads = asyncio.Barrier(2)
    refreshed = []

    class SlowQuota(Provider):
        def __init__(self, name: str) -> None:
            super().__init__(name, "https://example.test", api_key="k", models=[ModelInfo(name, "m")], keyless=False)

        def _quota_path(self) -> str | None:
            return "/quota"

        async def arefresh_quota(self):
            await reads.wait()
            refreshed.append(self.name)
            return [RateSnapshot("day", "requests", 10, 9, "provider")]

    async def main():
        ai = AsyncFreeAI([SlowQuota("a"), SlowQuota("b")], max_wait=0.0)
        warmups = ai._router.claim_warmups({"a", "b"})
        await asyncio.wait_for(ai._observe_warmups(warmups), timeout=5)

    run(main())
    assert sorted(refreshed) == ["a", "b"]
