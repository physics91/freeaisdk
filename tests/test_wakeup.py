"""Waiting requests wake up when another request frees quota, instead of sleeping out their delay."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing, closing, suppress
from queue import Queue

import httpx
import pytest

from freeai import AsyncFreeAI, FreeAI, Provider, SQLiteStore, rpm, tpm
from freeai._core import Wait

from .conftest import FakeClock, FakeServer, delta, ok, sse

# 600 TPM and a 512-token estimate per request: a second request would wait about 43 s. The first
# request's headers say only 10 tokens were used, so it can go as soon as they arrive.
LIGHT_USE = {"x-ratelimit-limit-tokens-minute": "600", "x-ratelimit-remaining-tokens-minute": "590"}


def _provider(**clients) -> Provider:
    return Provider("p", "https://p.example/v1", api_key="k", models=["m1"], limits=[tpm(600)], **clients)


def _stream_reply() -> httpx.Response:
    response = sse(delta("hi"), delta(finish="stop"))
    response.headers.update(LIGHT_USE)
    return response


def test_threads_waiting_for_quota_wake_when_headers_free_it(monkeypatch):
    at_server, waiting, go_on = threading.Event(), threading.Event(), threading.Event()

    def first(body: dict) -> httpx.Response:
        at_server.set()
        assert waiting.wait(5)
        return _stream_reply()

    server = FakeServer().on("m1", first, ok(model="m1"))

    def read(ai: FreeAI) -> str:
        with closing(ai.stream("hi")) as chunks:
            text = next(chunks).text
            assert go_on.wait(10)  # hold the stream open, so only its acceptance can wake the peer
            return text + "".join(c.text for c in chunks)

    with FreeAI(_provider(http_client=server.client()), max_wait=60) as ai:
        real_sleep = ai._wakeups._sleep

        def wait_for_headers(event, delay, version):
            waiting.set()  # the peer is already in the wake queue
            assert real_sleep(event, min(delay, 5), version) and event.is_set()
            return True

        monkeypatch.setattr(ai._wakeups, "_sleep", wait_for_headers)
        with ThreadPoolExecutor(max_workers=1) as pool:
            reader = pool.submit(read, ai)
            try:
                assert at_server.wait(5)
                assert ai.chat("hi").text == "hello"
                assert not reader.done()
            finally:
                go_on.set()
            assert reader.result(timeout=5) == "hi"
    assert len(server.calls) == 2


def test_tasks_waiting_for_quota_wake_when_headers_free_it():
    async def main() -> None:
        at_server, waiting, go_on = asyncio.Event(), asyncio.Event(), asyncio.Event()
        pending: asyncio.Future[None] | None = None
        calls: list[int] = []

        class Watching(AsyncFreeAI):
            async def _pause(self, step, mark):
                assert not waiting.is_set(), "the peer should wake with quota available"
                waiting.set()
                await super()._pause(step, mark)

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal pending
            calls.append(1)
            if len(calls) == 1:
                at_server.set()
                await waiting.wait()
                (slot,) = ai._wakeups._waiting[frozenset({"p:m1"})]
                pending = slot.future
                assert not pending.done()
                return _stream_reply()
            assert pending is not None and pending.result() is None
            return ok(model="m1")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with Watching(_provider(async_http_client=client), max_wait=60) as ai:

            async def read() -> str:
                async with aclosing(ai.stream("hi")) as chunks:
                    text = (await anext(chunks)).text
                    await go_on.wait()  # held open: only its acceptance can wake the other request
                    return text + "".join([c.text async for c in chunks])

            async with asyncio.TaskGroup() as tasks:
                reader = tasks.create_task(read())
                await at_server.wait()
                assert (await ai.chat("hi")).text == "hello"
                assert not reader.done()
                go_on.set()
            assert reader.result() == "hi"
        assert len(calls) == 2

    asyncio.run(asyncio.wait_for(main(), timeout=5))


USED_UP = {"x-ratelimit-limit-tokens-minute": "600", "x-ratelimit-remaining-tokens-minute": "0"}


def _two_models(**clients) -> Provider:
    return Provider("p", "https://p.example/v1", api_key="k", models=["m1", "m2"], limits=[tpm(600)], **clients)


def _used_up(body: dict) -> httpx.Response:
    response = ok(model=body["model"])
    response.headers.update(USED_UP)
    return response


def test_every_group_of_waiting_threads_wakes(monkeypatch):
    """A thread that can only use m1 waits longest; m2 frees up. The m2 waiter must not sleep on."""
    clock = FakeClock()
    at_server, headers_go, go_on = threading.Event(), threading.Event(), threading.Event()
    registered: Queue[threading.Event] = Queue()

    def held(body: dict) -> httpx.Response:
        at_server.set()
        assert headers_go.wait(10)
        return _stream_reply()

    def on_second_post(body: dict) -> httpx.Response:
        assert m1_event.is_set() and m2_event.is_set()  # before this request emits its own wake
        return ok(model="m2")

    server = FakeServer().on("m1", _used_up, ok(model="m1")).on("m2", held, on_second_post)

    def read(ai: FreeAI) -> str:
        with closing(ai.stream("hi", model="m2")) as chunks:
            text = next(chunks).text
            assert go_on.wait(10)
            return text + "".join(c.text for c in chunks)

    with FreeAI(_two_models(http_client=server.client()), clock=clock, max_wait=120) as ai:
        ai.chat("hi", model="m1")  # m1's minute is used up: about 52 s to wait
        real_sleep = ai._wakeups._sleep

        def wait_for_signal(event, delay, version):
            registered.put(event)
            assert real_sleep(event, min(delay, 5), version) and event.is_set()
            return True

        monkeypatch.setattr(ai._wakeups, "_sleep", wait_for_signal)
        with ThreadPoolExecutor(max_workers=3) as pool:
            reader = pool.submit(read, ai)
            try:
                assert at_server.wait(5)
                first = pool.submit(ai.chat, "hi", model="m1")
                m1_event = registered.get(timeout=5)
                second = pool.submit(ai.chat, "hi", model="m2")
                m2_event = registered.get(timeout=5)
                with ai._wakeups._lock:
                    for model, event in (("m1", m1_event), ("m2", m2_event)):
                        (slot,) = ai._wakeups._waiting[frozenset({f"p:{model}"})]
                        assert slot.event is event and not event.is_set()
                headers_go.set()
                assert second.result(timeout=5).text == "hello"
                assert not first.done() and not reader.done()
            finally:
                headers_go.set()
                go_on.set()
                clock.now += 61
                ai._router.changed()
            assert first.result(timeout=5).text == "hello" and reader.result(timeout=5) == "hi"


def test_every_group_of_waiting_tasks_wakes():
    async def main() -> None:
        clock = FakeClock()
        at_server, headers_go, go_on = asyncio.Event(), asyncio.Event(), asyncio.Event()
        served: dict[str, int] = {}
        pauses: asyncio.Queue[frozenset[str]] = asyncio.Queue()
        pending: list[asyncio.Future[None]] = []

        class Watching(AsyncFreeAI):
            async def _pause(self, step, mark):
                pauses.put_nowait(step.group)
                await super()._pause(step, mark)

        async def handler(request: httpx.Request) -> httpx.Response:
            model = json.loads(request.content)["model"]
            served[model] = served.get(model, 0) + 1
            if model == "m1":
                return _used_up({"model": model}) if served[model] == 1 else ok(model=model)
            if served[model] == 1:
                at_server.set()
                await headers_go.wait()
                return _stream_reply()
            # Check before m2's own settlement can wake a group the stream headers missed.
            assert [future.result() for future in pending] == [None, None]
            return ok(model=model)

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
            Watching(_two_models(async_http_client=client), clock=clock, max_wait=120) as ai,
        ):

            async def read() -> str:
                async with aclosing(ai.stream("hi", model="m2")) as chunks:
                    text = (await anext(chunks)).text
                    await go_on.wait()
                    return text + "".join([c.text async for c in chunks])

            await ai.chat("hi", model="m1")  # m1's minute is used up
            async with asyncio.TaskGroup() as tasks:
                reader = tasks.create_task(read())
                await at_server.wait()
                first = tasks.create_task(ai.chat("hi", model="m1"))
                assert await pauses.get() == {"p:m1"}
                second = tasks.create_task(ai.chat("hi", model="m2"))
                assert await pauses.get() == {"p:m2"}
                assert list(ai._wakeups._waiting) == [{"p:m1"}, {"p:m2"}]
                for (slot,) in ai._wakeups._waiting.values():
                    assert not slot.future.done()
                    pending.append(slot.future)
                headers_go.set()
                assert (await second).text == "hello"
                assert not first.done() and not reader.done()
                go_on.set()
                clock.now += 61
                ai._router.changed()
            assert first.result().text == "hello" and reader.result() == "hi"

    asyncio.run(asyncio.wait_for(main(), 5))


def _held_reader(other: FreeAI, at_server: threading.Event, go_on: threading.Event) -> threading.Thread:
    def read() -> None:
        chunks = other.stream("hi")
        next(chunks)
        go_on.wait(10)
        for _ in chunks:
            pass

    return threading.Thread(target=read, daemon=True)


def _other_process(store: SQLiteStore):
    """A second client on the same store, run from its own thread (its own SQLite connection)."""
    at_server, headers_go, go_on = threading.Event(), threading.Event(), threading.Event()

    def held(body: dict) -> httpx.Response:
        at_server.set()
        assert headers_go.wait(10)
        return _stream_reply()

    server = FakeServer().on("m1", held, ok(model="m1"))
    other = FreeAI(_provider(http_client=server.client()), store=store, max_wait=60)
    reader = _held_reader(other, at_server, go_on)
    reader.start()
    assert at_server.wait(5)  # its reservation is in the store; its headers are held back
    return other, reader, headers_go, go_on


def test_threads_wake_when_another_process_frees_quota(tmp_path, monkeypatch):
    store = SQLiteStore(tmp_path / "state.db")
    other, reader, headers_go, go_on = _other_process(store)
    monkeypatch.setattr("freeai.client._POLL_SECONDS", 0.01)
    server = FakeServer()
    versions: list[int] = []
    try:
        with server.client() as client, FreeAI(_provider(http_client=client), store=store, max_wait=60) as ai:
            read_version = ai._wakeups._version
            real_sleep = ai._wakeups._sleep

            def poll() -> int:
                current = read_version()
                versions.append(current)
                headers_go.set()  # the other connection can now commit its stream headers
                return current

            def wait_for_commit(event, delay, version):
                assert not versions
                with monkeypatch.context() as patch:
                    patch.setattr(ai._wakeups, "_version", poll)  # record polls, not the initial mark
                    assert real_sleep(event, min(delay, 5), version) and event.is_set()
                assert versions[0] == version
                return True

            monkeypatch.setattr(ai._wakeups, "_sleep", wait_for_commit)
            assert ai.chat("hi").text == "hello"
            assert versions and versions[-1] != versions[0]
            assert len(server.calls) == 1 and reader.is_alive() and not go_on.is_set()
    finally:
        headers_go.set()
        go_on.set()
        reader.join(5)
        assert not reader.is_alive()
        other.close()
        store.close()


def test_tasks_wake_when_another_process_frees_quota(tmp_path, monkeypatch):
    store = SQLiteStore(tmp_path / "state.db")
    other, reader, headers_go, go_on = _other_process(store)
    monkeypatch.setattr("freeai.aio._POLL_SECONDS", 0.01)

    async def main() -> None:
        read_version = store.version
        polls: list[tuple[int, int]] = []

        def version() -> int:
            current = read_version()
            if asyncio.current_task() is ai._wakeups._poller:
                polls.append((current, ai._wakeups._changes))
                headers_go.set()  # allow the other connection to commit after the first poll
            return current

        def on_post(body: dict) -> httpx.Response:
            assert polls
            initial_version, wakes = polls[0]
            for current, count in polls:
                assert count == wakes  # no early wake, even if quota was still unavailable
                if current != initial_version:
                    break
            else:
                pytest.fail("the waiter sent its request before observing the external commit")
            assert ai._wakeups._changes == wakes + 1
            assert reader.is_alive() and not go_on.is_set()
            return ok(model="m1")

        monkeypatch.setattr(store, "version", version)
        server = FakeServer().on("m1", on_post)
        async with (
            server.aclient() as client,
            AsyncFreeAI(_provider(async_http_client=client), store=store, max_wait=60) as ai,
        ):
            assert (await asyncio.wait_for(ai.chat("hi"), 5)).text == "hello"
        assert len(server.calls) == 1

    try:
        asyncio.run(main())
    finally:
        headers_go.set()
        go_on.set()
        reader.join(5)
        assert not reader.is_alive()
        other.close()
        store.close()


def test_max_wait_counts_the_time_actually_waited():
    clock = FakeClock()
    server = FakeServer()
    provider = Provider(
        "p", "https://p.example/v1", api_key="k", models=["m1"], limits=[rpm(1)], http_client=server.client()
    )
    ai = FreeAI(provider, clock=clock, sleep=clock.sleep, max_wait=70)
    ai.chat("hi")  # the minute's only request: the next one is 61 s away
    router = ai._router
    request = router.prepare("hi", None, None, (), None, {})
    plan = router.plan(request, router.order(request, ai._pools(), turn=0), max_attempts=None, deadline=None)
    first = plan.next()
    assert isinstance(first, Wait) and first.delay == pytest.approx(61.0)
    clock.now += 1.0  # woken early by another request, but nothing was freed for this one
    second = plan.next()  # 1 s spent and 60 s to go fits max_wait; counting the 61 s planned would not
    assert isinstance(second, Wait) and second.delay == pytest.approx(60.0)
    clock.now += second.delay
    assert plan.next() == plan.ordered[0]


def test_sync_wake_skips_dead_waiters():
    from collections import deque

    from freeai.client import _Waiter, _Wakeups

    wakeups = _Wakeups()
    group = frozenset({"m1"})
    dead = _Waiter()
    dead.alive = False
    live = _Waiter()
    wakeups._waiting[group] = deque([dead, live])
    wakeups.wake()
    assert live.event.is_set() and not live.alive
    assert not dead.event.is_set()


def test_sync_wait_forwards_wake_absorbed_after_timeout():
    from freeai.client import _Wakeups

    wakeups = _Wakeups()
    group = frozenset({"m1"})
    mark = wakeups.mark()
    in_sleep = threading.Event()
    release_sleep = threading.Event()
    peer_waiting = threading.Event()
    peer_done = threading.Event()
    peer_wakes = []
    real_sleep = wakeups._sleep

    def gated_sleep(event: threading.Event, delay: float, version: int | None) -> bool:
        if not in_sleep.is_set():
            in_sleep.set()
            release_sleep.wait()
            return False  # timed out; wake may have claimed this slot meanwhile
        peer_waiting.set()  # wait() enqueued this peer before calling _sleep
        woken = real_sleep(event, delay, version)
        peer_wakes.append(woken)
        return woken

    wakeups._sleep = gated_sleep  # type: ignore[method-assign]

    def first() -> None:
        wakeups.wait(10.0, mark, group)

    def second() -> None:
        wakeups.wait(10.0, mark, group)
        peer_done.set()

    t1 = threading.Thread(target=first)
    t2 = threading.Thread(target=second)
    t1.start()
    try:
        assert in_sleep.wait(2)
        t2.start()
        assert peer_waiting.wait(2)
        wakeups.wake()  # claims the timed-out head
        release_sleep.set()  # first finally forwards to peer
        assert peer_done.wait(2), "absorbed wake must reach the next waiter"
        assert peer_wakes == [True]
    finally:
        release_sleep.set()
        wakeups.wake_all()
        t1.join(2)
        if t2.ident is not None:
            t2.join(2)
        assert not (t1.is_alive() or t2.is_alive())


def test_async_wake_skips_dead_and_forwards_after_timeout_claim(monkeypatch):
    from collections import deque

    from freeai.aio import _Waiter, _Wakeups

    async def main() -> None:
        wakeups = _Wakeups()
        group = frozenset({"m1"})
        dead = _Waiter()
        dead.alive = False
        peer = _Waiter()
        wakeups._waiting[group] = deque([dead])

        async def timeout_after_claim(shielded, delay):
            queue = wakeups._waiting[group]
            head = queue[-1]  # enqueued by wait()
            queue.append(peer)
            shielded.cancel()  # timeout has cancelled the outer wait but not the head's own future
            wakeups.wake()
            assert not dead.future.done()
            assert not head.alive and head.future.result() is None
            assert not peer.future.done()
            raise TimeoutError

        with monkeypatch.context() as m:
            m.setattr(asyncio, "wait_for", timeout_after_claim)
            await wakeups.wait(5, wakeups.mark(), group)
        assert not peer.alive and peer.future.result() is None
        assert group not in wakeups._waiting

    asyncio.run(main())


def test_async_cancel_forwards_claimed_wake():
    from freeai.aio import _Wakeups

    async def main() -> None:
        wakeups = _Wakeups()
        group = frozenset({"m1"})
        mark = wakeups.mark()

        async def first() -> None:
            await wakeups.wait(5.0, mark, group)

        async def second() -> None:
            await wakeups.wait(5.0, mark, group)

        t1 = asyncio.create_task(first())
        t2 = asyncio.create_task(second())
        await asyncio.sleep(0)
        wakeups.wake()
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        await asyncio.wait_for(t2, 1)

    asyncio.run(main())


def test_async_poller_survives_transient_version_failure(monkeypatch):
    from freeai.aio import _Wakeups

    monkeypatch.setattr("freeai.aio._POLL_SECONDS", 0.001)

    async def main() -> None:
        versions = iter((1, None, 1, 2))  # mark, read failure, unchanged, external commit

        def version() -> int:
            current = next(versions, 2)
            if current is None:
                raise RuntimeError("transient")
            return current

        wakeups = _Wakeups(version=version)
        try:
            await asyncio.wait_for(wakeups.wait(30, wakeups.mark(), frozenset({"m1"})), timeout=2)
            assert list(versions) == []  # only version 2 should wake the waiter
            assert not wakeups._waiting
        finally:
            if (poller := wakeups._poller) is not None:
                poller.cancel()
                with suppress(asyncio.CancelledError):
                    await poller

    asyncio.run(main())
