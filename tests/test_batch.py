"""Waiting for quota: ``max_wait`` per call, ``batch()`` on both clients, and the proxy's bound on it."""

import asyncio
import gc
import json
import math
import threading
import weakref
from typing import Any

import httpx
import pytest

from freeai import AsyncFreeAI, ExhaustedError, FailureKind, FreeAI, Provider, rpd, rpm
from freeai.__main__ import main

from .conftest import FakeServer, error, ok


def provider(server: FakeServer, **kwargs: Any) -> Provider:
    return Provider(
        "p",
        "https://p.example/v1",
        api_key="k",
        models=["m1"],
        http_client=server.client(),
        async_http_client=server.aclient(),
        **kwargs,
    )


def echo(body: dict[str, Any]) -> httpx.Response:
    """Answer with the prompt in upper case, so a result shows which prompt it belongs to."""
    prompt = body["messages"][-1]["content"]
    return error(400, "refused prompt") if prompt == "bad" else ok(prompt.upper())


def leftovers(ai: FreeAI | AsyncFreeAI) -> tuple[list[str], int]:
    """Reservations and concurrency slots still held (none once every request is over)."""
    with ai._router.store.transaction() as tx:
        return [key for key in tx if key.startswith("p:")], sum(ai._router._inflight.values())


def test_a_call_can_wait_longer_than_the_client_default(clock):
    ai = FreeAI(provider(FakeServer(), limits=[rpm(1)]), clock=clock, sleep=clock.sleep, max_wait=0.0)
    ai.chat("one")
    with pytest.raises(ExhaustedError) as info:
        ai.chat("two")
    assert info.value.next_available_in == pytest.approx(61.0)
    with pytest.raises(ExhaustedError):
        ai.chat("two", max_wait=30)  # still short of the 61 s
    assert clock.sleeps == []
    assert ai.chat("two", max_wait=120).text == "hello"
    assert clock.sleeps == [pytest.approx(61.0)]
    assert "".join(chunk.text for chunk in ai.stream("three", max_wait=math.inf)) == "hello"
    assert len(clock.sleeps) == 2
    assert ai.max_wait == 0.0  # the client's own default is untouched


def test_an_unlimited_wait_outlasts_a_daily_window_but_not_the_deadline(clock):
    clock.now = 20 * 86400.0 + 23 * 3600  # 23:00 UTC
    ai = FreeAI(provider(FakeServer(), limits=[rpd(1)]), clock=clock, sleep=clock.sleep, max_wait=0.0)
    ai.chat("one")
    ai.chat("two", max_wait=math.inf)
    assert clock.sleeps == [pytest.approx(3600)]  # until the day's allowance is back
    with pytest.raises(ExhaustedError) as info:
        ai.chat("three", max_wait=math.inf, deadline=600)
    assert info.value.next_available_in == pytest.approx(86400)
    assert len(clock.sleeps) == 1


def test_batch_answers_everything_in_order_and_waits_for_quota(clock):
    server = FakeServer().on("m1", echo)
    ai = FreeAI(provider(server, limits=[rpm(2)]), clock=clock, sleep=clock.sleep, max_wait=0.0)
    prompts = [f"p{i}" for i in range(6)]
    results = ai.batch(prompts, concurrency=1)
    assert [r.text for r in results if not isinstance(r, Exception)] == [p.upper() for p in prompts]
    assert len(clock.sleeps) == 4  # two fit the minute at once; each of the others waits for its turn
    assert leftovers(ai) == ([], 0)

    hasty = FreeAI(provider(FakeServer().on("m1", echo), limits=[rpm(2)]), clock=clock, sleep=clock.sleep)
    results = hasty.batch(prompts, concurrency=1, max_wait=0)
    assert [type(r).__name__ for r in results] == ["ChatResponse"] * 2 + ["ExhaustedError"] * 4


def test_batch_keeps_input_order_with_concurrent_workers(clock):
    second_done = threading.Event()
    seen: list[int] = []

    def reply(body):
        if body["messages"][-1]["content"] == "p0":
            assert second_done.wait(5)
        return echo(body)

    def completed(index, result):
        seen.append(index)
        if index == 1:
            second_done.set()

    server = FakeServer().on("m1", reply)
    ai = FreeAI(provider(server, limits=[rpm(30)]), clock=clock, sleep=clock.sleep, max_wait=0.0)
    prompts = [f"p{i}" for i in range(90)]  # three minutes' worth
    results = ai.batch(prompts, concurrency=8, on_result=completed, max_tokens=16)
    assert [r.text for r in results if not isinstance(r, Exception)] == [p.upper() for p in prompts]
    assert sorted(seen) == list(range(90))
    assert seen.index(1) < seen.index(0)
    assert all(call["max_tokens"] == 16 for call in server.calls)
    assert leftovers(ai) == ([], 0)
    with pytest.raises(ValueError, match="concurrency"):
        ai.batch(prompts, concurrency=0)
    assert ai.batch([]) == []


def test_batch_reports_each_failure_in_place(clock):
    ai = FreeAI(provider(FakeServer().on("m1", echo)), clock=clock, sleep=clock.sleep)
    first, second, third = ai.batch(["a", "bad", "c"], concurrency=2)
    assert (first.text, third.text) == ("A", "C")  # type: ignore[union-attr]
    assert isinstance(second, ExhaustedError)
    assert second.attempts[0].kind is FailureKind.BAD_REQUEST


@pytest.mark.parametrize("client", ["sync", "async", "eager"])
def test_retaining_batch_error_does_not_retain_successful_inputs_or_responses(clock, client):
    class Prompt(str):
        pass

    refs = []
    responses = []

    def prompts():
        for text in ("a", "bad", "c"):
            prompt = Prompt(text)
            refs.append(weakref.ref(prompt))
            yield prompt

    p = provider(FakeServer().on("m1", echo))

    def mark_response(_index, result):
        assert all(ref() is not None for ref in refs)  # custom prompts survive through the last callback
        if not isinstance(result, ExhaustedError):
            marker = Prompt(result.text)
            result.raw["marker"] = marker
            responses.append(weakref.ref(marker))

    async def run():
        if client == "eager":
            asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
        async with AsyncFreeAI(p, clock=clock) as ai:
            return (await ai.batch(prompts(), concurrency=1, on_result=mark_response))[1]

    if client != "sync":
        failure = asyncio.run(run())
    else:
        with FreeAI(p, clock=clock) as ai:
            failure = ai.batch(prompts(), concurrency=1, on_result=mark_response)[1]
    assert isinstance(failure, ExhaustedError)
    gc.collect()
    assert refs[0]() is None and refs[2]() is None
    assert len(responses) == 2 and all(ref() is None for ref in responses)


def test_batch_stops_and_wakes_what_is_waiting_on_any_other_error(clock, monkeypatch):
    server = FakeServer()
    ai = FreeAI(provider(server, limits=[rpm(1)]), clock=clock)
    wakeups = ai._wakeups
    registered = threading.Condition(wakeups._lock)
    real_sleep = wakeups._sleep
    sleeping: list[threading.Event] = []
    failure = RuntimeError("stop here")

    def wait_for_signal(event, delay, version):
        with registered:
            registered.notify()
        if not real_sleep(event, min(delay, 5), version):
            raise TimeoutError("batch left a worker asleep")
        return True

    def queued_pair():
        group = wakeups._waiting.get(frozenset({"p:m1"}), ())
        events = [slot.event for slot in group if slot.alive and not slot.event.is_set()]
        return events if len(events) == 2 else None

    def boom(index, result):
        assert result.text == "hello"
        with registered:
            pair = registered.wait_for(queued_pair, timeout=4)
            assert pair is not None
            sleeping.extend(pair)
        raise failure

    monkeypatch.setattr(wakeups, "_sleep", wait_for_signal)
    with pytest.raises(RuntimeError) as exc:
        ai.batch(["a", "b", "c"], concurrency=3, on_result=boom)
    assert exc.value is failure
    assert len(set(sleeping)) == 2 and all(event.is_set() for event in sleeping)
    assert not wakeups._waiting and len(server.calls) == 1
    assert leftovers(ai) == ([], 0)

    with pytest.raises(TypeError, match="stream"):
        ai.batch(["a"], stream=True)  # a bad argument is no per-prompt failure


def test_batch_abort_preserves_an_input_a_worker_is_claiming(server, monkeypatch):
    import freeai.client as client

    claiming = threading.Event()
    shutdown = threading.Event()
    failure = RuntimeError("stop while another worker is claiming an input")
    claimed = []

    def gated_indices(indices):
        for position, index in enumerate(indices):
            if position == 1:
                claiming.set()
                assert shutdown.wait(5)
            yield index

    class Pool(client.ThreadPoolExecutor):
        def __exit__(self, *args):
            shutdown.set()
            return super().__exit__(*args)

    def stop(index, result):
        assert index == 0 and result.text == "FIRST" and claiming.wait(5)
        raise failure

    monkeypatch.setattr(client, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(client, "iter", gated_indices, raising=False)
    with FreeAI(provider(server.on("m1", echo))) as ai:
        request = ai._request

        def observe(prompt, *args):
            claimed.append(prompt)
            return request(prompt, *args)

        monkeypatch.setattr(ai, "_request", observe)
        with pytest.raises(RuntimeError) as caught:
            ai.batch(["first", "second", "queued"], concurrency=2, on_result=stop)
    assert caught.value is failure and claimed == ["first", "second"]
    assert server.models_called == ["m1"]


def test_interrupted_batch_submission_wakes_started_requests(clock, monkeypatch):
    import freeai.client as client

    server = FakeServer()
    ai = FreeAI(provider(server, limits=[rpm(1)]), clock=clock)
    ai.chat("use the allowance")
    sleeping = threading.Event()
    woke = threading.Event()
    interruption = KeyboardInterrupt()

    def sleep(event, delay, version):
        sleeping.set()
        if not event.wait(2):
            raise TimeoutError("submission left a worker asleep")
        woke.set()
        return True

    class InterruptedPool(client.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            if sleeping.is_set():
                raise interruption
            future = super().submit(*args, **kwargs)
            assert sleeping.wait(2)
            return future

    monkeypatch.setattr(ai._wakeups, "_sleep", sleep)
    monkeypatch.setattr(client, "ThreadPoolExecutor", InterruptedPool)
    with pytest.raises(KeyboardInterrupt) as exc:
        ai.batch(["waiting", "queued", "last"], concurrency=2)
    assert exc.value is interruption and woke.is_set()
    assert len(server.calls) == 1 and leftovers(ai) == ([], 0)


@pytest.mark.parametrize("eager", [False, True])
def test_async_batch_keeps_order_and_reports_failures_in_place(clock, eager):
    async def sleep(seconds: float) -> None:
        clock.sleep(seconds)

    async def run() -> tuple[list[Any], list[int], tuple[list[str], int]]:
        if eager:
            asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
        third_done = asyncio.Event()
        seen: list[int] = []

        async def reply(request):
            body = json.loads(request.content)
            if body["messages"][-1]["content"] == "a":
                await third_done.wait()  # the failed second request frees a slot for the third
            return echo(body)

        def completed(index, result):
            seen.append(index)
            if index == 2:
                third_done.set()

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            p = Provider(
                "p", "https://p.example/v1", api_key="k", models=["m1"], limits=[rpm(2)], async_http_client=client
            )
            async with AsyncFreeAI(p, clock=clock, sleep=sleep, max_wait=0.0) as ai:
                results = await ai.batch(["a", "bad", "c", "d", "e"], concurrency=2, on_result=completed)
                return results, seen, leftovers(ai)

    results, seen, left = asyncio.run(asyncio.wait_for(run(), 5))
    assert [getattr(r, "text", type(r).__name__) for r in results] == ["A", "ExhaustedError", "C", "D", "E"]
    assert sorted(seen) == [0, 1, 2, 3, 4]
    assert seen.index(1) < seen.index(2) < seen.index(0)
    assert clock.sleeps  # more than a minute's worth: it waited
    assert left == ([], 0)


@pytest.mark.parametrize("eager", [False, True])
def test_async_batch_callback_failure_drains_active_requests_without_starting_more(eager, monkeypatch):
    async def run():
        if eager:
            asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
        started = []
        stopped = asyncio.Event()
        failure = RuntimeError("stop after this result")

        async def chat(prompt, **kwargs):
            started.append(prompt)
            if prompt == "held":
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            return prompt

        def stop(index, result):
            raise failure

        async with AsyncFreeAI(provider(FakeServer())) as ai:
            monkeypatch.setattr(ai, "chat", chat)
            with pytest.raises(RuntimeError) as exc:
                await ai.batch(["held", "ready", "queued"], concurrency=3 if eager else 2, on_result=stop)
            assert exc.value is failure
            assert stopped.is_set()
            assert started == ["held", "ready"]

    asyncio.run(run())


def test_async_batch_keeps_input_for_a_task_started_by_a_failing_factory(server):
    async def run():
        loop = asyncio.get_running_loop()
        original_factory = loop.get_task_factory()
        release = asyncio.Event()
        started = []
        results = []
        failure = RuntimeError("factory failed after scheduling")

        def factory(loop, coro, **kwargs):
            async def worker():
                await release.wait()
                await coro

            started.append(asyncio.Task(worker(), loop=loop, **kwargs))
            raise failure

        async with AsyncFreeAI(provider(server.on("m1", echo))) as ai:
            try:
                loop.set_task_factory(factory)
                with pytest.raises(RuntimeError) as caught:
                    await ai.batch(["first", "queued"], on_result=lambda i, r: results.append((i, r.text)))
            finally:
                loop.set_task_factory(original_factory)
                release.set()
                await asyncio.gather(*started)
        assert caught.value is failure and results == [(0, "FIRST")]
        assert server.models_called == ["m1"]

    asyncio.run(run())


def test_cancelling_an_async_batch_releases_requests_in_flight_and_waiting(clock):
    async def run() -> None:
        in_flight, waiting = asyncio.Event(), asyncio.Event()
        calls: list[str] = []
        exited: list[str] = []

        class Watching(AsyncFreeAI):
            async def _pause(self, step, mark):
                waiting.set()
                await super()._pause(step, mark)

        async def stuck(request: httpx.Request) -> httpx.Response:
            prompt = json.loads(request.content)["messages"][-1]["content"]
            calls.append(prompt)
            if len(calls) == 2:
                in_flight.set()
            try:
                await asyncio.Future()  # never answers
            finally:
                exited.append(prompt)
            raise AssertionError("unreachable")

        async with httpx.AsyncClient(transport=httpx.MockTransport(stuck)) as client:
            slow = Provider(
                "p", "https://p.example/v1", api_key="k", models=["m1"], limits=[rpm(2)], async_http_client=client
            )
            async with Watching(slow, clock=clock) as ai:
                async with asyncio.TaskGroup() as tasks:
                    task = tasks.create_task(ai.batch(["a", "b", "c"], concurrency=3))
                    await in_flight.wait()
                    await waiting.wait()
                    (slot,) = ai._wakeups._waiting[frozenset({"p:m1"})]
                    assert not slot.future.done()
                    sent = calls.copy()
                    assert len(set(sent)) == 2 and leftovers(ai)[1] == 2
                    task.cancel()
                assert task.cancelled()
                assert calls == sent and sorted(exited) == sorted(sent)
                assert not ai._wakeups._waiting and leftovers(ai) == ([], 0)

    asyncio.run(asyncio.wait_for(run(), 5))


def test_cancelled_requests_give_their_quota_back(clock):
    async def run() -> None:
        both_entered = asyncio.Event()
        calls: list[str] = []

        async def handle(request: httpx.Request) -> httpx.Response:
            prompt = json.loads(request.content)["messages"][-1]["content"]
            calls.append(prompt)
            if prompt in ("a", "b"):
                if len(calls) == 2:
                    both_entered.set()
                await asyncio.Future()  # the platform has not sent either response
            return ok(prompt.upper())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            p = Provider(
                "p", "https://p.example/v1", api_key="k", models=["m1"], limits=[rpm(2)], async_http_client=client
            )
            async with AsyncFreeAI(p, clock=clock, max_wait=0) as ai:
                async with asyncio.TaskGroup() as tasks:
                    task = tasks.create_task(ai.batch(["a", "b"], concurrency=2))
                    await both_entered.wait()
                    task.cancel()
                assert task.cancelled()
                results = await ai.batch(["c", "d"], concurrency=2, max_wait=0)
                assert [r.text for r in results if not isinstance(r, Exception)] == ["C", "D"]
                with pytest.raises(ExhaustedError):
                    await ai.chat("e")
                assert sorted(calls) == ["a", "b", "c", "d"]

    asyncio.run(asyncio.wait_for(run(), 5))


def test_cli_passes_routing_options(server, monkeypatch):
    from_env = FreeAI.from_env
    options = []
    keyless = []

    def record_options(**kwargs):
        options.append(kwargs)
        return from_env(**kwargs)

    with server.client() as http:
        limits = [rpm(1, models=("slow",)), rpm(60, models=("fast",))]
        p = Provider("p", "https://p.example", keyless=True, models=["slow", "fast"], limits=limits, http_client=http)

        def build(tiers, include_keyless):
            keyless.append(include_keyless)
            return [p]

        monkeypatch.setattr("freeai.client.build_from_env", build)
        monkeypatch.setattr(FreeAI, "from_env", record_options)
        assert main(["--strategy", "quota", "--max-wait", "inf", "--adapt-limits", "chat", "hi"]) == 0
        assert options[-1]["strategy"] == "quota"
        assert (options[-1]["max_wait"], options[-1]["adapt_limits"]) == (math.inf, True)
        assert main(["--strategy", "priority", "--no-adapt-limits", "chat", "hi"]) == 0
        assert (options[-1]["strategy"], options[-1]["adapt_limits"]) == ("priority", False)
        assert main(["models"]) == 0
        assert not {"strategy", "max_wait", "adapt_limits"} & options[-1].keys()  # defaults stay the client's
        assert main(["--keyless", "models"]) == 0
        assert main(["--no-keyless", "models"]) == 0
    assert keyless[-3:] == [None, True, False]
    assert server.models_called == ["fast", "slow"]
    with pytest.raises(SystemExit):
        main(["--strategy", "fastest", "models"])


@pytest.mark.parametrize("window", ["before_mark", "before_wait"])
def test_a_stop_between_the_check_and_the_wait_is_not_slept_out(clock, monkeypatch, window):
    server = FakeServer()
    ai = FreeAI(provider(server, limits=[rpm(1)]), clock=clock)
    ai.chat("one")  # the next request has to wait 61 s
    stop = threading.Event()
    method = "_mark" if window == "before_mark" else "_pause"
    original = getattr(ai, method)

    def stopped_right_here(*args):
        assert not stop.is_set()
        stop.set()
        ai._wakeups.wake_all()
        return original(*args)

    monkeypatch.setattr(ai, method, stopped_right_here)
    monkeypatch.setattr(ai._wakeups, "_sleep", lambda *_: pytest.fail("worker slept after the batch stopped"))
    request = ai._request("two", None, None, (), None, {})
    with pytest.raises(ExhaustedError, match="stopped"):
        ai._chat(request, None, None, math.inf, stop)
    assert stop.is_set() and not ai._wakeups._waiting
    assert len(server.calls) == 1 and leftovers(ai) == ([], 0)


@pytest.mark.parametrize("eager", [False, True])
def test_async_batch_starts_nothing_when_its_prompts_cannot_be_read(clock, eager):
    server = FakeServer()
    failure = RuntimeError("no more prompts")

    def prompts():
        yield "a"
        yield "b"
        raise failure

    async def run() -> None:
        if eager:
            asyncio.get_running_loop().set_task_factory(asyncio.eager_task_factory)
        async with AsyncFreeAI(provider(server), clock=clock) as ai:
            before = asyncio.all_tasks()
            with pytest.raises(RuntimeError) as exc:
                await ai.batch(prompts())
            assert exc.value is failure
            assert not server.calls and asyncio.all_tasks() == before
            await asyncio.sleep(0)  # let callbacks already scheduled by the failed batch run
            assert not server.calls and asyncio.all_tasks() == before

    asyncio.run(run())


def test_batch_applies_an_iterator_of_requirements_to_every_prompt(clock):
    def tools_only() -> Provider:
        from freeai import ModelInfo

        plain_model = ModelInfo("p", "plain", supported_parameters=frozenset({"temperature"}))
        tool_model = ModelInfo("p", "tools", supported_parameters=frozenset({"temperature", "tools"}))
        server = FakeServer()
        return Provider(
            "p",
            "https://p.example/v1",
            api_key="k",
            models=[plain_model, tool_model],
            http_client=server.client(),
            async_http_client=server.aclient(),
        )

    results = FreeAI(tools_only(), clock=clock).batch(["a", "b", "c"], require=iter(["tools"]))
    assert [r.requested_model for r in results if not isinstance(r, Exception)] == ["tools"] * 3

    async def run() -> list[str]:
        async with AsyncFreeAI(tools_only(), clock=clock) as ai:
            answers = await ai.batch(["a", "b", "c"], require=iter(["tools"]))
            return [r.requested_model for r in answers if not isinstance(r, Exception)]

    assert asyncio.run(run()) == ["tools"] * 3
