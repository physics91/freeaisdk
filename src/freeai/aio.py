"""AsyncFreeAI: the asyncio version of :class:`~freeai.FreeAI` with the same routing core."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import aclosing
from typing import Any, Self, Unpack, cast

from ._core import Messages, Plan, Request, RouterOptions, Wait
from ._messages import _StreamOutput
from .client import (
    _POLL_SECONDS,
    _ClientBase,
    _discard_waiter,
    _finish_stream_attempt,
    _note_provider_close_failure,
    _quota_reads,
    _read_version,
    _release_unstarted_text,
    _remaining_after_close_failure,
)
from .errors import FailureKind, FreeAIError, OutputLimitError, ProviderFailure, StreamInterrupted
from .providers import Provider
from .types import CatalogDrift, ChatResponse, ModelInfo, StreamChunk

__all__ = ["AsyncFreeAI"]


async def _aclose_after_failure(providers: Iterator[Provider], first: Exception) -> None:
    for provider in _remaining_after_close_failure(providers):
        try:
            await provider.aclose()
        except Exception as extra:
            _note_provider_close_failure(first, extra)


class _Waiter:
    """One async wait slot; ``alive`` is cleared when the wait ends or a wake claims it."""

    __slots__ = ("alive", "future")

    def __init__(self) -> None:
        self.future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.alive = True


class _Wakeups:
    """Tasks of this client waiting for quota, grouped by the models they can still use.

    Each change the router reports wakes the oldest waiter of every group, as in the sync client.
    With a store other processes write to (``version``), one task polls it every
    ``_POLL_SECONDS`` while anything waits and wakes every group on a change.
    """

    def __init__(self, version: Callable[[], int] | None = None) -> None:
        self._waiting: dict[frozenset[str], deque[_Waiter]] = {}
        self._version = version
        self._poller: asyncio.Task[None] | None = None
        self._changes = 0

    def mark(self) -> tuple[int, int | None]:
        """Taken before planning, so :meth:`wait` also catches changes made while the plan ran."""
        return self._changes, _read_version(self._version)

    def wake(self) -> None:
        self._changes += 1
        for group in list(self._waiting):
            queue = self._waiting[group]
            while queue:
                waiter = queue.popleft()
                if waiter.alive and not waiter.future.done():
                    waiter.alive = False
                    waiter.future.set_result(None)
                    break
            if not queue:
                del self._waiting[group]

    async def wait(self, delay: float, mark: tuple[int, int | None], group: frozenset[str]) -> None:
        changes, version = mark
        if self._changes != changes:
            return
        waiter = _Waiter()
        self._waiting.setdefault(group, deque()).append(waiter)
        if version is not None and (self._poller is None or self._poller.done()):
            self._poller = asyncio.create_task(self._poll(version))
        left_early = False
        try:
            await asyncio.wait_for(asyncio.shield(waiter.future), delay)
        except TimeoutError:
            left_early = True
        except asyncio.CancelledError:
            left_early = True
            raise
        finally:
            claimed = not waiter.alive
            waiter.alive = False
            queue = self._waiting.get(group)
            if not claimed and queue is not None and _discard_waiter(queue, waiter) and not queue:
                del self._waiting[group]
            # Wake claimed us after timeout/cancel: pass the signal to the next peer.
            if claimed and left_early and self._waiting.get(group):
                self.wake()

    async def _poll(self, version: int) -> None:
        while self._waiting:
            await asyncio.sleep(_POLL_SECONDS)
            current = _read_version(self._version)
            if current is None:
                continue  # transient store failure: keep polling while waiters remain
            if current != version:
                version = current
                self.wake()


class AsyncFreeAI(_ClientBase):
    """``await ai.chat(...)`` / ``async for chunk in ai.stream(...)`` with failover.

    Accepts the same options as :class:`~freeai.FreeAI`. Shared state is updated synchronously in
    tiny critical sections; with :class:`~freeai.SQLiteStore` each update briefly blocks the loop.
    """

    def __init__(
        self,
        providers: Provider | Sequence[Provider] | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        **options: Unpack[RouterOptions],
    ) -> None:
        super().__init__(providers, **options)
        self._sleep = sleep
        # A custom ``sleep`` (a fake clock in tests) is used as is; asyncio.sleep is replaced by a
        # wait that ends early when another task's request, or another process sharing the store,
        # frees quota.
        version = getattr(self._router.store, "version", None)
        self._wakeups = _Wakeups(version) if sleep is asyncio.sleep else None
        if self._wakeups is not None:
            self._router.on_change = self._wakeups.wake

    def _mark(self) -> tuple[int, int | None]:
        return self._wakeups.mark() if self._wakeups is not None else (0, None)

    async def _pause(self, step: Wait, mark: tuple[int, int | None]) -> None:
        if self._wakeups is None:
            await self._sleep(step.delay)
        else:
            await self._wakeups.wait(step.delay, mark, step.group)

    async def chat(
        self,
        messages: Messages,
        *,
        system: str | None = None,
        model: str | Sequence[str] | None = None,
        require: Iterable[str] = (),
        min_context: int | None = None,
        max_attempts: int | None = None,
        deadline: float | None = None,
        max_wait: float | None = None,
        **params: Any,
    ) -> ChatResponse:
        router = self._router
        request = self._request(messages, system, model, require, min_context, params)
        plan = await self._plan(request, max_attempts, deadline, max_wait)
        while True:
            mark = self._mark()
            step = plan.next()
            if isinstance(step, Wait):
                await self._pause(step, mark)
                continue
            target = step
            provider, started = plan.start_attempt(target)
            completion = None
            try:
                completion = await provider.acomplete(
                    target.id, router.payload_for(target, request), timeout=plan.time_left()
                )
                response = router.to_response(target, completion.body)
            except ProviderFailure as failure:
                extra = completion.snapshots if completion is not None else []
                usage = completion.body.get("usage") if completion is not None else None
                if plan.failed(target, failure, started, extra, usage=usage):
                    router.observe(provider.name, "*", await provider.arefresh_quota())
                if failure.kind is FailureKind.OUTPUT_LIMIT:
                    raw = completion.body if completion is not None else None
                    raise OutputLimitError(failure.message, plan.attempts, raw) from failure
                continue
            except BaseException:
                self._abort_chat_attempt(plan, target, started, completion)
                raise
            plan.succeeded(
                target, started, snapshots=completion.snapshots, usage=response.usage, served_model=response.model
            )
            response.attempts = plan.attempts
            return response

    def stream(
        self,
        messages: Messages,
        *,
        system: str | None = None,
        model: str | Sequence[str] | None = None,
        require: Iterable[str] = (),
        min_context: int | None = None,
        max_attempts: int | None = None,
        deadline: float | None = None,
        max_wait: float | None = None,
        first_token_timeout: float | None = None,
        **params: Any,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Async iterator of chunks; arguments are validated before the first ``await``."""
        request = self._request(messages, system, model, require, min_context, params)
        return self._stream(request, max_attempts, deadline, first_token_timeout, max_wait)

    async def batch(
        self,
        prompts: Iterable[Messages],
        *,
        concurrency: int = 8,
        max_wait: float | None = math.inf,
        on_result: Callable[[int, ChatResponse | FreeAIError], None] | None = None,
        system: str | None = None,
        model: str | Sequence[str] | None = None,
        require: Iterable[str] = (),
        min_context: int | None = None,
        max_attempts: int | None = None,
        deadline: float | None = None,
        **params: Any,
    ) -> list[ChatResponse | FreeAIError]:
        """Answer many prompts, waiting for quota instead of giving up when it runs out.

        The asyncio version of :meth:`FreeAI.batch`: up to ``concurrency`` requests run or wait at
        a time, and the result has the response or the :class:`FreeAIError` of each prompt in the
        order given. Cancelling the call, or any other exception, cancels the requests that are
        still running or waiting.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        items = list(prompts)  # before any request starts: an iterable that fails leaves nothing running
        needs = tuple(require)
        if not items:
            return []
        results: list[ChatResponse | FreeAIError | None] = [None] * len(items)

        async def answer(index: int) -> None:
            result: ChatResponse | FreeAIError
            try:
                result = await self.chat(
                    items[index],
                    system=system,
                    model=model,
                    require=needs,
                    min_context=min_context,
                    max_attempts=max_attempts,
                    deadline=deadline,
                    max_wait=max_wait,
                    **params,
                )
            except FreeAIError as exc:
                result = exc
            if type(items[index]) is str:
                items[index] = ""  # release completed input text without finalizing caller-defined objects
            results[index] = result
            if on_result is not None:
                on_result(index, result)

        pending: set[asyncio.Task[None]] = set()
        last_attempted = -1
        try:
            for index in range(len(items)):
                if len(pending) >= concurrency:
                    done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
                    pending.difference_update(done)
                last_attempted = index  # a task factory can start the worker and then raise
                task = asyncio.create_task(answer(index))
                pending.add(task)
                if task.done():  # an eager task factory may already have run the callback
                    task.result()
            await asyncio.gather(*pending)
        except BaseException:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            try:  # noqa: SIM105 - avoid allocating a context manager during memory pressure
                _release_unstarted_text(items, last_attempted + 1)
            except MemoryError:
                pass  # even deleting a list slice can need temporary storage
            raise
        items.clear()  # a returned error's traceback can keep the worker's input list alive
        try:
            return cast(list[ChatResponse | FreeAIError], results)  # every index has completed
        finally:
            results = []  # detach the worker frames without clearing the returned list

    async def models(
        self,
        *,
        require: Iterable[str] = (),
        input_modalities: Iterable[str] = (),
        min_context: int | None = None,
        refresh: bool = False,
    ) -> list[ModelInfo]:
        request = self._model_list_request(require, input_modalities, min_context, refresh)
        return self._router.order(request, await self._pools(), turn=0)

    async def audit(self) -> list[CatalogDrift]:
        """Where each pinned model list differs from the platform's catalog (read-only)."""
        drifts = await asyncio.gather(*(provider.acatalog_drift() for provider in self.providers))
        return [self._chat_models_only(drift) for drift in drifts if drift is not None]

    async def aclose(self) -> None:
        providers = iter(self.providers)
        while True:
            try:
                provider = next(providers)
            except StopIteration:
                return
            try:
                await provider.aclose()
            except Exception as first:
                await _aclose_after_failure(providers, first)
                raise

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    # -- internals -------------------------------------------------------------------------

    async def _pools(self) -> dict[str, Sequence[ModelInfo]]:
        async def fetch(provider: Provider) -> Sequence[ModelInfo] | FreeAIError:
            try:
                return await provider.amodels_snapshot()
            except FreeAIError as exc:
                return exc

        batch = tuple(self.providers)
        results = await asyncio.gather(*(fetch(p) for p in batch))
        return self._pools_from(zip(batch, results, strict=True))

    async def _plan(
        self, request: Request, max_attempts: int | None, deadline: float | None, max_wait: float | None = None
    ) -> Plan:
        router = self._router
        # Overlap account-quota HTTP with catalog discovery on the first plan.
        early = router.claim_warmups(p.name for p in self.providers if p.quota_may_fetch())
        if early:
            try:
                pools, snapshots = await asyncio.gather(
                    self._pools(),
                    asyncio.gather(*(provider.arefresh_quota() for provider in early)),
                )
            except asyncio.CancelledError:
                router.release_warmups(early)
                raise
            router.observe_warmups(early, snapshots)
        else:
            pools = await self._pools()
        plan, warmups = self._plan_after_pools(request, pools, max_attempts, deadline, max_wait)
        await self._observe_warmups(warmups)
        return plan

    async def _observe_warmups(self, warmups: Sequence[Provider]) -> None:
        """Fetch each provider's quota once; parallelize only when several may hit the network."""
        if not warmups:
            return
        try:
            with _quota_reads(self._router, warmups):
                parallel = len(warmups) > 1 and any(provider.quota_may_fetch() for provider in warmups)
                if not parallel:
                    snapshots = [await provider.arefresh_quota() for provider in warmups]
            if parallel:  # A failed gather can leave sibling reads running.
                snapshots = await asyncio.gather(*(provider.arefresh_quota() for provider in warmups))
        except asyncio.CancelledError:
            self._router.release_warmups(warmups)
            raise
        self._router.observe_warmups(warmups, snapshots)

    async def _stream(
        self,
        request: Request,
        max_attempts: int | None,
        deadline: float | None,
        first_token_timeout: float | None,
        max_wait: float | None = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        router = self._router
        plan = await self._plan(request, max_attempts, deadline, max_wait)
        token_timeout = first_token_timeout if first_token_timeout is not None else router.first_token_timeout
        while True:
            mark = self._mark()
            step = plan.next()
            if isinstance(step, Wait):
                await self._pause(step, mark)
                continue
            target = step
            provider, started = plan.start_attempt(target)
            output = _StreamOutput(target)
            try:
                events = provider.astream(
                    target.id,
                    router.payload_for(target, request),
                    timeout=plan.time_left(),
                    first_token_timeout=token_timeout,
                    on_snapshots=plan.admitted,  # headers mean the platform accepted it
                )
                async with aclosing(events):
                    async for event in events:
                        if (chunk := output.feed(event)) is not None:
                            yield chunk
            except ProviderFailure as failure:
                if plan.failed(target, failure, started, usage=output.usage):
                    router.observe(provider.name, "*", await provider.arefresh_quota())
                if output.delivered:
                    raise StreamInterrupted(failure, output.take_partial_text(), plan.attempts) from failure
                continue
            except asyncio.CancelledError:
                plan.release(target)
                if output.emitted:
                    try:  # noqa: SIM105 - preserve cancellation even under memory pressure
                        output.release_text()
                    except MemoryError:
                        pass
                raise
            except BaseException:
                plan.release(target)
                raise
            if _finish_stream_attempt(plan, target, started, output, router):
                return
