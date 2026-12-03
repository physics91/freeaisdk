"""FreeAI: one ``chat()`` call that fails over across free models and providers."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import replace
from typing import Any, Self, Unpack, cast

from ._core import (
    DEFAULT_EXCLUDE,
    Messages,
    Plan,
    Request,
    Router,
    RouterOptions,
    Wait,
    _rank,
    empty_stream,
    output_limit_failure,
)
from ._http import logger
from ._messages import _StreamOutput
from ._order import _DEFAULT_GLOBS, _DEFAULT_LITERALS
from .errors import (
    ExhaustedError,
    FailureKind,
    FreeAIError,
    OutputLimitError,
    ProviderFailure,
    StreamInterrupted,
    _note_cleanup_error,
)
from .limits import Cost
from .providers import Completion, OpenRouter, Provider, Tier, build_from_env
from .types import CatalogDrift, ChatResponse, ModelInfo, Requirements, StreamChunk

__all__ = ["DEFAULT_EXCLUDE", "FreeAI", "chat", "stream"]

_NO_COST = Cost(0.0, 0.0)  # listing models reserves nothing

# How often requests waiting for quota look for changes other processes made to a shared store.
_POLL_SECONDS = 0.25


def _discovery_pool(jobs: int) -> ThreadPoolExecutor:
    """Bound the threads used for parallel catalog and quota reads."""
    workers = min(jobs, 32, (os.cpu_count() or 1) + 4)
    return ThreadPoolExecutor(max_workers=workers)


@contextmanager
def _quota_reads(router: Router, providers: Sequence[Provider]) -> Iterator[None]:
    """A failed batch of reads can be retried until publication starts."""
    try:
        yield
    except (Exception, KeyboardInterrupt) as exc:
        try:
            router.release_warmups(providers)
        except Exception as cleanup:
            _note_cleanup_error(exc, "Releasing quota warmups", cleanup)
        raise


def _release_unstarted_text(items: list[Messages], first: int | None) -> None:
    """Drop queued text from an abort traceback without finalizing caller-defined objects."""
    if first is not None and first < len(items) and all(type(item) is str for item in items):
        del items[first:]


def _remaining_after_close_failure(providers: Iterator[Provider]) -> Iterator[Provider]:
    """Stop if the iterator itself fails; the original provider close error takes precedence."""
    while True:
        try:
            provider = next(providers)
        except Exception:
            return
        yield provider


def _note_provider_close_failure(first: Exception, extra: Exception) -> None:
    try:
        BaseException.add_note(first, f"Closing another provider also failed: {type(extra).__name__}")
    except Exception:
        return  # a custom exception may not accept notes; keep closing providers


def _close_after_failure(providers: Iterator[Provider], first: Exception) -> None:
    for provider in _remaining_after_close_failure(providers):
        try:
            provider.close()
        except Exception as extra:
            _note_provider_close_failure(first, extra)


def _finish_stream_attempt(
    plan: Plan, target: ModelInfo, started: float, output: _StreamOutput, router: Router
) -> bool:
    """Settle a normally exhausted stream. Return False to try the next model."""
    if not output.answered and output.finish_reason == "length":
        limit_failure = output_limit_failure(target)
        plan.failed(target, limit_failure, started, usage=output.usage)
        try:  # noqa: SIM105 - do not allocate a context manager during memory pressure
            output.release_text()
        except MemoryError:
            pass  # preserve the terminal output-limit error
        raise OutputLimitError(limit_failure.message, plan.attempts) from None
    # Match chat EMPTY: reasoning-only (or other non-answer) streams fail over too.
    if not output.answered and router.retry_on_empty:
        plan.failed(target, empty_stream(target), started, usage=output.usage)
        return False
    try:
        plan.succeeded(target, started, usage=output.usage, served_model=output.served)
    except Exception:
        output.release_text()  # don't retain the delivered reply in a settlement traceback
        raise
    return True


def _read_version(version: Callable[[], int] | None) -> int | None:
    if version is None:
        return None
    try:
        return version()
    except Exception:  # polling is best effort: the wait still ends on time
        logger.debug("could not poll the state store for changes", exc_info=True)
        return None


class _Waiter:
    """One sync wait slot; ``alive`` is cleared when the wait ends or a wake claims it."""

    __slots__ = ("alive", "event")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.alive = True


def _discard_waiter[T](queue: deque[T], waiter: T) -> bool:
    """Remove a wait slot once, without scanning the group when its newest request leaves."""
    if queue and queue[-1] is waiter:
        queue.pop()
        return True
    try:
        queue.remove(waiter)
    except ValueError:
        return False
    return True


class _Wakeups:
    """Requests of this client waiting for quota, grouped by the models they can still use.

    Each change the router reports wakes the oldest waiter of every group: requests that can use
    the same models are interchangeable, so trying one of them is enough. With a store other
    processes write to (``version``), waiting threads also look for their changes every
    ``_POLL_SECONDS``, and the first to see one wakes every group.
    """

    def __init__(self, version: Callable[[], int] | None = None) -> None:
        self._lock = threading.Lock()
        self._changes = 0
        self._waiting: dict[frozenset[str], deque[_Waiter]] = {}
        self._version = version
        self._reported = -math.inf  # when a waiting thread last reported another process's change

    def mark(self) -> tuple[int, int | None]:
        """Taken before planning, so :meth:`wait` also catches changes made while the plan ran."""
        return self._changes, _read_version(self._version)

    def wake(self) -> None:
        with self._lock:
            self._changes += 1
            for group in list(self._waiting):
                queue = self._waiting[group]
                while queue:
                    waiter = queue.popleft()
                    if waiter.alive:
                        waiter.alive = False
                        waiter.event.set()
                        break
                if not queue:
                    del self._waiting[group]

    def wake_all(self) -> None:
        """Wake every waiter: a batch was cancelled, and its requests must notice now."""
        with self._lock:
            self._changes += 1
            for queue in self._waiting.values():
                for waiter in queue:
                    if waiter.alive:
                        waiter.alive = False
                        waiter.event.set()
            self._waiting.clear()

    def wait(self, delay: float, mark: tuple[int, int | None], group: frozenset[str]) -> None:
        """Sleep up to ``delay``; return early when woken, or at once if a change came since ``mark``."""
        changes, version = mark
        waiter = _Waiter()
        with self._lock:
            if self._changes != changes:
                return
            self._waiting.setdefault(group, deque()).append(waiter)
        woken = False
        try:
            woken = self._sleep(waiter.event, delay, version)
        finally:
            forward = False
            with self._lock:
                claimed = not waiter.alive
                waiter.alive = False
                queue = self._waiting.get(group)
                if not claimed and queue is not None and _discard_waiter(queue, waiter) and not queue:
                    del self._waiting[group]
                # Wake took our slot after we timed out: pass the signal to the next peer.
                forward = claimed and not woken and bool(self._waiting.get(group))
            if forward:
                self.wake()

    def _sleep(self, event: threading.Event, delay: float, version: int | None) -> bool:
        """Wait up to ``delay``; return whether the event was set (a wake arrived)."""
        deadline = time.monotonic() + delay
        if version is None:
            return event.wait(delay)
        looked = time.monotonic()
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return event.is_set()
            if event.wait(min(left, _POLL_SECONDS)):
                return True
            current = _read_version(self._version)
            if current is None:  # the store failed: sleep out the rest
                return event.wait(max(0.0, deadline - time.monotonic()))
            now = time.monotonic()
            if current != version:
                version = current
                self._other_process_changed(since=looked, now=now)
            looked = now

    def _other_process_changed(self, since: float, now: float) -> None:
        with self._lock:
            if self._reported >= since:
                return  # another waiting thread reported a change after we last looked
            self._reported = now
        self.wake()


class _ClientBase:
    """Configuration shared by the sync and async clients (see :class:`~freeai._core.Router`)."""

    def __init__(
        self, providers: Provider | Sequence[Provider] | None = None, **options: Unpack[RouterOptions]
    ) -> None:
        if providers is None:
            providers = [OpenRouter()]
        self._router = Router(providers, **options)

    @classmethod
    def from_env(cls, *, tiers: Iterable[Tier] = ("free",), include_keyless: bool | None = None, **kwargs: Any) -> Self:
        """Use every preset whose environment variables are set and whose tier is in ``tiers``.

        Only ``"free"`` presets are enabled by default; pass ``tiers=("free", "trial")`` to opt into
        trial credit (Cerebras, Cohere) or ``"paid"`` for pay-as-you-go keys (Mistral).

        Anonymous endpoints need no key, so using them sends prompts to a platform you have no
        account with. By default only OVHcloud's are used, which states that it never trains on
        prompts; ``include_keyless=True`` adds Kilo without a key (its free models may train on
        prompts), and ``include_keyless=False`` uses none, so that only your own keys are spent.
        """
        return cls(build_from_env(tiers, include_keyless), **kwargs)

    @property
    def providers(self) -> list[Provider]:
        return self._router.providers

    @property
    def max_wait(self) -> float:
        """Seconds a request may wait for cooldowns and quota unless the call says otherwise."""
        return self._router.max_wait

    def status(self) -> dict[str, dict[str, float]]:
        """Remaining cooldown seconds per model key and per provider."""
        return self._router.status()

    def health(self) -> dict[str, dict[str, float]]:
        """Smoothed success rate and latency per model key (used by ``strategy="health"``)."""
        return self._router.health_snapshot()

    def _request(
        self,
        messages: Messages,
        system: str | None,
        model: str | Sequence[str] | None,
        require: Iterable[str],
        min_context: int | None,
        params: dict[str, Any],
    ) -> Request:
        return self._router.prepare(messages, system, model, require, min_context, params)

    def _model_list_request(
        self, require: Iterable[str], input_modalities: Iterable[str], min_context: int | None, refresh: bool
    ) -> Request:
        if refresh:
            for provider in self.providers:
                provider.invalidate()
        requirements = Requirements(frozenset(require), frozenset(input_modalities), min_context)
        return Request({}, requirements, (), _NO_COST)

    @staticmethod
    def _abort_chat_attempt(plan: Plan, target: ModelInfo, started: float, completion: Completion | None) -> None:
        if completion is None:
            plan.release(target)
            return
        # The platform already answered: keep the request charge and settle any reported usage.
        plan.failed(
            target,
            ProviderFailure(FailureKind.REJECTED, f"{target.provider}: {target.id}: aborted after response"),
            started,
            completion.snapshots,
            usage=completion.body.get("usage") if isinstance(completion.body, dict) else None,
        )

    @staticmethod
    def _pools_from(
        results: Iterable[tuple[Provider, Sequence[ModelInfo] | FreeAIError]],
    ) -> dict[str, Sequence[ModelInfo]]:
        pools: dict[str, Sequence[ModelInfo]] = {}
        for provider, result in results:
            if isinstance(result, FreeAIError):
                logger.warning("skipping provider %s: %s", provider.name, result)
            else:
                pools[provider.name] = result
        return pools

    def _chat_models_only(self, drift: CatalogDrift) -> CatalogDrift:
        """Drop unpinned ids this client would never chat with (``exclude``: guards, speech, embeddings)."""
        exclude = self._router.exclude
        unfiltered = type(drift) is CatalogDrift and type(exclude) is tuple and not exclude
        use_literals = (
            exclude is _DEFAULT_GLOBS
            and bool(_DEFAULT_LITERALS)
            and type(drift) is CatalogDrift
            and type(drift.provider) is str
        )

        def chats(model_id: str) -> bool:
            if unfiltered and type(model_id) is str:
                return True
            if use_literals and type(model_id) is str and model_id.isascii():
                key = f"{drift.provider}:{model_id.lower()}"
                for literal in _DEFAULT_LITERALS:  # noqa: SIM110 - avoid a generator per catalog entry
                    if literal in key:
                        return False
                return True
            # Catalogs spell ids freely ("Qwen3Guard-Gen-8B", "Qwen3-Embedding-8B"): also match in lower case.
            spellings = {model_id, model_id.lower()}
            return all(_rank(ModelInfo(drift.provider, s), exclude) == len(exclude) for s in spellings)

        return replace(drift, unpinned=tuple(m for m in drift.unpinned if chats(m)))

    def _plan_after_pools(
        self,
        request: Request,
        pools: dict[str, Sequence[ModelInfo]],
        max_attempts: int | None,
        deadline: float | None,
        max_wait: float | None = None,
    ) -> tuple[Plan, Sequence[Provider]]:
        """Order candidates and build a plan; return warmups still needed for ``plan.providers``."""
        router = self._router
        ordered = router.order(request, pools, turn=router.next_turn())
        plan = router.plan(request, ordered, max_attempts=max_attempts, deadline=deadline, max_wait=max_wait)
        return plan, router.claim_warmups(plan.providers)


class FreeAI(_ClientBase):
    """Chat with whichever free model is currently available.

    Every call picks a candidate that can be sent now, sends the request, and on failure benches
    that model (or the whole provider for account-wide limits) and moves to the next one. Options:

    - ``prefer``/``exclude``: glob patterns on model ids or ``provider:id`` keys.
    - ``strategy``: ``"quota"`` (default: the ready candidate whose quota comes back soonest, so
      allowances that refill every minute are spent before daily ones), ``"priority"`` (the first
      ready one in the order given), ``"round_robin"``, ``"random"`` or ``"health"``
      (power-of-two choices on smoothed success rate and latency).
    - ``adapt_limits`` (default True, experimental): learn the real size of request limits per day
      or month that are declared as estimates; ``False`` keeps the declared numbers.
    - ``max_attempts``, ``max_wait`` (seconds spent waiting for cooldowns and quota; ``math.inf``
      waits as long as it takes) and ``deadline`` (total seconds per call; also caps each HTTP
      read). All three can also be given per call.
    - ``first_token_timeout`` (streams): give up on a model that streams no output (text, reasoning
      or tool calls) within this many seconds and fail over; role-only preambles, empty ``choices``
      and keep-alive comments do not count. It is also the read timeout for the rest of that stream,
      so a pause longer than this after output started raises :class:`StreamInterrupted`.
    - ``retry_budget``: after a burst of server failures (5xx, timeouts) stop failing over until
      successes refill it; ``False`` disables it.
    - ``allow_training=False`` keeps only models that do not train on prompts (OpenRouter is asked
      per request not to collect data).
    - ``reject_response``: ``callable(ChatResponse) -> bool | str``; a truthy result fails over.
      Exceptions from the hook are treated as a rejection (not a hard abort).
    - ``store``: :class:`~freeai.SQLiteStore` to share cooldowns and quotas between processes. The
      caller owns it: :meth:`close` does not close the store.
    - ``clock``: wall-clock seconds (default :func:`time.time`). State is stored as epoch time so
      processes can share it; do not pass a monotonic clock.
    """

    def __init__(
        self,
        providers: Provider | Sequence[Provider] | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        **options: Unpack[RouterOptions],
    ) -> None:
        super().__init__(providers, **options)
        self._sleep = sleep
        # A custom ``sleep`` (a fake clock in tests) is used as is; time.sleep is replaced by a wait
        # that ends early when another thread's request, or another process sharing the store,
        # frees quota.
        version = getattr(self._router.store, "version", None)
        self._wakeups = _Wakeups(version) if sleep is time.sleep else None
        if self._wakeups is not None:
            self._router.on_change = self._wakeups.wake

    def _mark(self) -> tuple[int, int | None]:
        return self._wakeups.mark() if self._wakeups is not None else (0, None)

    def _pause(self, step: Wait, mark: tuple[int, int | None]) -> None:
        if self._wakeups is None:
            self._sleep(step.delay)
        else:
            self._wakeups.wait(step.delay, mark, step.group)

    # -- public API ------------------------------------------------------------------------

    def chat(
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
        """Send a chat completion, failing over across free models until one answers.

        ``model`` restricts the candidates (exact ids, ``provider:id`` keys or glob patterns) and
        orders them. ``max_attempts``, ``deadline`` and ``max_wait`` override the client's for this
        call. Extra keyword arguments (``temperature``, ``tools``, ...) go to the API.
        """
        request = self._request(messages, system, model, require, min_context, params)
        return self._chat(request, max_attempts, deadline, max_wait)

    def batch(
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

        Up to ``concurrency`` requests run or wait at a time. The result has one entry per prompt,
        in the order given: the response, or the :class:`FreeAIError` that request ended with (one
        failing does not stop the others). ``on_result(index, result)`` is called from a worker
        thread as each one finishes.

        ``max_wait`` has no limit by default here: when every model is rate limited the batch
        sleeps until quota is back, so a batch larger than a minute's allowance still completes.
        If only a daily allowance is left to wait for, that means sleeping until it resets; pass
        ``max_wait`` or ``deadline`` (both per prompt) to give up earlier. Any other exception, and
        Ctrl-C, stops the batch: requests still waiting are woken and end. (A ``sleep`` of your own,
        as passed to the constructor for tests, cannot be woken and is slept out.)
        """
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        items = list(prompts)
        needs = tuple(require)
        if not items:
            return []
        results: list[ChatResponse | FreeAIError | None] = [None] * len(items)
        stop = threading.Event()

        def answer(index: int) -> None:
            result: ChatResponse | FreeAIError
            try:
                request = self._request(items[index], system, model, needs, min_context, dict(params))
                result = self._chat(request, max_attempts, deadline, max_wait, stop)
            except FreeAIError as exc:
                result = exc
            if type(items[index]) is str:
                items[index] = ""  # release completed input text without finalizing caller-defined objects
            results[index] = result
            if on_result is not None and not stop.is_set():
                on_result(index, result)

        indices = iter(range(len(items)))
        index_lock = threading.Lock()

        def work() -> None:
            try:
                while True:
                    with index_lock:
                        index = None if stop.is_set() else next(indices, None)
                    if index is None:
                        return
                    answer(index)
            except BaseException:
                stop.set()
                raise

        workers = min(concurrency, len(items))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            try:
                for _worker in range(workers):
                    futures.append(pool.submit(work))
                finished, _ = wait(futures, return_when=FIRST_EXCEPTION)
                for future in finished:
                    future.result()  # raises what stopped the batch, if anything did
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                if self._wakeups is not None:
                    self._wakeups.wake_all()
                # After stop, only a worker already inside the lock can still claim an index.
                if not index_lock.locked():
                    try:  # noqa: SIM105 - avoid allocating a context manager during memory pressure
                        _release_unstarted_text(items, next(indices, None))
                    except MemoryError:
                        pass  # preserve the batch failure if releasing the slice needs memory
                raise
        items.clear()  # a returned error's traceback can keep the worker's input list alive
        try:
            return cast(list[ChatResponse | FreeAIError], results)  # every index has completed
        finally:
            results = []  # detach the worker frames without clearing the returned list

    def _chat(
        self,
        request: Request,
        max_attempts: int | None,
        deadline: float | None,
        max_wait: float | None,
        stop: threading.Event | None = None,
    ) -> ChatResponse:
        router = self._router
        plan = self._plan(request, max_attempts, deadline, max_wait)
        while True:
            mark = self._mark()
            # After the mark: a stop that comes later bumps it (``wake_all``), so the wait below
            # returns at once; one that came earlier is seen here.
            if stop is not None and stop.is_set():
                raise ExhaustedError("the batch was stopped", plan.attempts)
            step = plan.next()
            if isinstance(step, Wait):
                self._pause(step, mark)
                continue
            target = step
            provider, started = plan.start_attempt(target)
            completion = None
            try:
                completion = provider.complete(target.id, router.payload_for(target, request), timeout=plan.time_left())
                response = router.to_response(target, completion.body)
            except ProviderFailure as failure:
                extra = completion.snapshots if completion is not None else []
                usage = completion.body.get("usage") if completion is not None else None
                if plan.failed(target, failure, started, extra, usage=usage):
                    router.observe(provider.name, "*", provider.refresh_quota())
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
    ) -> Generator[StreamChunk, None, None]:
        """Stream a chat completion. Failover happens only before the first output token;
        a failure after that raises :class:`StreamInterrupted` with the partial text."""
        request = self._request(messages, system, model, require, min_context, params)
        return self._stream(request, max_attempts, deadline, first_token_timeout, max_wait)

    def models(
        self,
        *,
        require: Iterable[str] = (),
        input_modalities: Iterable[str] = (),
        min_context: int | None = None,
        refresh: bool = False,
    ) -> list[ModelInfo]:
        """Candidate models in the order a request would try them (ignoring cooldowns)."""
        request = self._model_list_request(require, input_modalities, min_context, refresh)
        return self._router.order(request, self._pools(), turn=0)

    def audit(self) -> list[CatalogDrift]:
        """Where each pinned model list differs from the platform's catalog (read-only).

        Providers that discover their models (OpenRouter, Kilo, Requesty) pin nothing and are left
        out. Use it to see when a preset's list needs an update: nothing here changes routing.
        """
        drifts = (provider.catalog_drift() for provider in self.providers)
        return [self._chat_models_only(drift) for drift in drifts if drift is not None]

    def close(self) -> None:
        providers = iter(self.providers)
        while True:
            try:
                provider = next(providers)
            except StopIteration:
                return
            try:
                provider.close()
            except Exception as first:
                _close_after_failure(providers, first)
                raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- internals -------------------------------------------------------------------------

    def _pools(self) -> dict[str, Sequence[ModelInfo]]:
        providers = self.providers
        # Warm catalogs stay sequential (no thread hop). Cold multi-provider fetches match async gather.
        if len(providers) <= 1 or not any(provider.catalog_may_fetch() for provider in providers):
            return self._pools_from((provider, self._snapshot(provider)) for provider in providers)
        batch = tuple(providers)
        with _discovery_pool(len(batch)) as pool:
            results = list(pool.map(self._snapshot, batch))
        return self._pools_from(zip(batch, results, strict=True))

    @staticmethod
    def _snapshot(provider: Provider) -> Sequence[ModelInfo] | FreeAIError:
        try:
            return provider.models_snapshot()
        except FreeAIError as exc:
            return exc

    def _plan(
        self, request: Request, max_attempts: int | None, deadline: float | None, max_wait: float | None = None
    ) -> Plan:
        router = self._router
        # Overlap account-quota HTTP with catalog discovery on the first plan.
        early = router.claim_warmups(p.name for p in self.providers if p.quota_may_fetch())
        if early:
            with _quota_reads(router, early), _discovery_pool(1 + len(early)) as pool:
                pools_future = pool.submit(self._pools)
                snapshots = list(pool.map(lambda provider: provider.refresh_quota(), early))
                pools = pools_future.result()
            router.observe_warmups(early, snapshots)
        else:
            pools = self._pools()
        plan, warmups = self._plan_after_pools(request, pools, max_attempts, deadline, max_wait)
        self._observe_warmups(warmups)
        return plan

    def _observe_warmups(self, warmups: Sequence[Provider]) -> None:
        """Fetch each provider's quota once; parallelize only when several may hit the network."""
        if not warmups:
            return
        with _quota_reads(self._router, warmups):
            if len(warmups) <= 1 or not any(provider.quota_may_fetch() for provider in warmups):
                snapshots = [provider.refresh_quota() for provider in warmups]
            else:
                with _discovery_pool(len(warmups)) as pool:
                    snapshots = list(pool.map(lambda provider: provider.refresh_quota(), warmups))
        self._router.observe_warmups(warmups, snapshots)

    def _stream(
        self,
        request: Request,
        max_attempts: int | None,
        deadline: float | None,
        first_token_timeout: float | None,
        max_wait: float | None = None,
    ) -> Generator[StreamChunk, None, None]:
        router = self._router
        plan = self._plan(request, max_attempts, deadline, max_wait)
        token_timeout = first_token_timeout if first_token_timeout is not None else router.first_token_timeout
        while True:
            mark = self._mark()
            step = plan.next()
            if isinstance(step, Wait):
                self._pause(step, mark)
                continue
            target = step
            provider, started = plan.start_attempt(target)
            output = _StreamOutput(target)
            try:
                events = provider.stream(
                    target.id,
                    router.payload_for(target, request),
                    timeout=plan.time_left(),
                    first_token_timeout=token_timeout,
                    on_snapshots=plan.admitted,  # headers mean the platform accepted it
                )
                with closing(events):
                    for event in events:
                        if (chunk := output.feed(event)) is not None:
                            yield chunk
            except ProviderFailure as failure:
                if plan.failed(target, failure, started, usage=output.usage):
                    router.observe(provider.name, "*", provider.refresh_quota())
                if output.delivered:
                    raise StreamInterrupted(failure, output.take_partial_text(), plan.attempts) from failure
                continue
            except BaseException:
                plan.release(target)  # includes GeneratorExit when the caller stops iterating
                raise
            if _finish_stream_attempt(plan, target, started, output, router):
                return


_default: FreeAI | None = None
_default_lock = threading.Lock()


def _default_client() -> FreeAI:
    global _default
    with _default_lock:
        if _default is None:
            _default = FreeAI.from_env()
        return _default


def chat(messages: Messages, **kwargs: Any) -> ChatResponse:
    """Module-level shortcut using a shared ``FreeAI.from_env()`` client."""
    return _default_client().chat(messages, **kwargs)


def stream(messages: Messages, **kwargs: Any) -> Generator[StreamChunk, None, None]:
    """Module-level shortcut using a shared ``FreeAI.from_env()`` client."""
    return _default_client().stream(messages, **kwargs)
