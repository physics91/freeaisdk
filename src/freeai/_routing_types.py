"""Shared routing types and store-key helpers used by Router and Plan."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from .cooldown import _cooldown_entry, _cooldown_failure_count, _cooldown_until
from .limits import Cost, Limit, RateSnapshot, State, _finite_float
from .types import Requirements


class Reservation(NamedTuple):
    """One attempt's pending quota charges and process-local probe claims.

    ``probed`` names the estimated windows this request was sent beyond, each with the size it had
    then (see :mod:`freeai._adapt`). Its half-open ``cooldown_claims`` last until slot release.
    """

    id: str
    keys: tuple[str, ...]
    probed: tuple[tuple[str, float], ...] = ()
    cooldown_claims: tuple[str, ...] = ()


_NO_RESERVATION = Reservation("", ())
_MAX_BAD_REQUESTS_PER_PROVIDER = 2  # the same rejection twice means this provider dislikes the request


@dataclass(frozen=True, slots=True)
class Request:
    payload: dict[str, Any]
    requirements: Requirements
    models: tuple[str, ...]
    cost: Cost
    prefer: tuple[str, ...] = ()  # alias patterns: ordering only


@dataclass(frozen=True, slots=True)
class Wait:
    """Every candidate is busy; sleep this long, then ask the plan again.

    ``group`` names the models the request can still use. Requests waiting with the same group are
    interchangeable, so one of them is enough to try when quota frees up.
    """

    delay: float
    group: frozenset[str] = field(default=frozenset(), compare=False)


def _cooldown_bundle(tx: State, sid: str, *, scan_models: bool) -> tuple[float, str, bool, dict[str, Any] | None]:
    """Provider ready time, cooldown key, probe requirement, and optional authoritative model-id map.

    When scanning multiple candidates with ``items_with_prefix``, the model map is complete for
    this transaction (missing id means ready). Otherwise callers use point lookups.
    """
    key = _provider_key(sid)
    entry = _cooldown_entry(tx, key)
    ready = _cooldown_until(entry)
    needs_probe = _cooldown_failure_count(entry) > 0
    items_with_prefix = getattr(tx, "items_with_prefix", None)
    if not scan_models or not callable(items_with_prefix):
        return ready, key, needs_probe, None
    prefix = f"cd:m:{sid}|"
    models = {key.removeprefix(prefix): entry for key, entry in items_with_prefix(prefix) if isinstance(entry, dict)}
    return ready, key, needs_probe, models


def _model_key(sid: str, model_id: str) -> str:
    """Cooldown key for one model. ``sid`` must not contain ``|`` (names use ``#`` for key digests)."""
    return f"cd:m:{sid}|{model_id}"


def _provider_key(sid: str) -> str:
    return f"cd:p:{sid}"


def _learned_key(sid: str) -> str:
    return f"ql:{sid}"


# Stored JSON fields may be lists or objects, so membership must not require a hash.
_LEARNED_WINDOWS = ("minute", "hour", "day", "month")
_LEARNED_UNITS = ("requests", "tokens", "output_tokens")
_LEARNED_SCOPES = ("model", "provider")


def _learned_identity(entry: Mapping[str, Any]) -> tuple[Any, Any, Any, Any] | None:
    """Identity of a learned limit row; ``model`` stays ``None`` for provider scope.

    Incomplete or type-corrupt store rows return ``None`` so callers can skip them.
    """
    try:
        per, unit, scope, model = entry["per"], entry["unit"], entry["scope"], entry["model"]
    except KeyError:
        return None
    if per not in _LEARNED_WINDOWS or unit not in _LEARNED_UNITS or scope not in _LEARNED_SCOPES:
        return None
    if model is not None and not isinstance(model, str):
        return None
    return per, unit, scope, model


type _ReportedWindows = dict[tuple[str, str], set[str]]


def _target(window: Limit | RateSnapshot, model_id: str) -> str:
    return f"{model_id}" if window.scope == "model" else "*"  # same target as Limit.key()


def _covered(model_id: str, *groups: Iterable[RateSnapshot]) -> _ReportedWindows:
    """Adaptation checks for any reading of a window; settlement checks its specific counter."""
    covered: _ReportedWindows = {}
    for group in groups:
        for snapshot in group:
            covered.setdefault((snapshot.per, snapshot.unit), set()).add(_target(snapshot, model_id))
    return covered


def _unreported(limits: list[Limit], model_id: str, covered: _ReportedWindows) -> list[Limit]:
    if not covered:
        return limits
    return [
        limit
        for limit in limits
        if (targets := covered.get((limit.per, limit.unit))) is None or _target(limit, model_id) not in targets
    ]


def _usage_number(value: Any) -> float | None:
    """Token counts from usage objects; JSON may send floats or numeric strings."""
    try:
        return _finite_float(value)
    except OverflowError:
        return None  # a JSON integer too large for the quota counters


def _output_tokens(usage: Mapping[str, Any] | None) -> float | None:
    return _usage_number(usage.get("completion_tokens")) if isinstance(usage, Mapping) else None


def _total_tokens(usage: Mapping[str, Any] | None) -> float | None:
    if not isinstance(usage, Mapping):
        return None
    if (total := _usage_number(usage.get("total_tokens"))) is not None:
        return total
    parts = [
        number
        for key in ("prompt_tokens", "completion_tokens")
        if (number := _usage_number(usage.get(key))) is not None
    ]
    return float(sum(parts)) if parts else None
