"""Candidate ordering for :class:`~freeai._core.Router` (prefer/exclude/strategy/health)."""

from __future__ import annotations

import random
import re
import threading
from collections.abc import Mapping, Sequence
from typing import Protocol

from .health import HealthStats
from .limits import _compiled_globs
from .providers import Provider
from .types import ModelInfo, Requirements

# Model families that are listed by providers but cannot hold a conversation.
DEFAULT_EXCLUDE: tuple[str, ...] = (
    "*content-safety*",
    "*guard*",
    "*whisper*",
    "*tts*",
    "*orpheus*",  # Groq TTS ids (canopylabs/orpheus-*) omit "tts"
    "*embed*",
    "*bge*",  # BAAI embedding ids (e.g. OVH bge-m3) omit "embed"
    "*stable-diffusion*",  # image generators listed beside chat models
)
# Only these exact *literal* globs can use substring matching in routing and audits.
_DEFAULT_GLOBS = DEFAULT_EXCLUDE
_DEFAULT_LITERALS = (
    tuple(p[1:-1] for p in _DEFAULT_GLOBS) if all(re.fullmatch(r"\*[a-z0-9-]+\*", p) for p in _DEFAULT_GLOBS) else ()
)


class _OrderRequest(Protocol):
    @property
    def models(self) -> tuple[str, ...]: ...
    @property
    def prefer(self) -> tuple[str, ...]: ...
    @property
    def requirements(self) -> Requirements: ...


class OrderPolicy:
    """Owns prefer/exclude/strategy filtering; shares the router's health, rng, and lock."""

    __slots__ = (
        "_by_name",
        "_copy_for_shuffle",
        "_lock",
        "_rng",
        "allow_training",
        "exclude",
        "health",
        "prefer",
        "providers",
        "strategy",
    )

    def __init__(
        self,
        *,
        providers: Sequence[Provider],
        prefer: Sequence[str],
        exclude: Sequence[str],
        strategy: str,
        allow_training: bool,
        by_name: Mapping[str, Provider],
        health: HealthStats,
        rng: random.Random,
        copy_for_shuffle: bool,
        lock: threading.Lock,
    ) -> None:
        self.providers = providers
        self.prefer = prefer
        self.exclude = exclude
        self.strategy = strategy
        self.allow_training = allow_training
        self._by_name = by_name
        self.health = health
        self._rng = rng
        self._copy_for_shuffle = copy_for_shuffle
        self._lock = lock

    def order(self, request: _OrderRequest, pools: Mapping[str, Sequence[ModelInfo]], *, turn: int) -> list[ModelInfo]:
        """Candidates for ``request`` in the order they will be tried (ignoring cooldowns)."""
        ranks: dict[str, int] | None = None
        if request.models:  # explicit choice overrides the default exclusions
            # Same patterns drive filter and prefer-order; compute rank once per model.
            pool = []
            ranks = {}
            literals = None
            needed = _literal_threshold(request.models)
            for provider in self.providers:
                models = pools.get(provider.name, ())
                if needed and (type(models) is list or type(models) is tuple):
                    needed -= len(models)
                    if needed <= 0:
                        literals = _literal_ranks(request.models)
                        needed = 0
                for m in models:
                    rank = _rank(m, request.models, literals)
                    if rank < len(request.models):
                        pool.append(m)
                        ranks[m.key] = rank
            del literals  # matching ranks no longer need the full name index
        else:
            pool = [
                m
                for provider in self.providers
                for m in pools.get(provider.name, ())
                if _rank(m, self.exclude) == len(self.exclude)
            ]
        pool = [m for m in pool if m.satisfies(request.requirements) and self._privacy_ok(m)]

        patterns = request.models or request.prefer or self.prefer
        groups: dict[tuple[bool, int], list[ModelInfo]] = {}
        for m in pool:
            rank = ranks[m.key] if ranks is not None else _rank(m, patterns)
            groups.setdefault((m.is_router, rank), []).append(m)
        del pool  # groups now hold every candidate
        if (
            ranks is not None
            and len(ranks) >= 1024
            and type(self.strategy) is str
            and self.strategy == "health"
            and all(type(key) is str for key in ranks)
        ):
            del ranks  # Free large rank maps before allocating health scores; keep custom keys alive.
        ordered: list[ModelInfo] = []
        for key in sorted(groups):
            ordered.extend(self._arrange(groups[key], turn))
        return ordered

    def tiers(self, request: _OrderRequest, ordered: Sequence[ModelInfo]) -> dict[str, int] | None:
        """The static group of each candidate, for ``strategy="quota"`` (None for the others).

        Groups are what ``prefer``, an explicit ``model`` and routers-last decide. Quota-aware
        selection only chooses inside the first group that has a ready candidate.
        """
        if self.strategy != "quota":
            return None
        patterns = request.models or request.prefer or self.prefer
        unranked = type(patterns) is tuple and not patterns and type(ordered) is list
        if unranked and all(
            type(m) is ModelInfo and m.is_router is False and type(m.id) is str and type(m.provider) is str
            for m in reversed(ordered)
        ):
            return {}  # Missing keys share one tier; unlike None, this keeps quota scoring enabled.
        literals = None
        if request.models and (type(ordered) is list or type(ordered) is tuple):
            needed = _literal_threshold(request.models)
            if needed and len(ordered) >= needed:
                literals = _literal_ranks(request.models)
        elif unranked:
            router_tiers = _router_tiers(ordered)
            if router_tiers is not None:
                return router_tiers
        tiers: dict[str, int] = {}
        last: tuple[bool, int] | None = None
        index = -1
        for model in ordered:
            group = (model.is_router, _rank(model, patterns, literals))
            if group != last:
                index, last = index + 1, group
            tiers[model.key] = index
        return tiers

    def _privacy_ok(self, model: ModelInfo) -> bool:
        if self.allow_training:
            return True
        return model.trains_on_prompts is False or self._by_name[model.provider].can_deny_training

    def _arrange(self, group: list[ModelInfo], turn: int) -> list[ModelInfo]:
        if self.strategy == "random":
            if self._copy_for_shuffle:  # a caller's shuffle may remove models rather than permute them
                group = group[:]
            self._rng.shuffle(group)
        elif self.strategy == "round_robin" and group:
            size = len(group)
            offset = turn % size
            if offset:
                # Rotate the private group by moving the shorter of its two parts.
                if offset > size // 2:
                    tail = group[offset:]
                    del group[offset:]
                    group[:0] = tail
                else:
                    head = group[:offset]
                    del group[:offset]
                    group.extend(head)
        elif self.strategy == "health":
            group = self._power_of_two(group)
        return group

    def _power_of_two(self, group: list[ModelInfo]) -> list[ModelInfo]:
        """Order by repeated power-of-two-choices on the health score (load spreads, bad models sink)."""
        with self._lock:
            remaining = [(m, self.health.score(m.key)) for m in group]
        ordered: list[ModelInfo] = []
        while len(remaining) > 1:
            a, b = self._rng.sample(range(len(remaining)), 2)
            pick = a if remaining[a][1] >= remaining[b][1] else b
            ordered.append(remaining.pop(pick)[0])
        if remaining:
            ordered.append(remaining[0][0])
        return ordered


def _router_tiers(ordered: Sequence[ModelInfo]) -> dict[str, int] | None:
    """Store only the router suffix; ordinary models share the missing-key tier."""
    tiers: dict[str, int] = {}
    for m in ordered:
        if type(m) is not ModelInfo or type(m.id) is not str or type(m.provider) is not str:
            return None
        if m.is_router is True:
            tiers[m.key] = 1
        elif m.is_router is not False or tiers:
            return None  # custom flag or an ordinary model after a router
    return tiers


def _literal_threshold(patterns: Sequence[str]) -> int:
    """Minimum catalog size at which indexing a long explicit list pays off; zero disables it."""
    size = len(patterns)
    return min(size, 64) if size >= 16 else 0


def _literal_ranks(patterns: Sequence[str]) -> dict[str, int] | None:
    if any(type(p) is not str or "*" in p or "?" in p or "[" in p for p in patterns):
        return None
    ranks: dict[str, int] = {}
    for index, pattern in enumerate(patterns):
        ranks.setdefault(pattern, index)
    return ranks


def _rank(model: ModelInfo, patterns: Sequence[str], literals: dict[str, int] | None = None) -> int:
    """Index of the first pattern matching the model's id or provider:id key, else len(patterns)."""
    if not patterns:
        return 0
    key = model.key
    if literals is not None and type(model) is ModelInfo and type(model.id) is str and type(model.provider) is str:
        missing = len(patterns)
        return min(literals.get(key, missing), literals.get(model.id, missing))
    if (
        patterns is _DEFAULT_GLOBS
        and _DEFAULT_LITERALS
        and type(model) is ModelInfo
        and type(key) is str
        and type(model.id) is str
        and type(model.provider) is str
        and key.endswith(model.id)
    ):
        for index, fragment in enumerate(_DEFAULT_LITERALS):
            if fragment in key:
                return index
        return len(patterns)
    for index, matcher in enumerate(_compiled_globs(patterns)):
        if matcher.match(key) is not None or matcher.match(model.id) is not None:
            return index
    return len(patterns)
