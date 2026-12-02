"""Request preparation: aliases, capability params, and payload shaping for Router."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ._messages import Messages, _estimate_tokens, _input_stats, _normalize_messages, _param_active
from ._routing_types import Request
from .limits import Cost, _finite_float
from .providers import Provider
from .types import ModelInfo, Requirements

# ``model="fast"`` etc.: preference patterns (by model-id naming convention), not a hard filter.
# Unmatched models stay as a fallback, so an alias never makes a request unservable.
ALIASES: dict[str, tuple[str, ...]] = {
    "fast": ("*flash-lite*", "*lightning*", "*nano*", "*-mini*", "*-20b*", "*8b*", "*30b-a3b*", "*flash*"),
    "smart": (
        "*ultra*",
        "*kimi*",
        "*deepseek*",
        "*397b*",
        "*120b*",
        "*super*",
        "*70b*",
        "*command-a-plus*",
        "gemini-3.8*",
    ),
    "coding": ("*coder*", "*code*", "*kimi*", "*deepseek*", "*glm*", "*qwen3*", "*gpt-oss-120b*"),
}

# Request parameters that only some models support; their presence narrows the candidates.
_CAPABILITY_PARAMS = ("tools", "tool_choice", "response_format", "reasoning")
_RESERVED_PARAMS = {"messages", "stream", "models"}
_NUMERIC_PARAMS = {
    "temperature": float,
    "top_p": float,
    "frequency_penalty": float,
    "presence_penalty": float,
    "max_tokens": int,
    "max_completion_tokens": int,
    "top_k": int,
    "seed": int,
}


def _coerce_numeric_params(payload: dict[str, Any]) -> None:
    """Normalize numeric fields in the outgoing payload, preserving already equivalent values."""
    for name, convert in _NUMERIC_PARAMS.items():
        if name not in payload:
            continue
        raw = payload[name]
        number = _finite_float(raw)
        if number is None:
            continue
        if convert is int:
            if type(raw) is int:
                continue
            if type(raw) is str and abs(number) >= 2**53:
                # Adjacent integers can round to the same float here.
                try:
                    payload[name] = int(raw)
                    continue
                except ValueError:
                    pass  # keep the usual numeric coercion for e.g. exponent notation
        value = convert(number)
        if raw != value:
            payload[name] = value


class PreparePolicy:
    """Build a :class:`Request` and adapt payloads for training-denial providers."""

    __slots__ = ("_by_name", "aliases", "allow_training")

    def __init__(
        self,
        *,
        aliases: Mapping[str, Sequence[str]],
        allow_training: bool,
        by_name: Mapping[str, Provider],
    ) -> None:
        self.aliases = aliases
        self.allow_training = allow_training
        self._by_name = by_name

    def prepare(
        self,
        messages: Messages,
        system: str | None,
        model: str | Sequence[str] | None,
        require: Iterable[str],
        min_context: int | None,
        params: dict[str, Any],
    ) -> Request:
        reserved = _RESERVED_PARAMS.intersection(params)
        if reserved:
            raise TypeError(f"unsupported keyword(s) {sorted(reserved)}: use model=[...] or stream()")
        chat_messages = _normalize_messages(messages, system)
        payload = {**params, "messages": chat_messages}
        if len(payload) > 1:  # more than just messages
            _coerce_numeric_params(payload)
            # Only choices[0] is read; extra choices burn quota and some providers reject n != 1.
            payload.pop("n", None)
        parameters = set(require)
        for name in _CAPABILITY_PARAMS:
            if name in payload and _param_active(payload[name]):
                parameters.add(name)
        modalities, chars, attachments = _input_stats(chat_messages)
        requirements = Requirements(frozenset(parameters), modalities, min_context)
        models: tuple[str, ...] = (model,) if isinstance(model, str) else tuple(model or ())
        prefer: tuple[str, ...] = ()
        if len(models) == 1 and models[0] in self.aliases:
            prefer = tuple(self.aliases[models[0]])
            models = ()
        elif len(models) == 1 and models[0] in ("auto", "freeai", "freeai/auto"):
            models = ()
        return Request(payload, requirements, models, Cost(1.0, _estimate_tokens(payload, chars, attachments)), prefer)

    def payload_for(self, model: ModelInfo, request: Request) -> dict[str, Any]:
        provider = self._by_name[model.provider]
        if not self.allow_training and provider.can_deny_training:
            return provider.deny_training(request.payload)
        return request.payload
