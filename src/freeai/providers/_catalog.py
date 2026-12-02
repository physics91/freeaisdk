"""Shared catalog parsing helpers for OpenAI-compatible /models responses."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any, Literal

from ..types import ModelInfo

_PriceLayout = Literal["pricing", "input_output"]


def _decode_priced_catalog(decode: Callable[..., Any], layout: _PriceLayout) -> Any:
    """Keep nonzero JSON numbers that rounded to zero exact in the fields that decide eligibility."""
    underflow = False

    def parse_number(token: str) -> float | str:
        nonlocal underflow
        number = float(token)
        if number == 0 and token.lower().partition("e")[0].strip("-0."):
            underflow = True
            return token
        return number

    exact = decode(parse_float=parse_number)
    if not underflow:
        return exact
    # Only for underflow: keep the stock decoder's types everywhere except the affected prices.
    body = decode()
    rows = body.get("data") if isinstance(body, dict) else body
    if isinstance(rows, list):
        exact_rows = exact["data"] if isinstance(exact, dict) else exact
        for row, source in zip(rows, exact_rows, strict=True):
            if not isinstance(row, dict):
                continue
            fields: Iterable[str] = ("input_price", "output_price")
            if layout == "pricing":
                row = row.get("pricing")
                if not isinstance(row, dict):
                    continue
                source = source["pricing"]
                fields = row
            for key in fields:
                if key != "discount" and isinstance(row.get(key), float) and isinstance(source[key], str):
                    row[key] = source[key]
    return body


def _catalog_items(body: Any) -> list[dict[str, Any]]:
    items = body.get("data") if isinstance(body, dict) else body
    if not isinstance(items, list):
        raise ValueError("unexpected /models response shape")
    return [item for item in items if isinstance(item, dict)]


def _as_int(value: Any) -> int | None:
    """JSON numbers may arrive as float or numeric string; bool must not count as an int.

    Accepts ``8192``, ``8192.0``, ``"8192"``, and ``"8192.0"``. Non-integral strings
    (``"1.5"``) are rejected; non-integral floats still truncate via ``int()``.
    Non-finite floats (``inf``/``nan``) are rejected.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            return None
        return int(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.isdigit():
        try:
            return int(text)
        except ValueError:
            return None  # non-decimal digits or a string over the integer conversion limit
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _catalog_capabilities(values: Any) -> frozenset[str] | None:
    if not isinstance(values, list) or not values:
        return None  # an empty wire list means "not reported"
    if type(values) is list and len(values) == 1:
        sample = values[:2]  # a custom decoder may share its list
        if len(sample) == 1 and type(sample[0]) is str and sample[0] == "text":
            return frozenset(("text",))  # keep one "text" string across models, but give each its own set
    try:
        return frozenset(values)
    except TypeError:
        # Retry only plain JSON, not a custom decoder's hashing or iteration.
        wire_types = (str, int, float, bool, type(None), dict, list)
        if type(values) is not list or not all(any(type(v) is t for t in wire_types) for v in values):
            raise
        # An explicitly reported but unusable list must not grant unknown capabilities.
        return frozenset(v for v in values if type(v) is not dict and type(v) is not list)


def _catalog_model(
    provider: str, item: dict[str, Any], *, is_router: bool = False, trains_on_prompts: bool | None = None
) -> ModelInfo:
    """A ``ModelInfo`` from an OpenRouter-style catalog entry (shared by OpenRouter-like gateways)."""
    raw = item.get("architecture")
    architecture: dict[str, Any] = raw if isinstance(raw, dict) else {}
    parameters = item.get("supported_parameters")
    context = item.get("context_length", item.get("context_window"))
    inputs = architecture.get("input_modalities")
    return ModelInfo(
        provider=provider,
        id=str(item["id"]),
        name=item.get("name") if isinstance(item.get("name"), str) else None,
        context_length=context if type(context) is int else _as_int(context),
        input_modalities=_catalog_capabilities(inputs),
        supported_parameters=_catalog_capabilities(parameters),
        is_router=is_router,
        trains_on_prompts=trains_on_prompts,
    )


def _is_zero(value: Any) -> bool:
    if isinstance(value, (int, float)):
        return not isinstance(value, bool) and value == 0
    if not isinstance(value, str):
        return False
    if value == "0":
        return True
    try:
        if float(value) != 0:
            return False
    except ValueError:
        return False
    # float() checks the syntax but can round a nonzero price to zero.
    mantissa = value.lower().partition("e")[0]
    if type(value) is str and mantissa.isascii():
        # After float validation, anything left here is a nonzero digit.
        return not mantissa.strip("+-0._ \t\n\r\v\f")
    return all(int(digit) == 0 for digit in mantissa if digit.isdecimal())


def _is_zero_priced(pricing: Any) -> bool:
    if not isinstance(pricing, dict) or not _is_zero(pricing.get("prompt")) or not _is_zero(pricing.get("completion")):
        return False
    return all(
        _is_zero(value)
        for key, value in pricing.items()
        if key not in ("prompt", "completion", "discount") and isinstance(value, (str, int, float))
    )
