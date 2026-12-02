"""Message normalization and OpenAI-style response/chunk parsing (no routing I/O)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .errors import FailureKind, ProviderFailure
from .limits import _finite_float
from .types import ChatResponse, Message, ModelInfo, StreamChunk

Messages = str | Sequence[Message]

_PART_MODALITY = {"image_url": "image", "input_audio": "audio", "file": "file", "video_url": "video"}


def _param_active(value: Any) -> bool:
    """True when a request param meaningfully asks for a capability.

    Empty ``tools=[]`` / ``tool_choice=""`` / ``response_format={}``, falsy scalars such as
    ``reasoning=False`` / ``0``, ``tool_choice="none"``, and the OpenAI default
    ``response_format={"type": "text"}`` must not narrow candidates or force OpenRouter
    ``require_parameters``.
    """
    if isinstance(value, str) and value.strip().casefold() == "none":
        return False
    if isinstance(value, Mapping):
        if set(value) <= {"type"} and str(value.get("type", "")).casefold() in {"", "text", "none"}:
            return False
        return bool(value)
    return bool(value)


_CHARS_PER_TOKEN = 4  # rough size estimate, refined by ``usage`` after each response
_TOKENS_PER_ATTACHMENT = 1000  # images/audio/files count as a flat amount instead of their base64 size
_DEFAULT_OUTPUT_TOKENS = 512  # output reserve when the caller sets no max_tokens
_dump_tools = json.JSONEncoder(default=str).encode  # the estimate includes the default JSON whitespace


def _tool_call_items(value: Any) -> tuple[dict[str, Any], ...]:
    """Only a list of dicts counts; a bare dict would become ``tuple(dict)`` key chars otherwise."""
    if not isinstance(value, list):
        return ()
    return tuple(item for item in value if isinstance(item, dict))


def _response_str(value: Any) -> str | None:
    """API ``model`` / ``finish_reason`` fields; non-strings are treated as missing."""
    return value if isinstance(value, str) else None


def to_response(model: ModelInfo, data: dict[str, Any], *, retry_on_empty: bool) -> ChatResponse:
    raw_choices = data.get("choices")
    choices = raw_choices if isinstance(raw_choices, list) else []
    choice = choices[0] if choices and isinstance(choices[0], dict) else None
    if choice is None or choice.get("finish_reason") == "error":
        raise ProviderFailure(FailureKind.UNAVAILABLE, f"{model.provider}: {model.id} returned an error choice")
    raw_message = choice.get("message")
    message = raw_message if isinstance(raw_message, dict) else {}
    text = content_text(message.get("content"))
    finish_reason = _response_str(choice.get("finish_reason"))
    empty = (not text or text.isspace()) if type(text) is str else not text.strip()
    if empty and not _tool_call_items(message.get("tool_calls")):
        if finish_reason == "length":
            raise output_limit_failure(model)
        if retry_on_empty:
            raise ProviderFailure(FailureKind.EMPTY, f"{model.provider}: {model.id} returned an empty completion")
    raw_usage = data.get("usage")
    return ChatResponse(
        text=text,
        provider=model.provider,
        model=_response_str(data.get("model")) or model.id,
        requested_model=model.id,
        message=message,
        finish_reason=finish_reason,
        usage=dict(raw_usage) if isinstance(raw_usage, Mapping) else None,
        raw=data,
    )


def to_chunk(model: ModelInfo, event: dict[str, Any], fallback_model: str | None = None) -> StreamChunk:
    raw_choices = event.get("choices")
    choices = raw_choices if isinstance(raw_choices, list) else []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    if choice.get("finish_reason") == "error":
        raise ProviderFailure(FailureKind.UNAVAILABLE, f"{model.provider}: {model.id} stream ended with an error")
    raw_delta = choice.get("delta")
    delta = raw_delta if isinstance(raw_delta, dict) else {}
    reasoning = delta.get("reasoning") or delta.get("reasoning_content")
    raw_usage = event.get("usage")
    return StreamChunk(
        text=content_text(delta.get("content")),
        provider=model.provider,
        model=_response_str(event.get("model")) or fallback_model or model.id,
        reasoning=reasoning if isinstance(reasoning, str) else "",
        tool_calls=_tool_call_items(delta.get("tool_calls")),
        finish_reason=_response_str(choice.get("finish_reason")),
        usage=dict(raw_usage) if isinstance(raw_usage, Mapping) else None,
        raw=event,
    )


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Some platforms send ``{"type":"text","text":null}``; treat non-str as empty.
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def empty_stream(model: ModelInfo) -> ProviderFailure:
    return ProviderFailure(FailureKind.EMPTY, f"{model.provider}: {model.id} streamed no output")


def output_limit_failure(model: ModelInfo) -> ProviderFailure:
    return ProviderFailure(
        FailureKind.OUTPUT_LIMIT,
        f"{model.provider}: {model.id} used the whole max_tokens budget (likely on reasoning) "
        "before answering; raise max_tokens or lower the reasoning effort",
    )


def stream_chunk_answered(chunk: StreamChunk) -> bool:
    """True when the chunk carries a user-visible answer (text or tool calls), not reasoning alone."""
    return bool(chunk.text.strip() or chunk.tool_calls)


@dataclass(slots=True)
class _StreamOutput:
    """Output and accounting metadata received during one streaming attempt."""

    target: ModelInfo
    emitted: list[str] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    served: str | None = None
    delivered: bool = False
    answered: bool = False
    finish_reason: str | None = None

    def feed(self, event: dict[str, Any]) -> StreamChunk | None:
        chunk = to_chunk(self.target, event, self.served)
        if chunk.usage is not None:
            self.usage = chunk.usage
        if chunk.finish_reason is not None:
            self.finish_reason = chunk.finish_reason
        if not self.answered and stream_chunk_answered(chunk):
            self.answered = True
        if not self.delivered and not chunk.has_output:
            return None  # role-only preambles do not commit the stream to a model
        self.delivered = True
        self.served = chunk.model
        if chunk.text:
            self.emitted.append(chunk.text)
        return chunk

    def take_partial_text(self) -> str:
        """Keep the joined reply, not its individual strings, in an interruption traceback."""
        partial = "".join(self.emitted)
        self.release_text()
        return partial

    def release_text(self) -> None:
        if all(type(part) is str for part in self.emitted):  # preserve custom chunk lifetimes
            self.emitted.clear()


def _normalize_messages(messages: Messages, system: str | None) -> list[Message]:
    if isinstance(messages, str):
        result: list[Message] = [{"role": "user", "content": messages}]
    else:
        result = []
        for index, message in enumerate(messages):
            if type(message) is not dict and not isinstance(message, Mapping):
                raise TypeError(f"messages[{index}] must be a mapping, got {type(message).__name__}")
            result.append(dict(message))
    if system is not None:
        if not isinstance(system, str):
            raise TypeError(f"system must be a string, got {type(system).__name__}")
        result.insert(0, {"role": "system", "content": system})
    if not result:
        raise ValueError("messages must not be empty")
    return result


def _input_stats(messages: list[Message]) -> tuple[frozenset[str], int, int]:
    """Modalities, text characters and attachment count in the normalized content."""
    found: set[str] = set()
    chars = attachments = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind == "text":
                    text = part.get("text")
                    if isinstance(text, str):
                        chars += len(text)
                else:
                    attachments += 1
                    if kind is not None and (modality := _PART_MODALITY.get(kind)) is not None:
                        found.add(modality)
    return frozenset(found), chars, attachments


def _estimate_tokens(payload: Mapping[str, Any], chars: int, attachments: int) -> float:
    """Prompt plus output reserve, in tokens; attachments count as a flat amount."""
    for message in payload.get("messages", []):
        if isinstance(message, dict) and message.get("tool_calls"):
            chars += len(_dump_tools(message["tool_calls"]))
    if payload.get("tools"):
        chars += len(_dump_tools(payload["tools"]))
    # ``0`` is a valid reserve (falsy); only a missing/invalid value falls back to the default.
    if (output := payload.get("max_completion_tokens")) is None:
        output = payload.get("max_tokens")
    parsed = _finite_float(output)
    if parsed is None:
        parsed = float(_DEFAULT_OUTPUT_TOKENS)
    return float(chars // _CHARS_PER_TOKEN + attachments * _TOKENS_PER_ATTACHMENT + parsed)
