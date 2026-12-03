# freeai for AI agents

Short contract for agents integrating **free-llm-sdk** (import/CLI: **freeai**).

## Install and import

```bash
uv add free-llm-sdk
# optional OpenTelemetry
uv add "free-llm-sdk[otel]"
```

```python
from freeai import chat, FreeAI, AsyncFreeAI
```

PyPI name ≠ import name. Never install `freeai` or `freeaisdk` from PyPI for this project.

## Prefer these paths (in order)

### 1) One-liner

```python
from freeai import chat
print(chat("Say hello in one short sentence."))
```

No API key is required: anonymous OVHcloud is included by default. With keys in the environment, `chat()` / `FreeAI.from_env()` also use those free-tier presets.

### 2) Env-based client

```python
from freeai import FreeAI

with FreeAI.from_env(
    prefer=["groq:*"],       # optional: bias to a fast provider
    include_keyless=False,   # optional: own keys only (no anonymous OVHcloud)
    max_wait=30,             # wait for quota / cooldown
    deadline=60,             # whole-call time budget
) as ai:
    print(ai.chat("hi", system="Be brief").text)
```

Async: `async with AsyncFreeAI.from_env() as ai: ...`

#### Sharing cooldowns and quota counters

Processes on the same host can share cooldowns and usage counters for the same provider name and API key. Point them at the same SQLite file on a local disk.

```python
from contextlib import closing

from freeai import FreeAI, SQLiteStore

with closing(SQLiteStore("freeai-state.db")) as store, FreeAI.from_env(store=store) as ai:
    print(ai.chat("hi").text)
```

The client exits first. It does not close a store you supplied. If several clients use the same `store` object, close it after the last client and its requests have finished.

#### Reading a text stream

Before the first output, a retryable provider failure can switch models. After output (including reasoning or a tool call), a provider failure raises `StreamInterrupted`. Keep that distinction when saving a reply:

```python
from contextlib import closing

from freeai import FreeAI, StreamInterrupted


def read_text_stream(ai: FreeAI, prompt: str) -> tuple[str, bool]:
    """Return (text, interrupted). Other SDK errors propagate."""
    try:
        with closing(ai.stream(prompt)) as chunks:
            return "".join(chunk.text for chunk in chunks), False
    except StreamInterrupted as exc:
        return exc.partial_text, True
```

`partial_text` contains the text already delivered by the interrupted attempt. If you display chunks as they arrive, don't append it again. With `AsyncFreeAI`, import `aclosing` from `contextlib` and wrap your `async for` loop in `async with aclosing(ai.stream(prompt)) as chunks:` so an early exit closes the stream.

### 3) OpenAI-compatible path

```bash
freeai serve
# base URL: http://127.0.0.1:8787/v1
```

For an in-process call, `OpenAI()` uses `FreeAI.from_env()`. Its non-streaming completions are plain dictionaries:

```python
from freeai.compat import OpenAI

with OpenAI() as client:
    reply = client.chat.completions.create(
        model="auto", messages=[{"role": "user", "content": "Say hello."}]
    )
    print(reply["choices"][0]["message"]["content"])
```

`reply["x_freeai"]["attempts"]` counts all attempts, including the first.

When using the HTTP proxy from another OpenAI SDK, set `max_retries=0`.

## Environment variables (free presets)

| Preset | Env |
|---|---|
| OpenRouter | `OPENROUTER_API_KEY` |
| Groq | `GROQ_API_KEY` |
| Gemini | `GEMINI_API_KEY` |
| Cloudflare | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |
| Z.ai | `ZAI_API_KEY` |
| SambaNova | `SAMBANOVA_API_KEY` |
| NVIDIA | `NVIDIA_API_KEY` |
| Kilo | `KILO_API_KEY` (or anonymous when `include_keyless=True`) |
| Requesty | `REQUESTY_API_KEY` |
| OVHcloud | _(none; anonymous, on by default)_ |

Default `from_env()` only enables **free** tiers. Trial/paid need an explicit `tiers=...` and raise `BillingWarning`.

## Common mistakes

1. Installing `freeai` from PyPI (unrelated package).
2. Importing `free_llm_sdk` (wrong; import is `freeai`).
3. Opening trial/paid tiers without user approval.
4. Retrying aggressively on top of `freeai serve` (double retry / failover).
5. Logging API keys or full prompts in agent traces.

## Copy this skill into another repo

```bash
mkdir -p .agents/skills/freeai
curl -fsSL \
  https://raw.githubusercontent.com/physics91/freeaisdk/main/.agents/skills/freeai/SKILL.md \
  -o .agents/skills/freeai/SKILL.md
```

Cursor users can place the same file under `.cursor/skills/freeai/SKILL.md` if that is the project skill root.

## More detail

- Doc map: `docs/README.md`
- Index: `/llms.txt`
- Full human docs: `README.md`
- Security: `SECURITY.md`
