"""Tool use on the wire: declared protocol, tool schemas and turns.

A provider declares in the catalog how tools reach its model:

* ``native``: the API takes tool schemas and answers with tool calls
  (Anthropic ``tool_use``, OpenAI-compatible function calling);
* ``structured_text``: the model answers a strict JSON action that the
  agent loop validates; ``constrained_output`` names how the backend can
  force that JSON (Ollama ``format``, ``response_format`` for the
  OpenAI-compatible servers, or ``none``).

The protocol is a declared capability: an entry without it refuses to be
used for tools instead of being guessed at.

The agent loop holds its conversation in one neutral shape, converted
here for each dialect:

* ``{"role": "user", "text": str}``
* ``{"role": "assistant", "text": str, "calls": [call, ...]}`` where a
  call is ``{"id": str, "name": str, "arguments": dict}``
* ``{"role": "tool", "id": str, "name": str, "text": str}``
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from epy_agent._core._loaders._loader import require

from .base import ChatRequest
from .errors import ProviderError

__all__ = [
    "CONSTRAINED_MODES",
    "NATIVE",
    "STRUCTURED_TEXT",
    "anthropic_messages",
    "anthropic_tools",
    "constrained_output",
    "decoding",
    "gemini_contents",
    "openai_messages",
    "openai_tools",
    "plain_turns",
    "read_anthropic_calls",
    "read_openai_calls",
    "tool_protocol",
    "web_search_tool",
]

NATIVE = "native"
STRUCTURED_TEXT = "structured_text"
CONSTRAINED_MODES = frozenset({"format", "response_format", "none"})


def _pid(entry: dict[str, Any]) -> str:
    return str(entry.get("provider_id", "?"))


def tool_protocol(entry: dict[str, Any]) -> str:
    """Return the declared tool protocol of a provider.

    Raises:
        ProviderError: If the entry declares none, or an unknown one.
    """
    value = entry.get("tool_protocol")
    if value not in {NATIVE, STRUCTURED_TEXT}:
        raise ProviderError(
            f"provider {_pid(entry)!r} declares no valid tool_protocol "
            f"(got {value!r}); declare 'native' or 'structured_text' in "
            f"the providers catalog.",
            provider=_pid(entry),
        )
    return str(value)


def constrained_output(entry: dict[str, Any]) -> str:
    """Return how the backend constrains output to a JSON schema."""
    value = require(entry, "constrained_output")
    if value not in CONSTRAINED_MODES:
        raise ProviderError(
            f"provider {_pid(entry)!r}: constrained_output {value!r} is "
            f"not one of {sorted(CONSTRAINED_MODES)}.",
            provider=_pid(entry),
        )
    return str(value)


def decoding(entry: dict[str, Any]) -> dict[str, Any]:
    """Return the deterministic sampling settings the provider declares."""
    value = require(entry, "decoding")
    if not isinstance(value, dict):
        raise ProviderError(
            f"provider {_pid(entry)!r}: decoding must be an object.",
            provider=_pid(entry),
        )
    return dict(value)


def web_search_tool(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Return the server-side web search tool a provider declares."""
    value = entry.get("server_web_search")
    return dict(value) if isinstance(value, dict) else None


def _schema(tool: dict[str, Any]) -> dict[str, Any]:
    return dict(tool["parameters"])


def anthropic_tools(
    request: ChatRequest, entry: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return the Anthropic ``tools`` list of a request."""
    tools: list[dict[str, Any]] = [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": _schema(t),
        }
        for t in request.tools
    ]
    if request.web_search:
        declared = web_search_tool(entry)
        if declared is None:
            raise ProviderError(
                f"provider {_pid(entry)!r} declares no server_web_search.",
                provider=_pid(entry),
            )
        tools.append(declared)
    return tools


def openai_tools(request: ChatRequest) -> list[dict[str, Any]]:
    """Return the OpenAI ``tools`` list of a request."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": _schema(t),
            },
        }
        for t in request.tools
    ]


def anthropic_messages(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert neutral turns to Anthropic messages.

    Consecutive tool results are merged into one user turn, as the API
    requires every ``tool_result`` of a step in the next user message.
    """
    out: list[dict[str, Any]] = []
    for turn in messages:
        role = turn["role"]
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if turn["text"]:
                blocks.append({"type": "text", "text": turn["text"]})
            blocks.extend(
                {
                    "type": "tool_use",
                    "id": c["id"],
                    "name": c["name"],
                    "input": c["arguments"],
                }
                for c in turn.get("calls", ())
            )
            out.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": turn["id"],
                "content": turn["text"],
            }
            last = out[-1] if out else None
            if (
                last
                and last["role"] == "user"
                and isinstance(last["content"], list)
                and last["content"][0].get("type") == "tool_result"
            ):
                last["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": "user", "content": turn["text"]})
    return out


def openai_messages(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert neutral turns to OpenAI-compatible chat messages."""
    out: list[dict[str, Any]] = []
    for turn in messages:
        role = turn["role"]
        if role == "assistant":
            row: dict[str, Any] = {
                "role": "assistant",
                "content": turn["text"] or None,
            }
            calls = turn.get("calls", ())
            if calls:
                row["tool_calls"] = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"]),
                        },
                    }
                    for c in calls
                ]
            out.append(row)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": turn["id"],
                    "content": turn["text"],
                }
            )
        else:
            out.append({"role": "user", "content": turn["text"]})
    return out


def plain_turns(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    """Convert neutral turns to plain role/content pairs (Ollama)."""
    return [
        {"role": t["role"], "content": t["text"]}
        for t in messages
        if t["role"] in {"user", "assistant"}
    ]


def gemini_contents(
    messages: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert neutral turns to Gemini ``contents``."""
    return [
        {
            "role": "model" if t["role"] == "assistant" else "user",
            "parts": [{"text": t["text"]}],
        }
        for t in messages
        if t["role"] in {"user", "assistant"}
    ]


def read_anthropic_calls(blocks: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    """Collect the ``tool_use`` blocks of an Anthropic answer."""
    return tuple(
        {
            "id": str(b.get("id", "")),
            "name": str(b.get("name", "")),
            "arguments": dict(b.get("input") or {}),
        }
        for b in blocks
        if isinstance(b, dict) and b.get("type") == "tool_use"
    )


def read_openai_calls(
    message: dict[str, Any], entry: dict[str, Any]
) -> tuple[dict[str, Any], ...]:
    """Collect the ``tool_calls`` of an OpenAI-compatible message.

    Raises:
        ProviderError: If a call carries arguments that are not JSON.
    """
    calls: list[dict[str, Any]] = []
    for item in message.get("tool_calls") or ():
        function = dict(item.get("function") or {})
        raw = function.get("arguments") or "{}"
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError as exc:
            raise ProviderError(
                f"provider {_pid(entry)!r} sent tool arguments that are "
                f"not JSON: {raw!r}",
                provider=_pid(entry),
            ) from exc
        if not isinstance(arguments, dict):
            raise ProviderError(
                f"provider {_pid(entry)!r} sent tool arguments that are "
                f"not an object: {raw!r}",
                provider=_pid(entry),
            )
        calls.append(
            {
                "id": str(item.get("id", "")),
                "name": str(function.get("name", "")),
                "arguments": arguments,
            }
        )
    return tuple(calls)
