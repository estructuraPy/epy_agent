"""Tests for tool use on the wire."""

from __future__ import annotations

from typing import Any

import pytest

from epy_agent._assistant._providers import _tooling as tl
from epy_agent._assistant._providers import dialects, registry
from epy_agent._assistant._providers.base import ChatRequest
from epy_agent._assistant._providers.errors import ProviderError

TOOL = {
    "name": "add",
    "description": "Add.",
    "parameters": {"type": "object", "properties": {}},
}
TURNS = (
    {"role": "user", "text": "hi"},
    {
        "role": "assistant",
        "text": "thinking",
        "calls": [
            {"id": "c1", "name": "add", "arguments": {"a": 1}},
            {"id": "c2", "name": "add", "arguments": {"a": 2}},
        ],
    },
    {"role": "tool", "id": "c1", "name": "add", "text": "1"},
    {"role": "tool", "id": "c2", "name": "add", "text": "2"},
    {"role": "assistant", "text": "", "calls": []},
    {"role": "user", "text": "more"},
)


def request(**changes: Any) -> ChatRequest:
    base: dict[str, Any] = {
        "system": "sys",
        "user": "",
        "model": "m",
        "max_tokens": 50,
        "stream": False,
        "messages": TURNS,
        "tools": (TOOL,),
    }
    return ChatRequest(**{**base, **changes})


def test_every_catalog_provider_declares_a_protocol() -> None:
    for provider_id in registry.list_providers():
        entry = registry.get_provider(provider_id)
        assert tl.tool_protocol(entry) in {tl.NATIVE, tl.STRUCTURED_TEXT}
        assert tl.constrained_output(entry) in tl.CONSTRAINED_MODES
        assert isinstance(tl.decoding(entry), dict)
    assert registry.get_provider("anthropic")["decoding"] == {}
    assert tl.web_search_tool(registry.get_provider("anthropic"))
    assert tl.web_search_tool(registry.get_provider("ollama")) is None


def test_undeclared_or_invalid_declarations_are_refused() -> None:
    with pytest.raises(ProviderError, match="tool_protocol"):
        tl.tool_protocol({"provider_id": "x", "tool_protocol": "magic"})
    with pytest.raises(ProviderError, match="constrained_output"):
        tl.constrained_output({"constrained_output": "xx"})
    with pytest.raises(ProviderError, match="decoding"):
        tl.decoding({"decoding": 3})


def test_anthropic_payload_and_parse() -> None:
    entry = registry.get_provider("anthropic")
    body = dialects.build_payload(entry, request(web_search=True))
    assert body["tools"][0]["input_schema"] == TOOL["parameters"]
    assert body["tools"][1]["name"] == "web_search"
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert [b["type"] for b in msgs[1]["content"]] == [
        "text",
        "tool_use",
        "tool_use",
    ]
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["c1", "c2"]
    plain = dialects.build_payload(
        entry, request(messages=(), user="u", tools=())
    )
    assert "tools" not in plain
    data = {
        "content": [
            {"type": "tool_use", "id": "z", "name": "add", "input": {"a": 1}}
        ],
        "stop_reason": "tool_use",
    }
    response = dialects.parse_response(entry, request(), data)
    assert response.text == ""
    assert response.calls == (
        {"id": "z", "name": "add", "arguments": {"a": 1}},
    )


def test_anthropic_search_without_declaration_is_refused() -> None:
    entry = {**registry.get_provider("anthropic")}
    del entry["server_web_search"]
    with pytest.raises(ProviderError, match="server_web_search"):
        dialects.build_payload(entry, request(web_search=True))


def test_openai_payload_and_parse() -> None:
    entry = registry.get_provider("openai")
    schema = {"type": "object"}
    body = dialects.build_payload(entry, request(schema=schema, seed=3))
    assert body["tools"][0]["function"]["name"] == "add"
    assert body["seed"] == 3
    assert body["response_format"]["json_schema"]["schema"] == schema
    roles = [m["role"] for m in body["messages"]]
    assert roles == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "user",
    ]
    assert (
        body["messages"][2]["tool_calls"][0]["function"]["arguments"]
        == '{"a": 1}'
    )
    assert body["messages"][5]["content"] is None
    plain = dialects.build_payload(
        entry, request(messages=(), user="u", tools=())
    )
    assert "tools" not in plain and "seed" not in plain
    message = {
        "content": None,
        "tool_calls": [
            {"id": "q", "function": {"name": "add", "arguments": '{"a": 5}'}},
            {"id": "r", "function": {"name": "add", "arguments": {"a": 6}}},
            {"id": "s", "function": {"name": "add"}},
        ],
    }
    data = {"choices": [{"message": message, "finish_reason": "tool_calls"}]}
    calls = dialects.parse_response(entry, request(), data).calls
    assert [c["arguments"] for c in calls] == [{"a": 5}, {"a": 6}, {}]


@pytest.mark.parametrize("raw", ["not json", "[1]"])
def test_openai_bad_arguments_are_flagged_not_fatal(raw: str) -> None:
    entry = registry.get_provider("openai")
    message = {
        "tool_calls": [
            {"id": "q", "function": {"name": "add", "arguments": raw}}
        ]
    }
    calls = dialects.parse_response(
        entry, request(), {"choices": [{"message": message}]}
    ).calls
    assert calls[0]["arguments"] == {}
    assert "not" in calls[0]["error"] and raw in calls[0]["error"]


def test_constrained_modes_per_backend() -> None:
    schema = {"type": "object"}
    ollama = registry.get_provider("ollama")
    body = dialects.build_payload(
        ollama, request(schema=schema, seed=7, temperature=0.0)
    )
    assert body["format"] == schema
    assert body["options"]["seed"] == 7
    assert [m["role"] for m in body["messages"]] == [
        "system",
        "user",
        "assistant",
        "assistant",
        "user",
    ]
    assert "format" not in dialects.build_payload(
        ollama, request(messages=(), user="u")
    )
    llama = registry.get_provider("llamacpp")
    assert "response_format" in dialects.build_payload(
        llama, request(schema=schema)
    )
    google = registry.get_provider("google")
    body = dialects.build_payload(google, request(seed=2))
    assert body["generationConfig"]["seed"] == 2
    assert body["contents"][1]["role"] == "model"
    plain = dialects.build_payload(google, request(messages=(), user="u"))
    assert plain["contents"][0]["parts"][0]["text"] == "u"
    assert "seed" not in plain["generationConfig"]
