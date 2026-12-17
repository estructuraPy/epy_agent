"""Tests for image input: declared capability and per-dialect wire shape."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any

import pytest

from epy_agent._assistant._providers import _images, dialects, registry
from epy_agent._assistant._providers.base import ChatRequest, ImageAttachment
from epy_agent._assistant._providers.errors import ProviderRequestError

if TYPE_CHECKING:
    from tests.conftest import FakeHttp

PNG = ImageAttachment("image/png", b"\x89PNG-bytes")
B64 = base64.b64encode(PNG.data).decode("ascii")
TURNS = (
    {"role": "user", "text": "first"},
    {"role": "assistant", "text": "ok", "calls": []},
    {"role": "user", "text": "look"},
)


def _request(**changes: Any) -> ChatRequest:
    fields: dict[str, Any] = {
        "system": "SYS",
        "user": "USER",
        "model": "m",
        "max_tokens": 10,
        "stream": False,
        "images": (PNG,),
    }
    return ChatRequest(**{**fields, **changes})


def _payload(provider: str, **changes: Any) -> dict[str, Any]:
    return dialects.build_payload(
        registry.get_provider(provider), _request(**changes)
    )


def test_every_catalog_provider_declares_image_input() -> None:
    for provider_id in registry.list_providers():
        entry = registry.get_provider(provider_id)
        declared = entry["image_input"]
        if declared is not None:
            form = _images.FORM_BY_DIALECT[entry["dialect"]]
            assert declared["form"] == form


def test_anthropic_puts_a_base64_source_block_before_the_text() -> None:
    body = _payload("anthropic")
    content = body["messages"][-1]["content"]
    assert content[0] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": B64},
    }
    assert content[-1]["text"] == "USER"


def test_anthropic_attaches_to_the_last_neutral_user_turn() -> None:
    body = _payload("anthropic", user="", messages=TURNS)
    assert body["messages"][0]["content"] == "first"
    assert body["messages"][-1]["content"][0]["type"] == "image"
    assert body["messages"][-1]["content"][1] == {
        "type": "text",
        "text": "look",
    }


def test_openai_compatible_uses_a_data_uri_image_part() -> None:
    for provider in ("openai", "openrouter"):
        body = _payload(provider)
        parts = body["messages"][-1]["content"]
        assert parts[0] == {"type": "text", "text": "USER"}
        assert parts[1] == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{B64}"},
        }


def test_ollama_carries_bare_base64_in_the_images_field() -> None:
    body = _payload("ollama", user="", messages=TURNS)
    assert body["messages"][-1] == {
        "role": "user",
        "content": "look",
        "images": [B64],
    }
    assert "images" not in body["messages"][1]
    assert _payload("ollama")["messages"][-1]["images"] == [B64]


def test_gemini_puts_inline_data_parts_before_the_text() -> None:
    for changes in ({}, {"user": "", "messages": TURNS}):
        parts = _payload("google", **changes)["contents"][-1]["parts"]
        assert parts[0] == {
            "inline_data": {"mime_type": "image/png", "data": B64}
        }
        assert "text" in parts[1]


@pytest.mark.parametrize("provider", ["deepseek", "llamacpp"])
def test_a_provider_without_the_capability_refuses_by_name(
    provider: str,
) -> None:
    with pytest.raises(ProviderRequestError, match="does not accept image"):
        _payload(provider)


def test_a_request_without_images_is_unchanged_for_every_provider() -> None:
    for provider_id in registry.list_providers():
        body = _payload(provider_id, images=())
        assert "image" not in str(body)


def test_an_entry_that_omits_the_declaration_is_refused() -> None:
    entry = dict(registry.get_provider("ollama"))
    del entry["image_input"]
    with pytest.raises(ProviderRequestError, match="does not declare"):
        dialects.build_payload(entry, _request(images=()))


def test_a_form_of_another_dialect_is_refused() -> None:
    entry = {
        **registry.get_provider("ollama"),
        "image_input": {"form": "anthropic_source", "media_types": []},
    }
    with pytest.raises(ProviderRequestError, match="takes the form"):
        dialects.build_payload(entry, _request())


def test_an_undeclared_media_type_or_an_empty_image_is_refused() -> None:
    with pytest.raises(ProviderRequestError, match="not 'image/tiff'"):
        _payload("anthropic", images=(ImageAttachment("image/tiff", b"x"),))
    with pytest.raises(ProviderRequestError, match="is empty"):
        _payload("anthropic", images=(ImageAttachment("image/png", b""),))


@pytest.mark.parametrize(
    "provider", ["anthropic", "openai", "google", "ollama"]
)
def test_images_need_a_conversation_that_ends_with_a_user_turn(
    provider: str,
) -> None:
    turns = (*TURNS, {"role": "assistant", "text": "done", "calls": []})
    with pytest.raises(ProviderRequestError, match="final user turn"):
        _payload(provider, user="", messages=turns)


def test_a_vision_request_travels_through_complete(
    monkeypatch: pytest.MonkeyPatch, http: FakeHttp
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    http.queue_json({"content": [{"type": "text", "text": "a drawing"}]})
    reply = registry.complete("anthropic", _request())
    assert reply.text == "a drawing"
    assert http.sent[0]["body"]["messages"][0]["content"][0]["type"] == "image"


def test_a_refused_request_sends_nothing(http: FakeHttp) -> None:
    with pytest.raises(ProviderRequestError):
        registry.complete("deepseek", _request())
    assert http.sent == []
