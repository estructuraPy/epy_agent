"""Tests for the four wire dialects, driven by the bundled catalog."""

from __future__ import annotations

from typing import Any

import pytest

from epy_agent._assistant._providers import dialects
from epy_agent._assistant._providers.base import ChatRequest
from epy_agent._assistant._providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderRefusalError,
)
from epy_agent._assistant._providers.registry import get_provider


def _request(**changes: Any) -> ChatRequest:
    fields: dict[str, Any] = {
        "system": "SYS",
        "user": "USER",
        "model": "the-model",
        "max_tokens": 321,
        "stream": False,
    }
    return ChatRequest(**{**fields, **changes})


def _entry(provider: str, **changes: Any) -> dict[str, Any]:
    return {**get_provider(provider), **changes}


# --- urls and headers -------------------------------------------------------


def test_the_model_goes_into_the_path_where_the_catalog_says() -> None:
    url = dialects.build_url(get_provider("google"), _request())
    assert url.endswith("/v1beta/models/the-model:generateContent")
    plain = dialects.build_url(get_provider("openai"), _request())
    assert plain == "https://api.openai.com/v1/chat/completions"


def test_a_trailing_slash_on_the_base_url_is_dropped() -> None:
    entry = _entry("ollama", base_url="http://h:1/")
    assert dialects.build_url(entry, _request()) == "http://h:1/api/chat"
    assert dialects.build_models_url(entry) == "http://h:1/api/tags"


def test_a_key_provider_gets_its_catalog_header_and_extras() -> None:
    headers = dialects.build_headers(get_provider("anthropic"), "sk-a")
    assert headers == {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        "x-api-key": "sk-a",
    }
    bearer = dialects.build_headers(get_provider("openrouter"), "sk-o")
    assert bearer["Authorization"] == "Bearer sk-o"
    assert bearer["X-Title"] == "ePy Draft"


def test_a_local_provider_sends_no_credential() -> None:
    assert dialects.build_headers(get_provider("ollama"), None) == {
        "content-type": "application/json"
    }


@pytest.mark.parametrize("key", [None, "", "   "])
def test_a_missing_key_is_an_auth_error(key: str | None) -> None:
    with pytest.raises(ProviderAuthError, match="No API key"):
        dialects.build_headers(get_provider("openai"), key)


def test_an_unknown_auth_scheme_never_goes_out_unauthenticated() -> None:
    entry = _entry("openai", auth={"scheme": "mtls"})
    with pytest.raises(ProviderError, match="mtls"):
        dialects.build_headers(entry, "k")


# --- request bodies ---------------------------------------------------------


def test_anthropic_body_has_a_top_level_system_and_no_rejected_params() -> (
    None
):
    body = dialects.build_payload(
        get_provider("anthropic"), _request(temperature=0.5)
    )
    marker = {"cache_control": {"type": "ephemeral"}}
    assert body == {
        "model": "the-model",
        "max_tokens": 321,
        "system": [{"type": "text", "text": "SYS", **marker}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "USER"}]}
        ],
        "stream": False,
    }


def test_anthropic_caches_the_system_and_the_stable_context_only() -> None:
    body = dialects.build_payload(
        get_provider("anthropic"), _request(context="DOC")
    )
    marker = {"cache_control": {"type": "ephemeral"}}
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "DOC", **marker},
        {"type": "text", "text": "USER"},
    ]


def test_a_catalog_without_prompt_cache_sends_no_marker() -> None:
    entry = {
        k: v
        for k, v in get_provider("anthropic").items()
        if k != "prompt_cache"
    }
    body = dialects.build_payload(entry, _request(context="DOC"))
    assert body["system"] == "SYS"
    assert body["messages"] == [{"role": "user", "content": "DOC\n\nUSER"}]
    plain = dialects.build_payload(entry, _request())
    assert plain["messages"] == [{"role": "user", "content": "USER"}]


@pytest.mark.parametrize("provider", ["openai", "google", "ollama"])
def test_other_dialects_join_the_context_before_the_request(
    provider: str,
) -> None:
    body = dialects.build_payload(
        get_provider(provider), _request(context="DOC")
    )
    assert "DOC\\n\\nUSER" in str(body)


def test_openai_body_has_a_system_message_and_a_top_level_temperature() -> (
    None
):
    body = dialects.build_payload(
        get_provider("openai"), _request(temperature=0.2)
    )
    assert body["messages"] == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "USER"},
    ]
    assert body["temperature"] == 0.2
    assert "temperature" not in dialects.build_payload(
        get_provider("openai"), _request()
    )


def test_gemini_body_nests_system_budget_and_temperature() -> None:
    body = dialects.build_payload(
        get_provider("google"), _request(temperature=0.9)
    )
    assert body == {
        "system_instruction": {"parts": [{"text": "SYS"}]},
        "contents": [{"role": "user", "parts": [{"text": "USER"}]}],
        "generationConfig": {"maxOutputTokens": 321, "temperature": 0.9},
    }
    cold = dialects.build_payload(get_provider("google"), _request())
    assert cold["generationConfig"] == {"maxOutputTokens": 321}


def test_ollama_body_nests_budget_and_temperature() -> None:
    body = dialects.build_payload(
        get_provider("ollama"), _request(temperature=0.1)
    )
    assert body["options"] == {"num_predict": 321, "temperature": 0.1}
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert "max_tokens" not in body


def test_extra_parameters_are_merged_then_stripped() -> None:
    merged = dialects.build_payload(
        get_provider("openai"), _request(), {"top_p": 0.3}
    )
    assert merged["top_p"] == 0.3
    stripped = dialects.build_payload(
        get_provider("anthropic"), _request(), {"top_k": 4, "x": 1}
    )
    assert "top_k" not in stripped
    assert stripped["x"] == 1


def test_strip_rejected_params_leaves_the_input_untouched() -> None:
    payload = {"temperature": 1, "keep": 2}
    out = dialects.strip_rejected_params(get_provider("anthropic"), payload)
    assert out == {"keep": 2}
    assert payload == {"temperature": 1, "keep": 2}


def test_an_unknown_dialect_is_refused_everywhere() -> None:
    entry = _entry("openai", dialect="carrier_pigeon")
    with pytest.raises(ProviderError, match="carrier_pigeon"):
        dialects.build_payload(entry, _request())
    with pytest.raises(ProviderError, match="carrier_pigeon"):
        dialects.parse_response(entry, _request(), {})
    with pytest.raises(ProviderError, match="carrier_pigeon"):
        dialects.parse_models(entry, {})


@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_a_role_dialect_refuses_a_field_it_cannot_express(
    provider: str,
) -> None:
    entry = _entry(provider, system_field="system")
    with pytest.raises(ProviderError, match="message_role"):
        dialects.build_payload(entry, _request())


# --- responses --------------------------------------------------------------


def test_anthropic_text_blocks_are_joined_and_others_skipped() -> None:
    data = {
        "model": "claude-x",
        "stop_reason": "end_turn",
        "content": [
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "Hello "},
            "stray",
            {"type": "text", "text": "world"},
            {"type": "text", "text": 5},
        ],
        "usage": {"input_tokens": 3, "output_tokens": 4.0},
    }
    reply = dialects.parse_response(
        get_provider("anthropic"), _request(), data
    )
    assert reply.text == "Hello world"
    assert reply.model == "claude-x"
    assert (reply.tokens_in, reply.tokens_out) == (3, 4)
    assert reply.stop_reason == "end_turn"
    assert reply.raw is data


def test_anthropic_refusal_wins_over_partial_content() -> None:
    data = {
        "stop_reason": "refusal",
        "stop_details": {"category": "cyber"},
        "content": [{"type": "text", "text": "partial"}],
    }
    with pytest.raises(ProviderRefusalError) as caught:
        dialects.parse_response(get_provider("anthropic"), _request(), data)
    assert caught.value.category == "cyber"
    assert caught.value.stop_reason == "refusal"
    assert caught.value.model == "the-model"
    bare = {"stop_reason": "refusal"}
    with pytest.raises(ProviderRefusalError) as no_category:
        dialects.parse_response(get_provider("anthropic"), _request(), bare)
    assert no_category.value.category is None


@pytest.mark.parametrize(
    "data",
    [{}, {"content": "text"}, {"content": [{"type": "thinking"}]}],
)
def test_anthropic_without_usable_text_is_an_error(
    data: dict[str, Any],
) -> None:
    with pytest.raises(ProviderError):
        dialects.parse_response(get_provider("anthropic"), _request(), data)


def test_an_empty_answer_names_its_stop_reason() -> None:
    data = {
        "stop_reason": "max_tokens",
        "content": [{"type": "text", "text": " "}],
    }
    with pytest.raises(ProviderError, match="max_tokens"):
        dialects.parse_response(get_provider("anthropic"), _request(), data)


def test_openai_reply_is_read_with_usage() -> None:
    data = {
        "model": "gpt-x",
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": True},
    }
    reply = dialects.parse_response(get_provider("openai"), _request(), data)
    assert reply.text == "hi"
    assert reply.model == "gpt-x"
    assert (reply.tokens_in, reply.tokens_out) == (1, None)
    assert reply.stop_reason == "stop"


def test_openai_reply_without_model_or_finish_reason_keeps_the_request() -> (
    None
):
    data = {"choices": [{"message": {"content": "hi"}}]}
    reply = dialects.parse_response(get_provider("openai"), _request(), data)
    assert (reply.model, reply.stop_reason) == ("the-model", None)
    assert (reply.tokens_in, reply.tokens_out) == (None, None)


def test_openai_refusal_is_not_an_answer() -> None:
    data = {
        "choices": [
            {
                "message": {"refusal": "no", "content": "x"},
                "finish_reason": "x",
            }
        ]
    }
    with pytest.raises(ProviderRefusalError) as caught:
        dialects.parse_response(get_provider("openai"), _request(), data)
    assert (caught.value.category, caught.value.stop_reason) == ("no", "x")
    bare = {"choices": [{"message": {"refusal": "no"}}]}
    with pytest.raises(ProviderRefusalError) as no_reason:
        dialects.parse_response(get_provider("openai"), _request(), bare)
    assert no_reason.value.stop_reason is None


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"choices": []},
        {"choices": "x"},
        {
            "choices": [
                {"message": {"content": None}, "finish_reason": "length"}
            ]
        },
        {"choices": [{"message": {}}]},
    ],
)
def test_openai_without_text_is_an_error(data: dict[str, Any]) -> None:
    with pytest.raises(ProviderError):
        dialects.parse_response(get_provider("openai"), _request(), data)


def test_gemini_parts_are_joined() -> None:
    data = {
        "candidates": [
            {
                "content": {"parts": [{"text": "a"}, {"text": "b"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3},
    }
    reply = dialects.parse_response(get_provider("google"), _request(), data)
    assert (reply.text, reply.stop_reason) == ("ab", "STOP")
    assert (reply.tokens_in, reply.tokens_out) == (2, 3)
    assert reply.model == "the-model"


def test_gemini_block_reason_is_a_refusal() -> None:
    data = {"promptFeedback": {"blockReason": "SAFETY"}}
    with pytest.raises(ProviderRefusalError) as caught:
        dialects.parse_response(get_provider("google"), _request(), data)
    assert caught.value.category == "SAFETY"


@pytest.mark.parametrize(
    "data",
    [{}, {"candidates": []}, {"candidates": [{"content": {}}]}],
)
def test_gemini_without_text_is_an_error(data: dict[str, Any]) -> None:
    with pytest.raises(ProviderError):
        dialects.parse_response(get_provider("google"), _request(), data)


def test_gemini_empty_answer_without_a_finish_reason() -> None:
    data = {"candidates": [{"content": {"parts": []}}]}
    with pytest.raises(ProviderError, match="stop_reason=None"):
        dialects.parse_response(get_provider("google"), _request(), data)


def test_ollama_reply_is_read_with_counts() -> None:
    data = {
        "model": "llama",
        "message": {"content": "hola"},
        "done_reason": "stop",
        "prompt_eval_count": 5,
        "eval_count": 6,
    }
    reply = dialects.parse_response(get_provider("ollama"), _request(), data)
    assert reply.text == "hola"
    assert (reply.tokens_in, reply.tokens_out) == (5, 6)
    assert reply.stop_reason == "stop"
    bare = dialects.parse_response(
        get_provider("ollama"), _request(), {"message": {"content": "x"}}
    )
    assert (bare.model, bare.stop_reason) == ("the-model", None)


@pytest.mark.parametrize(
    "data",
    [{}, {"message": "text"}, {"message": {"content": None}}],
)
def test_ollama_without_text_is_an_error(data: dict[str, Any]) -> None:
    with pytest.raises(ProviderError):
        dialects.parse_response(get_provider("ollama"), _request(), data)


def test_ollama_empty_answer_names_the_done_reason() -> None:
    data = {"message": {"content": ""}, "done_reason": "load"}
    with pytest.raises(ProviderError, match="load"):
        dialects.parse_response(get_provider("ollama"), _request(), data)


# --- rosters ----------------------------------------------------------------


def test_the_openai_family_roster_is_read_from_data_ids() -> None:
    data = {"data": [{"id": "a"}, {"id": ""}, {"id": 3}, "x", {"id": "b"}]}
    assert dialects.parse_models(get_provider("openai"), data) == ["a", "b"]


def test_the_gemini_and_ollama_rosters_are_read_from_model_names() -> None:
    data = {"models": [{"name": "models/g1"}, {"name": "g2"}]}
    assert dialects.parse_models(get_provider("google"), data) == ["g1", "g2"]
    assert dialects.parse_models(get_provider("ollama"), data) == ["g1", "g2"]
    assert dialects.parse_models(get_provider("ollama"), {"models": []}) == []


@pytest.mark.parametrize(
    ("provider", "word"),
    [("openai", "data"), ("ollama", "models"), ("google", "models")],
)
def test_a_body_without_a_roster_is_an_error(provider: str, word: str) -> None:
    with pytest.raises(ProviderError, match=f"without a {word} list"):
        dialects.parse_models(get_provider(provider), {"other": []})


def test_the_catalog_ids_are_stable_dialect_names() -> None:
    assert {
        "anthropic_messages",
        "openai_chat",
        "gemini_generate",
        "ollama_chat",
    } == dialects.DIALECTS


def _answer_for(provider: str, usage: dict[str, Any]) -> dict[str, Any]:
    if provider == "anthropic":
        return {"content": [{"type": "text", "text": "x"}], "usage": usage}
    if provider == "openai":
        return {
            "choices": [
                {"message": {"content": "x"}, "finish_reason": "stop"}
            ],
            "usage": usage,
        }
    if provider == "google":
        return {
            "candidates": [
                {"content": {"parts": [{"text": "x"}]}, "finishReason": "STOP"}
            ],
            "usageMetadata": usage,
        }
    return {"message": {"content": "x"}, **usage}


def test_anthropic_reports_cache_reads_and_writes() -> None:
    data = _answer_for(
        "anthropic",
        {
            "input_tokens": 9,
            "cache_read_input_tokens": 1200,
            "cache_creation_input_tokens": 0,
        },
    )
    reply = dialects.parse_response(
        get_provider("anthropic"), _request(), data
    )
    assert (reply.cache_read_tokens, reply.cache_write_tokens) == (1200, 0)


def test_openai_reports_cached_prompt_tokens_and_no_writes() -> None:
    data = _answer_for(
        "openai", {"prompt_tokens_details": {"cached_tokens": 640}}
    )
    reply = dialects.parse_response(get_provider("openai"), _request(), data)
    assert (reply.cache_read_tokens, reply.cache_write_tokens) == (640, None)


def test_gemini_reports_cached_content_tokens() -> None:
    data = _answer_for("google", {"cachedContentTokenCount": 77})
    reply = dialects.parse_response(get_provider("google"), _request(), data)
    assert (reply.cache_read_tokens, reply.cache_write_tokens) == (77, None)


@pytest.mark.parametrize(
    "provider", ["anthropic", "openai", "google", "ollama"]
)
def test_an_unreported_cache_is_none_never_zero(provider: str) -> None:
    reply = dialects.parse_response(
        get_provider(provider), _request(), _answer_for(provider, {})
    )
    assert (reply.cache_read_tokens, reply.cache_write_tokens) == (
        None,
        None,
    )
