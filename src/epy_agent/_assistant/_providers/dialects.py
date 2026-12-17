"""One request builder and one response parser per wire dialect.

Four dialects cover six providers: OpenRouter and llama.cpp both speak
``openai_chat``, so they need no adapter of their own. Which dialect a
provider speaks, where its system prompt goes, what its endpoint is and
which parameters it rejects are all read from the catalog entry. No URL,
header name or model id is written in this module -- a roster refresh or
a new provider is a data edit, not a release.

Three response shapes here are the ones that bite:

* Anthropic answers with a *list of content blocks*. Reading
  ``content[0].text`` unconditionally breaks the moment a thinking or
  tool-use block leads, which it routinely does. Only blocks whose
  ``type`` is ``text`` are read, and they are joined.
* ``stop_reason`` is checked *before* the content. A refusal may carry
  an empty or partial body, and handing that back as a normal answer
  is exactly the silent corruption the batch runner cannot detect
  downstream.
* An answer with no text at all is an error, not an empty string. The
  documented failure mode is a reasoning model spending its whole
  output budget on the trace and returning nothing; a caller that gets
  ``""`` back writes an empty report and calls the run a success.

``system_field`` is read by every dialect, including the two that have
nowhere to put it. ``openai_chat`` and ``ollama_chat`` carry the system
prompt as the first message with ``role="system"``, which the catalog
states with the ``message_role`` sentinel; those builders reject any
other value rather than ignore it, because an entry renaming the field
is asking for something the wire format cannot express, and answering
it by sending ``role="system"`` anyway is a request silently discarded.

``rejected_params`` is the other load-bearing catalog field. Anthropic
removed ``temperature``, ``top_p``, ``top_k`` and ``budget_tokens`` on
the current models, and a request carrying any of them is answered with
400. The stripping is driven by the catalog for every provider, so the
day another vendor retires a parameter the fix is one line of data.
"""

from __future__ import annotations

from typing import Any, cast

from epy_agent._core._loaders._loader import require

from . import _images, _tooling
from .base import ChatRequest, ChatResponse
from .errors import ProviderAuthError, ProviderError, ProviderRefusalError

ANTHROPIC_MESSAGES = "anthropic_messages"
OPENAI_CHAT = "openai_chat"
GEMINI_GENERATE = "gemini_generate"
OLLAMA_CHAT = "ollama_chat"

DIALECTS = frozenset(
    {ANTHROPIC_MESSAGES, OPENAI_CHAT, GEMINI_GENERATE, OLLAMA_CHAT}
)
"""Every wire dialect this package knows how to speak."""

_NO_AUTH_SCHEME = "none"

MESSAGE_ROLE = "message_role"
"""``system_field`` sentinel: the prompt is a message role, not a field.

The OpenAI and Ollama wire formats have no top-level system field, so
the catalog names this sentinel instead of a field that does not exist.
"""

_SYSTEM_ROLE = "system"

_MODEL_PLACEHOLDER = "{model}"

_ANTHROPIC_REFUSAL = "refusal"


def _as_dict(value: Any) -> dict[str, Any]:
    """View one decoded JSON value as an object, or as an empty one.

    ``json.loads`` types every nested value as ``Any``, and narrowing
    one with ``isinstance`` leaves a ``dict`` of unknown key and value
    types behind -- a shapeless value that then spreads through every
    expression it touches. A decoded JSON object always has string
    keys, so the cast states a fact rather than papering over a doubt.

    Args:
        value: A decoded JSON value.

    Returns:
        The object, or an empty one when ``value`` is not an object. An
        empty mapping is the right reading here: a caller looking up a
        field of an absent block wants "not present", and the callers
        that must *fail* on an absent block check for it first.
    """
    if isinstance(value, dict):
        return cast("dict[str, Any]", value)
    return {}


def _as_list(value: Any) -> list[Any]:
    """View one decoded JSON value as an array, or as an empty one.

    Args:
        value: A decoded JSON value.

    Returns:
        The array, or an empty one when ``value`` is not an array.
    """
    if isinstance(value, list):
        return cast("list[Any]", value)
    return []


def _texts(items: list[Any], key: str) -> list[str]:
    """Collect the string values stored under ``key`` in each item.

    Args:
        items: Decoded JSON objects -- Anthropic content blocks, Gemini
            parts. A non-object item contributes nothing.
        key: The field holding the text.

    Returns:
        Every string found, in order.
    """
    found: list[str] = []
    for item in items:
        text = _as_dict(item).get(key)
        if isinstance(text, str):
            found.append(text)
    return found


def _ident(entry: dict[str, Any]) -> tuple[str, str]:
    """Return the entry's catalog id and its human-readable title.

    ``provider_id`` is injected by ``registry.get_provider``: the
    catalog stores each entry under its id rather than inside it, and
    the typed errors carry the id, not the title, so that a caller can
    branch on which provider failed.

    Args:
        entry: A provider catalog entry.

    Returns:
        The catalog id and the title.
    """
    return (
        str(require(entry, "provider_id")),
        str(require(entry, "title")),
    )


def _dialect(entry: dict[str, Any]) -> str:
    """Return the entry's dialect, rejecting one this module cannot speak.

    Args:
        entry: A provider catalog entry.

    Returns:
        The dialect id.

    Raises:
        ProviderError: If the catalog names a dialect with no adapter.
    """
    dialect = str(require(entry, "dialect"))
    if dialect not in DIALECTS:
        raise ProviderError(
            f"The catalog declares dialect {dialect!r}, which no adapter "
            f"implements. Known dialects: {sorted(DIALECTS)}.",
            provider=_ident(entry)[0],
        )
    return dialect


def _require_message_role(entry: dict[str, Any]) -> None:
    """Check that this entry asks for a role-borne system prompt.

    Args:
        entry: A provider catalog entry.

    Raises:
        ProviderError: If ``system_field`` names anything but
            :data:`MESSAGE_ROLE`. Raised rather than ignored: the
            dialect has no top-level field to honour the name with, and
            sending ``role="system"`` regardless would drop a stated
            requirement on the floor.
    """
    field = str(require(entry, "system_field"))
    if field == MESSAGE_ROLE:
        return
    pid, title = _ident(entry)
    raise ProviderError(
        f"{title} declares system_field={field!r}, but its dialect "
        f"carries the system prompt as the first message with "
        f"role={_SYSTEM_ROLE!r} and has no top-level field of that "
        f"name to put it in. Set system_field to {MESSAGE_ROLE!r}.",
        provider=pid,
    )


def build_url(entry: dict[str, Any], request: ChatRequest) -> str:
    """Assemble the completion URL for one request.

    The model id is substituted into ``chat_path`` wherever the catalog
    puts a ``{model}`` placeholder. Gemini is the dialect that needs it,
    but the substitution is generic so that "the model goes in the path"
    stays a property of the catalog rather than of an ``if`` in Python.

    Args:
        entry: A provider catalog entry.
        request: The completion request.

    Returns:
        The absolute URL to POST to.
    """
    base = str(require(entry, "base_url")).rstrip("/")
    path = str(require(entry, "chat_path"))
    return f"{base}{path.replace(_MODEL_PLACEHOLDER, request.model)}"


def build_models_url(entry: dict[str, Any]) -> str:
    """Assemble the roster-refresh URL for one provider.

    Args:
        entry: A provider catalog entry.

    Returns:
        The absolute URL of the provider's models endpoint.
    """
    base = str(require(entry, "base_url")).rstrip("/")
    return f"{base}{require(entry, 'models_endpoint')}"


def build_headers(
    entry: dict[str, Any], api_key: str | None
) -> dict[str, str]:
    """Assemble the request headers, including authentication.

    The header name and its prefix come from the catalog's ``auth``
    block, so Anthropic's ``x-api-key`` and OpenAI's
    ``Authorization: Bearer`` differ by data alone. ``extra_headers``
    carries whatever else a provider asks for -- the Anthropic API
    version, OpenRouter's attribution pair.

    Args:
        entry: A provider catalog entry.
        api_key: The resolved credential, or ``None``.

    Returns:
        The headers to send.

    Raises:
        ProviderAuthError: If the provider needs a key and none was
            resolved.
        ProviderError: If the catalog declares an auth scheme this
            module does not implement, rather than quietly sending the
            request unauthenticated.
    """
    pid, title = _ident(entry)
    headers: dict[str, str] = {"content-type": "application/json"}
    for name, value in dict(require(entry, "extra_headers")).items():
        headers[str(name)] = str(value)
    scheme = str(require(entry, "auth", "scheme"))
    if scheme == _NO_AUTH_SCHEME:
        return headers
    if scheme not in ("header", "bearer"):
        raise ProviderError(
            f"The catalog declares auth scheme {scheme!r} for {title}, "
            f"which no adapter implements. Sending the request without "
            f"credentials would leak the input document to an "
            f"unauthenticated endpoint.",
            provider=pid,
        )
    if api_key is None or not api_key.strip():
        raise ProviderAuthError(
            f"No API key is available for {title}. Set the environment "
            f"variable named by the catalog entry, or store a key for "
            f"this provider.",
            provider=pid,
        )
    header = str(require(entry, "auth", "header"))
    prefix = str(require(entry, "auth", "prefix"))
    headers[header] = f"{prefix}{api_key}"
    return headers


def strip_rejected_params(
    entry: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    """Drop every parameter this provider answers 400 for.

    Args:
        entry: A provider catalog entry.
        payload: The assembled request body.

    Returns:
        A new body carrying none of the entry's ``rejected_params``.
    """
    rejected = {str(name) for name in require(entry, "rejected_params")}
    return {
        key: value for key, value in payload.items() if key not in rejected
    }


def build_payload(
    entry: dict[str, Any],
    request: ChatRequest,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the request body for the entry's dialect.

    Args:
        entry: A provider catalog entry.
        request: The completion request.
        extra: Caller-supplied sampling parameters merged into the body
            before stripping. They are merged rather than trusted: a
            caller that passes ``temperature`` to a provider which
            rejects it gets a working request, not a 400.

    Returns:
        The body to send, with the entry's rejected parameters removed.
    """
    dialect = _dialect(entry)
    _images.require_image_input(entry, request)
    if dialect == ANTHROPIC_MESSAGES:
        payload = _build_anthropic(entry, request)
    elif dialect == GEMINI_GENERATE:
        payload = _build_gemini(entry, request)
    elif dialect == OLLAMA_CHAT:
        payload = _build_ollama(entry, request)
    else:
        payload = _build_openai(entry, request)
    if request.temperature is not None and dialect in {
        ANTHROPIC_MESSAGES,
        OPENAI_CHAT,
    }:
        # The flat dialects take it at the top level; the nested ones
        # already had it placed inside their own options object by
        # their builder.
        payload["temperature"] = request.temperature
    if extra:
        payload.update(extra)
    return strip_rejected_params(entry, payload)


def parse_response(
    entry: dict[str, Any], request: ChatRequest, data: dict[str, Any]
) -> ChatResponse:
    """Read one decoded response through the entry's dialect parser.

    Args:
        entry: A provider catalog entry.
        request: The request that produced it, for the fallback model
            id when a provider does not echo one.
        data: The decoded response body.

    Returns:
        The parsed completion.

    Raises:
        ProviderRefusalError: If the model declined to answer.
        ProviderError: If the body carries no usable text.
    """
    dialect = _dialect(entry)
    if dialect == ANTHROPIC_MESSAGES:
        return _parse_anthropic(entry, request, data)
    if dialect == GEMINI_GENERATE:
        return _parse_gemini(entry, request, data)
    if dialect == OLLAMA_CHAT:
        return _parse_ollama(entry, request, data)
    return _parse_openai(entry, request, data)


def parse_models(entry: dict[str, Any], data: dict[str, Any]) -> list[str]:
    """Read a roster-refresh response through the entry's dialect.

    Args:
        entry: A provider catalog entry.
        data: The decoded response body.

    Returns:
        The model ids the provider reports, in the order given.

    Raises:
        ProviderError: If the body carries no recognisable roster. An
            empty roster from a local server is legitimate and is
            returned as an empty list; a body with neither key is not.
    """
    dialect = _dialect(entry)
    pid, title = _ident(entry)
    if dialect in (GEMINI_GENERATE, OLLAMA_CHAT):
        rows = data.get("models")
        key = "name"
    else:
        rows = data.get("data")
        key = "id"
    if not isinstance(rows, list):
        raise ProviderError(
            f"{title} answered the roster endpoint without a "
            f"{'models' if key == 'name' else 'data'} list.",
            provider=pid,
        )
    return [
        name.removeprefix("models/")
        for name in _texts(_as_list(rows), key)
        if name
    ]


def _text_or_raise(
    text: str,
    *,
    provider_id: str,
    title: str,
    model: str,
    stop_reason: str | None,
) -> str:
    """Return non-empty answer text, or raise saying why it is empty.

    Args:
        text: The assembled answer.
        provider_id: Catalog id of the provider, for the error.
        title: Provider title, for the message.
        model: Model id, for the error.
        stop_reason: The provider's stop reason, which usually names
            the cause -- ``max_tokens`` on a starved reasoning budget.

    Returns:
        The text, unchanged.

    Raises:
        ProviderError: If the text is empty. An empty answer is a
            failed job: returning ``""`` writes an empty report and
            records the run as a success.
    """
    if text.strip():
        return text
    raise ProviderError(
        f"{title} returned no answer text (stop_reason={stop_reason!r}). "
        f"An empty completion is a failed job, not an empty answer; on a "
        f"reasoning model this usually means max_tokens was spent on the "
        f"reasoning trace.",
        provider=provider_id,
        model=model,
    )


def _as_int(value: Any) -> int | None:
    """Coerce a reported token count, keeping "not reported" distinct.

    Args:
        value: The raw field from a usage block.

    Returns:
        The count, or ``None`` when the provider reported none. ``None``
        is not zero: a zero written into the run log claims the provider
        counted nothing.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _build_anthropic(
    entry: dict[str, Any], request: ChatRequest
) -> dict[str, Any]:
    """Build a ``/v1/messages`` body.

    The system prompt is a top-level field, named by the entry's
    ``system_field``, not a message with ``role="system"``.

    Args:
        entry: A provider catalog entry.
        request: The completion request.

    Returns:
        The request body, before rejected parameters are stripped.
    """
    marker = _as_dict(entry.get("prompt_cache"))
    system: Any = request.system
    content: Any = _user_text(request)
    if marker:
        # Declared in the catalog: the stable prefix (system, then the
        # document) carries a cache breakpoint, the changing tail none.
        system = [{"type": "text", "text": request.system, **_cache(marker)}]
        content = [{"type": "text", "text": request.user}]
        if request.context:
            content.insert(
                0,
                {"type": "text", "text": request.context, **_cache(marker)},
            )
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    if request.messages:
        messages = _tooling.anthropic_messages(request.messages)
    messages = _images.attach_anthropic(messages, request.images, entry)
    body: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        str(require(entry, "system_field")): system,
        "messages": messages,
        "stream": request.stream,
    }
    if request.tools or request.web_search:
        body["tools"] = _tooling.anthropic_tools(request, entry)
    return body


def _cache(marker: dict[str, Any]) -> dict[str, Any]:
    """Return the ``cache_control`` member a catalog entry declares."""
    return {"cache_control": dict(marker)}


def _user_text(request: ChatRequest) -> str:
    """Join the stable context and the changing request into one turn."""
    if not request.context:
        return request.user
    return f"{request.context}\n\n{request.user}"


def _parse_anthropic(
    entry: dict[str, Any], request: ChatRequest, data: dict[str, Any]
) -> ChatResponse:
    """Read a ``/v1/messages`` response.

    Args:
        entry: A provider catalog entry.
        request: The request that produced it.
        data: The decoded response body.

    Returns:
        The parsed completion.

    Raises:
        ProviderRefusalError: If ``stop_reason`` is ``refusal``. Checked
            before the content is touched, because a refusal may carry
            partial text that must not be returned as an answer.
        ProviderError: If the body carries no text block.
    """
    pid, title = _ident(entry)
    model = str(data.get("model") or request.model)
    stop_reason = data.get("stop_reason")
    if stop_reason == _ANTHROPIC_REFUSAL:
        raw_category = _as_dict(data.get("stop_details")).get("category")
        category = None if raw_category is None else str(raw_category)
        raise ProviderRefusalError(
            f"{title} declined the request "
            f"(category={category!r}). Any content in the response is "
            f"partial and must not be used as an answer.",
            provider=pid,
            model=model,
            category=category,
            stop_reason=str(stop_reason),
        )
    blocks = data.get("content")
    if not isinstance(blocks, list):
        raise ProviderError(
            f"{title} answered without a content block list.",
            provider=pid,
            model=model,
        )
    parts = _texts(
        [
            block
            for block in _as_list(blocks)
            if _as_dict(block).get("type") == "text"
        ],
        "text",
    )
    usage = _as_dict(data.get("usage"))
    calls = _tooling.read_anthropic_calls(_as_list(blocks))
    return ChatResponse(
        text="".join(parts)
        if calls
        else _text_or_raise(
            "".join(parts),
            provider_id=pid,
            title=title,
            model=model,
            stop_reason=None if stop_reason is None else str(stop_reason),
        ),
        calls=calls,
        model=model,
        tokens_in=_as_int(usage.get("input_tokens")),
        tokens_out=_as_int(usage.get("output_tokens")),
        cache_read_tokens=_as_int(usage.get("cache_read_input_tokens")),
        cache_write_tokens=_as_int(usage.get("cache_creation_input_tokens")),
        stop_reason=None if stop_reason is None else str(stop_reason),
        raw=data,
    )


def _with_temperature(
    options: dict[str, Any], request: ChatRequest
) -> dict[str, Any]:
    """Add ``temperature`` to a nested options mapping when one is set.

    Gemini and Ollama carry sampling parameters inside their own
    sub-object, so a flat merge would be accepted and ignored -- the
    request would look configured and behave as if it were not.

    Args:
        options: The dialect's sampling sub-object.
        request: The completion request.

    Returns:
        The same mapping, plus ``temperature`` when the caller set one.
    """
    if request.temperature is None:
        return options
    return {**options, "temperature": request.temperature}


def _with_seed(
    options: dict[str, Any], request: ChatRequest
) -> dict[str, Any]:
    """Add ``seed`` to a nested options mapping when one is set."""
    if request.seed is None:
        return options
    return {**options, "seed": request.seed}


def _build_openai(
    entry: dict[str, Any], request: ChatRequest
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat-completions body.

    Args:
        entry: A provider catalog entry.
        request: The completion request.

    Returns:
        The request body, before rejected parameters are stripped.

    Raises:
        ProviderError: If the entry's ``system_field`` is not the
            :data:`MESSAGE_ROLE` sentinel.
    """
    _require_message_role(entry)
    turns: list[dict[str, Any]] = [
        {"role": "user", "content": _user_text(request)}
    ]
    if request.messages:
        turns = _tooling.openai_messages(request.messages)
    turns = _images.attach_openai(turns, request.images, entry)
    body: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": [{"role": _SYSTEM_ROLE, "content": request.system}]
        + turns,
        "stream": request.stream,
    }
    if request.tools:
        body["tools"] = _tooling.openai_tools(request)
    if request.seed is not None:
        body["seed"] = request.seed
    if request.schema is not None and (
        _tooling.constrained_output(entry) == "response_format"
    ):
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "action", "schema": request.schema},
        }
    return body


def _parse_openai(
    entry: dict[str, Any], request: ChatRequest, data: dict[str, Any]
) -> ChatResponse:
    """Read an OpenAI-compatible chat-completions response.

    Args:
        entry: A provider catalog entry.
        request: The request that produced it.
        data: The decoded response body.

    Returns:
        The parsed completion.

    Raises:
        ProviderRefusalError: If the message carries a ``refusal``.
        ProviderError: If the body carries no choice or no text.
    """
    pid, title = _ident(entry)
    model = str(data.get("model") or request.model)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError(
            f"{title} answered with no choices.",
            provider=pid,
            model=model,
        )
    first = _as_dict(_as_list(choices)[0])
    message = _as_dict(first.get("message"))
    finish_reason = first.get("finish_reason")
    refusal = message.get("refusal")
    if refusal:
        raise ProviderRefusalError(
            f"{title} declined the request. Any content in the response "
            f"is partial and must not be used as an answer.",
            provider=pid,
            model=model,
            category=str(refusal),
            stop_reason=(
                None if finish_reason is None else str(finish_reason)
            ),
        )
    usage = _as_dict(data.get("usage"))
    content = message.get("content")
    calls = _tooling.read_openai_calls(message, entry)
    return ChatResponse(
        text=("" if content is None else str(content))
        if calls
        else _text_or_raise(
            "" if content is None else str(content),
            provider_id=pid,
            title=title,
            model=model,
            stop_reason=(
                None if finish_reason is None else str(finish_reason)
            ),
        ),
        calls=calls,
        model=model,
        tokens_in=_as_int(usage.get("prompt_tokens")),
        tokens_out=_as_int(usage.get("completion_tokens")),
        cache_read_tokens=_as_int(
            _as_dict(usage.get("prompt_tokens_details")).get("cached_tokens")
        ),
        stop_reason=None if finish_reason is None else str(finish_reason),
        raw=data,
    )


def _build_gemini(
    entry: dict[str, Any], request: ChatRequest
) -> dict[str, Any]:
    """Build a ``generateContent`` body.

    The model id is absent from the body on purpose: Gemini carries it
    in the URL path, which :func:`build_url` fills from the catalog's
    ``{model}`` placeholder.

    Args:
        entry: A provider catalog entry.
        request: The completion request.

    Returns:
        The request body, before rejected parameters are stripped.
    """
    contents = (
        _tooling.gemini_contents(request.messages)
        if request.messages
        else [{"role": "user", "parts": [{"text": _user_text(request)}]}]
    )
    return {
        str(require(entry, "system_field")): {
            "parts": [{"text": request.system}]
        },
        "contents": _images.attach_gemini(contents, request.images, entry),
        "generationConfig": _with_seed(
            _with_temperature(
                {"maxOutputTokens": request.max_tokens}, request
            ),
            request,
        ),
    }


def _parse_gemini(
    entry: dict[str, Any], request: ChatRequest, data: dict[str, Any]
) -> ChatResponse:
    """Read a ``generateContent`` response.

    Args:
        entry: A provider catalog entry.
        request: The request that produced it.
        data: The decoded response body.

    Returns:
        The parsed completion.

    Raises:
        ProviderRefusalError: If the prompt was blocked. Gemini reports this
            as ``promptFeedback.blockReason`` with no candidate at all,
            which is the same failure as an Anthropic refusal.
        ProviderError: If the body carries no candidate or no text.
    """
    pid, title = _ident(entry)
    model = str(request.model)
    block_reason = _as_dict(data.get("promptFeedback")).get("blockReason")
    if block_reason:
        category = str(block_reason)
        raise ProviderRefusalError(
            f"{title} blocked the request (blockReason={category!r}). "
            f"Any content in the response is partial and must not be "
            f"used as an answer.",
            provider=pid,
            model=model,
            category=category,
            stop_reason=category,
        )
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ProviderError(
            f"{title} answered with no candidates.",
            provider=pid,
            model=model,
        )
    first = _as_dict(_as_list(candidates)[0])
    finish_reason = first.get("finishReason")
    content = _as_dict(first.get("content"))
    parts = _texts(_as_list(content.get("parts")), "text")
    usage = _as_dict(data.get("usageMetadata"))
    return ChatResponse(
        text=_text_or_raise(
            "".join(parts),
            provider_id=pid,
            title=title,
            model=model,
            stop_reason=(
                None if finish_reason is None else str(finish_reason)
            ),
        ),
        model=model,
        tokens_in=_as_int(usage.get("promptTokenCount")),
        tokens_out=_as_int(usage.get("candidatesTokenCount")),
        cache_read_tokens=_as_int(usage.get("cachedContentTokenCount")),
        stop_reason=None if finish_reason is None else str(finish_reason),
        raw=data,
    )


def _build_ollama(
    entry: dict[str, Any], request: ChatRequest
) -> dict[str, Any]:
    """Build an ``/api/chat`` body.

    ``options.num_predict`` carries ``max_tokens``. Ollama's own default
    is unbounded, so leaving it out would silently discard the budget
    the caller asked for -- the one place in this dialect where "just
    send what the API documents" and "do not ignore the request" differ.

    Args:
        entry: A provider catalog entry.
        request: The completion request.

    Returns:
        The request body, before rejected parameters are stripped.

    Raises:
        ProviderError: If the entry's ``system_field`` is not the
            :data:`MESSAGE_ROLE` sentinel.
    """
    _require_message_role(entry)
    turns: list[dict[str, Any]] = [
        {"role": "user", "content": _user_text(request)}
    ]
    if request.messages:
        turns = [*_tooling.plain_turns(request.messages)]
    turns = _images.attach_ollama(turns, request.images, entry)
    body: dict[str, Any] = {
        "model": request.model,
        "messages": [{"role": _SYSTEM_ROLE, "content": request.system}]
        + turns,
        "stream": request.stream,
        "options": _with_seed(
            _with_temperature({"num_predict": request.max_tokens}, request),
            request,
        ),
    }
    if request.schema is not None and (
        _tooling.constrained_output(entry) == "format"
    ):
        body["format"] = request.schema
    return body


def _parse_ollama(
    entry: dict[str, Any], request: ChatRequest, data: dict[str, Any]
) -> ChatResponse:
    """Read an ``/api/chat`` response.

    Args:
        entry: A provider catalog entry.
        request: The request that produced it.
        data: The decoded response body.

    Returns:
        The parsed completion.

    Raises:
        ProviderError: If the body carries no message or no text.
    """
    pid, title = _ident(entry)
    model = str(data.get("model") or request.model)
    raw_message = data.get("message")
    if not isinstance(raw_message, dict):
        raise ProviderError(
            f"{title} answered without a message object.",
            provider=pid,
            model=model,
        )
    message = _as_dict(raw_message)
    done_reason = data.get("done_reason")
    content = message.get("content")
    return ChatResponse(
        text=_text_or_raise(
            "" if content is None else str(content),
            provider_id=pid,
            title=title,
            model=model,
            stop_reason=None if done_reason is None else str(done_reason),
        ),
        model=model,
        tokens_in=_as_int(data.get("prompt_eval_count")),
        tokens_out=_as_int(data.get("eval_count")),
        stop_reason=None if done_reason is None else str(done_reason),
        raw=data,
    )
