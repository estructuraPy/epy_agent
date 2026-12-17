"""Image input on the wire: declared capability and per-dialect blocks.

A provider declares in the catalog whether it accepts images and in which
form, the way it declares ``tool_protocol``::

    "image_input": {"form": "anthropic_source", "media_types": [...]}
    "image_input": null            # no image input: refuse by name

The form must belong to the entry's dialect, and the request's media
types must be among the declared ones. A request that carries images to
a provider without the capability is refused; nothing is dropped and no
other provider is tried.

Wire formats (official documentation, consulted 2026-12-17):

* ``anthropic_source``: content block ``{"type": "image", "source":
  {"type": "base64", "media_type", "data"}}`` (Anthropic vision guide).
* ``openai_data_uri``: content part ``{"type": "image_url", "image_url":
  {"url": "data:<mime>;base64,<data>"}}`` (OpenAI images and vision
  guide; OpenRouter documents the same part).
* ``ollama_base64``: message field ``"images": [<base64>, ...]`` on
  ``/api/chat`` (Ollama API reference).
* ``gemini_inline_data``: part ``{"inline_data": {"mime_type", "data"}}``
  (Gemini API image understanding guide).
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from typing import Any

from .base import ChatRequest, ImageAttachment
from .errors import ProviderRequestError

__all__ = [
    "FORM_BY_DIALECT",
    "attach_anthropic",
    "attach_gemini",
    "attach_ollama",
    "attach_openai",
    "require_image_input",
]

FORM_BY_DIALECT = {
    "anthropic_messages": "anthropic_source",
    "openai_chat": "openai_data_uri",
    "ollama_chat": "ollama_base64",
    "gemini_generate": "gemini_inline_data",
}
"""Image form each dialect speaks; a catalog entry may declare only it."""


def _pid(entry: dict[str, Any]) -> str:
    return str(entry.get("provider_id", "?"))


def require_image_input(entry: dict[str, Any], request: ChatRequest) -> None:
    """Refuse a request whose images the provider cannot take.

    Args:
        entry: A provider catalog entry.
        request: The completion request.

    Raises:
        ProviderRequestError: If the entry omits ``image_input``, declares
            none while the request carries images, declares a form that
            does not belong to its dialect, or the request holds an empty
            image or a media type the entry does not declare.
    """
    if "image_input" not in entry:
        raise ProviderRequestError(
            f"provider {_pid(entry)!r} does not declare image_input "
            f"(use null for no image input) in the providers catalog.",
            provider=_pid(entry),
        )
    if not request.images:
        return
    declared = entry["image_input"]
    if declared is None:
        raise ProviderRequestError(
            f"provider {_pid(entry)!r} does not accept image input; the "
            f"{len(request.images)} attached image(s) were not sent and "
            f"no other provider was tried.",
            provider=_pid(entry),
            model=request.model,
        )
    expected = FORM_BY_DIALECT.get(str(entry.get("dialect")))
    if not isinstance(declared, dict) or declared.get("form") != expected:
        raise ProviderRequestError(
            f"provider {_pid(entry)!r} declares image_input "
            f"{declared!r}, but its dialect {entry.get('dialect')!r} "
            f"takes the form {expected!r}.",
            provider=_pid(entry),
        )
    allowed = [str(item) for item in declared.get("media_types", ())]
    for image in request.images:
        if not image.data:
            raise ProviderRequestError(
                f"an attached {image.media_type!r} image is empty.",
                provider=_pid(entry),
                model=request.model,
            )
        if image.media_type not in allowed:
            raise ProviderRequestError(
                f"provider {_pid(entry)!r} accepts images of "
                f"{allowed}, not {image.media_type!r}.",
                provider=_pid(entry),
                model=request.model,
            )


def _b64(image: ImageAttachment) -> str:
    return base64.b64encode(image.data).decode("ascii")


def _last_user(turns: Sequence[dict[str, Any]], entry: dict[str, Any]) -> None:
    if not turns or turns[-1].get("role") != "user":
        raise ProviderRequestError(
            f"provider {_pid(entry)!r}: images attach to the final user "
            f"turn, but the conversation does not end with one.",
            provider=_pid(entry),
        )


def attach_anthropic(
    turns: list[dict[str, Any]],
    images: Sequence[ImageAttachment],
    entry: dict[str, Any],
) -> list[dict[str, Any]]:
    """Put image blocks before the content of the final user turn."""
    if not images:
        return turns
    _last_user(turns, entry)
    last = turns[-1]
    content = last["content"]
    rest = (
        [{"type": "text", "text": content}]
        if isinstance(content, str)
        else list(content)
    )
    blocks: list[dict[str, Any]] = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image.media_type,
                "data": _b64(image),
            },
        }
        for image in images
    ]
    return [*turns[:-1], {**last, "content": blocks + rest}]


def attach_openai(
    turns: list[dict[str, Any]],
    images: Sequence[ImageAttachment],
    entry: dict[str, Any],
) -> list[dict[str, Any]]:
    """Turn the final user message into text plus ``image_url`` parts."""
    if not images:
        return turns
    _last_user(turns, entry)
    last = turns[-1]
    parts: list[dict[str, Any]] = [{"type": "text", "text": last["content"]}]
    parts.extend(
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:{image.media_type};base64,{_b64(image)}"
            },
        }
        for image in images
    )
    return [*turns[:-1], {**last, "content": parts}]


def attach_ollama(
    turns: list[dict[str, Any]],
    images: Sequence[ImageAttachment],
    entry: dict[str, Any],
) -> list[dict[str, Any]]:
    """Add the ``images`` list (bare base64) to the final user message."""
    if not images:
        return turns
    _last_user(turns, entry)
    last = turns[-1]
    return [*turns[:-1], {**last, "images": [_b64(i) for i in images]}]


def attach_gemini(
    contents: list[dict[str, Any]],
    images: Sequence[ImageAttachment],
    entry: dict[str, Any],
) -> list[dict[str, Any]]:
    """Put ``inline_data`` parts before the parts of the final user turn."""
    if not images:
        return contents
    _last_user(contents, entry)
    last = contents[-1]
    parts: list[dict[str, Any]] = [
        {"inline_data": {"mime_type": i.media_type, "data": _b64(i)}}
        for i in images
    ]
    return [*contents[:-1], {**last, "parts": parts + list(last["parts"])}]
