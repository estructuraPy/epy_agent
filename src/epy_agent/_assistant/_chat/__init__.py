"""The official chat capability exposed to the rest of the suite.

Consumers never import the provider layer themselves. They ask this
module for the configured providers, resolve the model when none was
named, and send one completion request. The provider catalog,
credentials and dialects are bundled in this package.
"""

from __future__ import annotations

import importlib
from typing import Any

from epy_agent._assistant._providers.errors import ProviderError
from epy_agent.epy_suite_connect import preferred_model, preferred_provider

__all__ = [
    "ChatUnavailableError",
    "available",
    "complete",
    "default_model",
    "list_models",
    "list_providers",
    "preferred_model",
    "preferred_provider",
]

DEFAULT_MAX_TOKENS = 1500
"""How long one assistant answer may get, in tokens."""

_REGISTRY = "epy_agent._assistant._providers.registry"
_BASE = "epy_agent._assistant._providers.base"


class ChatUnavailableError(RuntimeError):
    """The provider layer cannot be reached."""


def available() -> bool:
    """Return whether the provider layer can be imported."""
    try:
        importlib.import_module(_REGISTRY)
    except (ImportError, OSError):
        return False
    return True


def _registry() -> Any:
    try:
        return importlib.import_module(_REGISTRY)
    except (ImportError, OSError) as exc:
        raise ChatUnavailableError(
            "epy_agent's provider layer is not available: the assistant "
            "needs its provider catalog and credentials."
        ) from exc


def list_providers() -> list[str]:
    """Return the provider ids configured in epy_draft."""
    return [str(item) for item in _registry().list_providers()]


def list_models(provider: str) -> list[str]:
    """Return the models one provider offers."""
    return [str(item) for item in _registry().fetch_models(provider)]


def default_model(provider: str) -> str:
    """Return the model a provider uses when none is named, or ''.

    The provider's declared ``default_model`` wins, so a model that must
    never be picked by default (Opus) is used only when the user names
    it. A provider that declares none (a local server, which serves
    whatever is pulled) gives its first model. A local server may have
    nothing pulled and a hosted provider may be unreachable; a failure is
    not fatal: the assistant reports it when it tries to send.
    """
    declared = str(_registry().get_provider(provider)["default_model"])
    if declared:
        return declared
    try:
        models = list_models(provider)
    except (ProviderError, ChatUnavailableError):
        return ""
    return models[0] if models else ""


def complete(
    provider: str,
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    context: str = "",
) -> str:
    """Run one non-streaming completion through epy_draft's registry.

    ``context`` is the stable prefix of the user turn (the active
    document); a provider that declares prompt caching reads it from the
    cache on later turns.
    """
    base = importlib.import_module(_BASE)
    request = base.ChatRequest(
        system=system,
        user=user,
        context=context,
        model=model,
        max_tokens=max_tokens,
        stream=False,
    )
    return str(_registry().complete(provider, request).text)
