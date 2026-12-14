"""The catalog's view of the providers, and the one call that talks.

Everything a provider is -- its endpoint, auth shape, dialect, seeded
roster and rejected parameters -- lives in
``_config/_mappings/providers.epyson``. This module reads that catalog,
refreshes a roster against the live endpoint when the catalog names one,
and dispatches a completion to the right dialect.

Two rules here are worth stating out loud:

* A roster refresh falls back to the seeded ``models`` list **only**
  when the catalog declares an empty ``models_endpoint``. An endpoint
  that exists but errors raises, and an entry *missing* the key raises
  too -- it is read with ``require``, not with ``get``. Both matter:
  seeding on error, or on a mistyped catalog key, shows the user a
  plausible list of models the provider does not serve, and the first
  job then fails on a 404 for a model the app itself suggested.
* ``complete`` refuses a streaming request rather than sending one. The
  transport reads a single JSON body; a streamed response is an event
  stream, and Gemini's catalog path is ``:generateContent``, which has
  no streaming behaviour to begin with.
"""

from __future__ import annotations

from typing import Any

from epy_agent._core._loaders._loader import (
    default_mapping_id,
    load_mapping,
    load_settings,
    require,
)

from .base import ChatRequest, ChatResponse, get_json, post_json
from .credentials import resolve_key
from .dialects import (
    build_headers,
    build_models_url,
    build_payload,
    build_url,
    parse_models,
    parse_response,
)

PROVIDER_ID_FIELD = "provider_id"
"""Key under which :func:`get_provider` injects the entry's own id.

The catalog stores each entry *under* its id rather than inside it, so
an entry passed alone into a dialect builder would not know what it is.
The typed errors carry the id, so the id has to travel with the entry.
"""


def _catalog() -> dict[str, Any]:
    """Load the provider catalog named by ``defaults.epyson``.

    Returns:
        The parsed providers mapping.
    """
    return load_mapping(default_mapping_id("providers_mapping"))


def list_providers() -> list[str]:
    """List the catalog ids of every configured provider.

    Returns:
        The ids, in catalog order, which is the order the UI shows.
    """
    return list(dict(require(_catalog(), "providers")))


def get_provider(provider_id: str) -> dict[str, Any]:
    """Return one provider's catalog entry, tagged with its own id.

    Args:
        provider_id: Catalog id of the provider.

    Returns:
        A copy of the entry, carrying an extra
        :data:`PROVIDER_ID_FIELD` key. It is a copy so that a caller
        adjusting an entry -- a test, or a user overlay -- cannot edit
        the catalog other callers will read next.

    Raises:
        KeyError: If the catalog publishes no such provider. The message
            lists the ids it does publish, because the usual cause is a
            stale id saved in a project file.
    """
    providers = dict(require(_catalog(), "providers"))
    if provider_id not in providers:
        raise KeyError(
            f"No provider {provider_id!r} in the catalog. Configured "
            f"providers: {sorted(providers)}."
        )
    entry = dict(providers[provider_id])
    entry[PROVIDER_ID_FIELD] = provider_id
    return entry


def _redactions(api_key: str | None) -> tuple[str, ...]:
    """List the values the transport must strike out of error bodies.

    A 401 body quotes the credential it rejected -- OpenAI's says
    ``Incorrect API key provided: sk-...`` -- and that message reaches
    log files and bug reports.

    Args:
        api_key: The resolved credential, or ``None``.

    Returns:
        The secrets to redact, empty when there is no credential.
    """
    return () if api_key is None else (api_key,)


def _transport_knobs() -> tuple[float, float]:
    """Read the shared transport timeouts.

    Returns:
        ``timeout_s`` and ``connect_timeout_s``, in that order.
    """
    transport = load_settings("provider_transport")
    return (
        float(require(transport, "timeout_s")),
        float(require(transport, "connect_timeout_s")),
    )


def fetch_models(provider_id: str) -> list[str]:
    """Return the models this provider offers.

    Args:
        provider_id: Catalog id of the provider.

    Returns:
        The live roster when the catalog names a ``models_endpoint``,
        else -- for an endpoint declared empty -- the seeded ``models``
        list. An empty live roster is returned as such: a local server
        with nothing pulled genuinely offers nothing, and inventing a
        model id there would name one that is not installed.

    Raises:
        KeyError: If the entry declares no ``models_endpoint`` at all.
            A catalog missing the key is broken, and answering from the
            seed would hide the breakage behind a stale roster.
        ProviderError: If the endpoint exists and the request fails.
            Deliberately not caught: falling back to the seed on error
            would present models the provider does not actually serve.
    """
    entry = get_provider(provider_id)
    endpoint = str(require(entry, "models_endpoint"))
    if not endpoint:
        return [str(name) for name in require(entry, "models")]
    api_key = resolve_key(provider_id)
    timeout_s, connect_timeout_s = _transport_knobs()
    data = get_json(
        build_models_url(entry),
        build_headers(entry, api_key),
        timeout_s=timeout_s,
        connect_timeout_s=connect_timeout_s,
        provider=provider_id,
        redact=_redactions(api_key),
    )
    return parse_models(entry, data)


def complete(provider_id: str, request: ChatRequest) -> ChatResponse:
    """Run one completion against a provider.

    Args:
        provider_id: Catalog id of the provider.
        request: The completion request.

    Returns:
        The parsed completion.

    Raises:
        ValueError: If ``request.stream`` is set, which this transport
            cannot read, or if ``request.model`` is empty. Both are
            caller errors, raised before a token is spent rather than
            papered over with a substituted value.
        ProviderError: Or one of its subclasses, on any provider-side
            failure.
    """
    if request.stream:
        raise ValueError(
            "complete() reads exactly one JSON response body and cannot "
            "consume a stream. Clear ChatRequest.stream, or route the "
            "job through a streaming reader once one exists."
        )
    if not request.model.strip():
        raise ValueError(
            f"No model was chosen for {provider_id!r}. The catalog seeds "
            f"no default for a local provider, because a local server "
            f"offers only what the user has pulled; pick one from "
            f"fetch_models()."
        )
    entry = get_provider(provider_id)
    api_key = resolve_key(provider_id)
    timeout_s, connect_timeout_s = _transport_knobs()
    data = post_json(
        build_url(entry, request),
        build_payload(entry, request),
        build_headers(entry, api_key),
        timeout_s=timeout_s,
        connect_timeout_s=connect_timeout_s,
        provider=provider_id,
        redact=_redactions(api_key),
        model=request.model,
    )
    return parse_response(entry, request, data)
