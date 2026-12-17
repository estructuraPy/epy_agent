"""Request and response shapes, plus the one HTTP transport they share.

Transport is ``urllib.request`` from the standard library, not
``requests`` and not a vendor SDK. That is a design decision, not an
omission: the application is provider-neutral, and one SDK-backed
adapter standing beside five hand-rolled ones is the harder thing to
keep correct, on top of being another wheel for PyInstaller to collect.

Two timeouts, not one
---------------------
``urllib`` exposes a single ``timeout`` that covers connecting and
reading alike, so honouring ``connect_timeout_s`` separately takes the
small connection subclasses below: they connect under the short timeout
and re-arm the socket with the long one. The distinction is real. A
local Ollama that is not running must fail in thirty seconds, while a
legitimate long generation must be allowed to hold the socket open for
the full ``timeout_s``; collapsing the two makes one of those cases
wrong.

Status codes are classified once
--------------------------------
:func:`post_json` and :func:`get_json` raise the typed errors from
:mod:`epy_draft._core._providers.errors` rather than returning a status
for each caller to re-interpret. Only ``ProviderRateLimitedError`` and
``ProviderUnavailableError`` are retried, and the loop honours a
``Retry-After`` header over the configured backoff when the provider
states one.

Two escape hatches this module deliberately closes
--------------------------------------------------
``http.client`` raises ``HTTPException`` -- ``IncompleteRead``,
``BadStatusLine``, ``InvalidChunkLength`` -- and *that class is not an
``OSError``*. Catching only ``OSError`` therefore lets a truncated
response leave this module as an untyped exception, past the retry loop
and past every caller that branches on ``ProviderError.retryable``. The
failure is not hypothetical: ``defaults.epyson`` records ``IncompleteRead``
as the observed death of a 32k non-streamed completion.

A provider's error body is quoted into the exception message, and a 401
body routinely quotes the credential it rejected -- OpenAI's reads
``Incorrect API key provided: sk-...``. Every caller therefore states
which values must be struck out of that quote, and ``redact`` is a
required argument so that stating them cannot be forgotten.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import Any, cast

from epy_agent._core._loaders._loader import load_settings, require

from .errors import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitedError,
    ProviderRequestError,
    ProviderUnavailableError,
)

REDACTED = "[redacted]"
"""Stand-in written over a credential found in a provider's error body."""


@dataclass(frozen=True)
class ImageAttachment:
    """One image sent with a request.

    Attributes:
        media_type: MIME type of ``data`` (for example ``image/png``).
            The provider's declared ``image_input.media_types`` decides
            which are accepted; an undeclared one is refused by name.
        data: The raw encoded image bytes (the file content, not base64).
            Each dialect encodes them as its wire format requires.
    """

    media_type: str
    data: bytes


@dataclass(frozen=True)
class ChatRequest:
    """One completion request, before any dialect has shaped it.

    Attributes:
        system: The assembled prompt. Where it lands in the payload is
            the provider entry's ``system_field``: a top-level field for
            Anthropic and Gemini, a leading ``role="system"`` message
            for the OpenAI-compatible dialects.
        user: The input document, which becomes the user turn.
        context: Stable material that precedes ``user`` and repeats
            unchanged across the turns of one conversation (the active
            document). Providers that declare ``prompt_cache`` mark it
            cacheable so a later turn pays a fraction of its input
            cost; the others receive it joined before ``user``.
        model: Model id. Never defaulted here -- a provider whose
            catalog seed is empty, because a local server serves
            whatever the user pulled, has no id to fall back on.
        max_tokens: Output budget for this request.
        stream: Whether the caller wants a streamed response. The
            transport in this module reads exactly one JSON body, so
            ``registry.complete`` rejects a streaming request loudly
            instead of sending one and then failing to parse an event
            stream as JSON.
        temperature: How much the model may vary, or ``None`` to send
            nothing and let the provider use its own default. Each
            dialect places it where its API expects -- top level for
            the OpenAI-compatible shapes, inside ``generationConfig``
            for Gemini, inside ``options`` for Ollama -- and a provider
            that rejects the parameter has it stripped by the catalog
            rather than answering 400.
        messages: A whole conversation in the neutral turn shape of
            ``_tooling``; when set it replaces ``user`` and ``context``.
        tools: The tools offered this step, each ``{"name",
            "description", "parameters"}`` (a JSON schema).
        schema: A JSON schema the answer must follow, for providers
            that declare ``constrained_output``.
        web_search: Offer the provider's server-side web search tool.
        seed: Sampling seed for deterministic decoding, or ``None``.
        images: Images attached to the final user turn (``user`` or the
            last neutral turn, which must then be a user turn). A
            provider whose catalog entry declares no ``image_input``
            refuses the request by name; the images are never dropped
            and no other provider is tried.
    """

    system: str
    user: str
    model: str
    max_tokens: int
    stream: bool
    temperature: float | None = None
    context: str = ""
    messages: tuple[dict[str, Any], ...] = ()
    tools: tuple[dict[str, Any], ...] = ()
    schema: dict[str, Any] | None = None
    web_search: bool = False
    seed: int | None = None
    images: tuple[ImageAttachment, ...] = ()


@dataclass(frozen=True)
class ChatResponse:
    """One completion, after its dialect's parser has read it.

    Attributes:
        text: The assembled answer text.
        model: Model id the provider reports having used, which may
            differ from the one requested (aliases, routed proxies).
        tokens_in: Prompt tokens as counted by the provider, or ``None``
            when it reports no usage. ``None`` means unknown; it is not
            a stand-in for zero.
        tokens_out: Completion tokens, under the same rule.
        stop_reason: The provider's own stop or finish reason.
        raw: The decoded response body, kept so a caller can inspect
            fields no dialect parser promotes.
        cache_read_tokens: Prompt tokens served from the provider's
            prompt cache, or ``None`` when the provider does not report
            them (never a stand-in for zero).
        cache_write_tokens: Prompt tokens written to the cache by this
            request, under the same rule; only Anthropic reports it.
        calls: Tool calls the model asked for, each ``{"id", "name",
            "arguments"}``; empty when it answered in text.
    """

    text: str
    model: str
    tokens_in: int | None
    tokens_out: int | None
    stop_reason: str | None
    raw: dict[str, Any]
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    calls: tuple[dict[str, Any], ...] = ()


class _SplitTimeoutHTTPConnection(http.client.HTTPConnection):
    """Plain connection that arms a read timeout once connected."""

    read_timeout_s: float = 0.0

    def connect(self) -> None:
        """Connect, then swap the connect timeout for the read one."""
        super().connect()
        if self.sock is not None:
            self.sock.settimeout(self.read_timeout_s)


class _SplitTimeoutHTTPSConnection(http.client.HTTPSConnection):
    """TLS connection that arms a read timeout once connected.

    ``HTTPSConnection.connect`` completes the handshake before it
    returns, so the handshake is covered by the connect timeout and only
    the wait for response data runs on the long one.
    """

    read_timeout_s: float = 0.0

    def connect(self) -> None:
        """Connect and handshake, then arm the read timeout."""
        super().connect()
        if self.sock is not None:
            self.sock.settimeout(self.read_timeout_s)


class _SplitTimeoutHTTPHandler(urllib.request.HTTPHandler):
    """HTTP handler bound to a split-timeout connection class."""

    def __init__(self, connection: type[http.client.HTTPConnection]) -> None:
        """Remember the connection class ``do_open`` must instantiate.

        Args:
            connection: A subclass carrying this call's read timeout.
        """
        super().__init__()
        self._connection = connection

    def http_open(
        self, req: urllib.request.Request
    ) -> http.client.HTTPResponse:
        """Open ``req`` through the bound connection class.

        Args:
            req: The prepared request.

        Returns:
            The open response.
        """
        return self.do_open(self._connection, req)


class _SplitTimeoutHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPS handler bound to a split-timeout connection class."""

    def __init__(self, connection: type[http.client.HTTPSConnection]) -> None:
        """Remember the connection class ``do_open`` must instantiate.

        Args:
            connection: A subclass carrying this call's read timeout.
        """
        super().__init__()
        self._connection = connection

    def https_open(
        self, req: urllib.request.Request
    ) -> http.client.HTTPResponse:
        """Open ``req`` through the bound connection class.

        No ``context`` is forwarded, so the connection builds the
        interpreter's default TLS context, which verifies both the
        certificate chain and the hostname.

        Args:
            req: The prepared request.

        Returns:
            The open response.
        """
        return self.do_open(self._connection, req)


def _build_opener(read_timeout: float) -> urllib.request.OpenerDirector:
    """Build an opener whose sockets read under ``read_timeout``.

    The connection classes are subclassed per call because the read
    timeout has to reach ``connect()``, and ``do_open`` constructs the
    connection itself, passing only the request's own timeout.

    Args:
        read_timeout: Seconds a socket may wait for response data.

    Returns:
        An opener carrying both a plain and a TLS handler.
    """

    class _Plain(_SplitTimeoutHTTPConnection):
        """Plain connection for this call's read timeout."""

        read_timeout_s = read_timeout

    class _Tls(_SplitTimeoutHTTPSConnection):
        """TLS connection for this call's read timeout."""

        read_timeout_s = read_timeout

    return urllib.request.build_opener(
        _SplitTimeoutHTTPHandler(_Plain), _SplitTimeoutHTTPSHandler(_Tls)
    )


def _http_request(
    url: str,
    *,
    method: str,
    body: bytes | None,
    headers: dict[str, str],
    timeout_s: float,
    connect_timeout_s: float,
) -> tuple[int, dict[str, str], bytes]:
    """Perform one HTTP round trip.

    An error status is *returned* rather than raised so that a single
    classifier decides what each code means. Only failures that never
    produced a response at all -- DNS, refused connection, TLS, socket
    timeout -- escape as exceptions.

    Args:
        url: Absolute request URL.
        method: HTTP method.
        body: Encoded request body, or ``None`` for a bodiless request.
        headers: Request headers, already carrying auth.
        timeout_s: Seconds a socket may wait for response data.
        connect_timeout_s: Seconds allowed to establish the connection.

    Returns:
        The status code, the response headers lower-cased, and the raw
        body bytes.

    Raises:
        OSError: On any network-level failure. ``urllib.error.URLError``
            and ``socket.timeout`` are both subclasses of it.
        http.client.HTTPException: On a malformed or truncated response
            -- ``IncompleteRead``, ``BadStatusLine``. It is NOT an
            ``OSError``, so the caller has to name it separately.
    """
    request = urllib.request.Request(url, data=body, method=method)
    for name, value in headers.items():
        request.add_header(name, value)
    opener = _build_opener(timeout_s)
    try:
        with opener.open(request, timeout=connect_timeout_s) as response:
            return (
                int(response.status),
                {k.lower(): v for k, v in response.headers.items()},
                response.read(),
            )
    except urllib.error.HTTPError as error:
        payload = error.read()
        error.close()
        return (
            int(error.code),
            {k.lower(): v for k, v in error.headers.items()},
            payload,
        )


def _error_detail(
    body: bytes, limit: int, redact: tuple[str, ...]
) -> str:
    """Render a provider's error body for an exception message.

    Args:
        body: The raw response body.
        limit: Maximum characters to quote.
        redact: Values that must not survive into the message. The
            substitution runs before the truncation, so a key is struck
            out whether or not it falls inside the quoted window.

    Returns:
        The decoded body, collapsed to one line, redacted, truncated.
    """
    text = " ".join(body.decode("utf-8", errors="replace").split())
    for secret in redact:
        if secret:
            text = text.replace(secret, REDACTED)
    if not text:
        return "(empty body)"
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _retry_after(headers: dict[str, str]) -> float | None:
    """Read the ``Retry-After`` header as a number of seconds.

    Args:
        headers: Response headers, lower-cased.

    Returns:
        The requested wait in seconds, or ``None`` when the header is
        absent or unparseable. ``None`` means "the provider did not
        say", which is why the caller then falls back to the configured
        backoff rather than to a number invented here.
    """
    raw = headers.get("retry-after")
    if raw is None:
        return None
    value = raw.strip()
    try:
        seconds = float(value)
    except ValueError:
        pass
    else:
        # Validated like the HTTP-date branch below, which already
        # clamped. The asymmetry was the defect: float() accepts
        # "inf", "1e400", "nan" and "-30", and every one of those
        # reached time.sleep. A negative raised ValueError, a
        # non-finite raised OverflowError, and neither is caught by
        # the transport OR by run_batch -- so a malformed header from
        # a gateway crashed the batch instead of being retried.
        # None means "the provider did not say", which is exactly the
        # right reading of a header we cannot use.
        if not isfinite(seconds) or seconds < 0:
            return None
        return seconds
    try:
        moment = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    seconds = (moment - datetime.now(timezone.utc)).total_seconds()
    return max(seconds, 0.0)


def _classify(
    status: int,
    headers: dict[str, str],
    body: bytes,
    *,
    provider: str,
    model: str | None,
    error_chars: int,
    redact: tuple[str, ...],
) -> None:
    """Raise the error class that matches ``status``, or return.

    Args:
        status: HTTP status code.
        headers: Response headers, lower-cased.
        body: Raw response body, quoted into the message.
        provider: Catalog id of the provider.
        model: Model id in play, when one was selected.
        error_chars: Maximum characters of body to quote.
        redact: Values struck out of the quoted body.

    Raises:
        ProviderAuthError: On 401 and 403.
        ProviderRateLimitedError: On 429.
        ProviderRequestError: On any other 4xx.
        ProviderUnavailableError: On 5xx, including Anthropic's 529.
    """
    if 200 <= status < 300:
        return
    detail = _error_detail(body, error_chars, redact)
    summary = f"{provider} returned HTTP {status}: {detail}"
    if status in (401, 403):
        raise ProviderAuthError(
            f"{summary} The credential was rejected. Check the key "
            f"stored for this provider; it is never echoed here.",
            provider=provider,
            model=model,
        )
    if status == 429:
        raise ProviderRateLimitedError(
            summary,
            provider=provider,
            model=model,
            retry_after=_retry_after(headers),
        )
    if 400 <= status < 500:
        raise ProviderRequestError(
            f"{summary} The request itself was rejected, so resending "
            f"it unchanged cannot succeed.",
            provider=provider,
            model=model,
        )
    raise ProviderUnavailableError(summary, provider=provider, model=model)


def _decode(
    body: bytes, *, provider: str, model: str | None
) -> dict[str, Any]:
    """Parse a successful response body as a JSON object.

    Args:
        body: Raw response body.
        provider: Catalog id of the provider.
        model: Model id in play, when one was selected.

    Returns:
        The decoded object.

    Raises:
        ProviderError: If the body is not JSON, or is not an object.
    """
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProviderError(
            f"{provider} answered with a body that is not JSON "
            f"({type(exc).__name__}).",
            provider=provider,
            model=model,
        ) from exc
    if not isinstance(data, dict):
        raise ProviderError(
            f"{provider} answered with a JSON "
            f"{type(data).__name__} where an object was expected.",
            provider=provider,
            model=model,
        )
    return cast("dict[str, Any]", data)


def _delay(
    failure: ProviderError, attempt: int, backoff: float, ceiling: float
) -> float:
    """Choose how long to wait before the next attempt.

    Args:
        failure: The retryable failure just raised.
        attempt: 1-based number of the attempt that failed.
        backoff: Configured base backoff in seconds.
        ceiling: ``max_retry_wait_s``; a provider asking for more than
            this does not get it.

    Returns:
        The provider's own ``Retry-After`` when it stated one and it
        fits under the ceiling, else a linear backoff so a struggling
        endpoint gets progressively more room instead of the same
        interval every time.

    Raises:
        ProviderRateLimitedError: When the provider asks to wait longer than
            the ceiling. Waiting is refused rather than trimmed: a
            quota that resets in an hour is not helped by retrying in
            two minutes, and holding the interface for an hour is a
            decision that belongs to whoever is sitting in front of it.
    """
    if (
        isinstance(failure, ProviderRateLimitedError)
        and failure.retry_after is not None
    ):
        if failure.retry_after > ceiling:
            raise ProviderRateLimitedError(
                f"{failure.provider} asked to wait "
                f"{failure.retry_after:.0f}s before retrying, above the "
                f"{ceiling:.0f}s ceiling (max_retry_wait_s). Not waiting: "
                f"this usually means an exhausted quota rather than a "
                f"passing spike. Try again later, or raise the ceiling.",
                provider=failure.provider,
                model=failure.model,
                retry_after=failure.retry_after,
            )
        return failure.retry_after
    return backoff * attempt


def _request_json(
    url: str,
    *,
    method: str,
    payload: dict[str, Any] | None,
    headers: dict[str, str],
    timeout_s: float,
    connect_timeout_s: float,
    provider: str,
    model: str | None,
    redact: tuple[str, ...],
) -> dict[str, Any]:
    """Send one request, retrying only what is worth retrying.

    ``provider_transport.retry_attempts`` counts TOTAL attempts, so the
    shipped value of 3 means one send and two retries.

    Args:
        url: Absolute request URL.
        method: HTTP method.
        payload: Body to encode as JSON, or ``None`` for no body.
        headers: Request headers, already carrying auth.
        timeout_s: Seconds a socket may wait for response data.
        connect_timeout_s: Seconds allowed to establish the connection.
        provider: Catalog id of the provider, for the error classes.
        model: Model id in play, when one was selected.
        redact: Values struck out of any quoted provider error body.

    Returns:
        The decoded response object.

    Raises:
        ProviderError: The last failure, once the attempts are spent.
    """
    transport = load_settings("provider_transport")
    attempts = int(require(transport, "retry_attempts"))
    backoff = float(require(transport, "retry_backoff_s"))
    ceiling = float(
        require(load_settings("provider_transport"), "max_retry_wait_s")
    )
    error_chars = int(
        require(load_settings("provider_transport"), "error_body_chars")
    )
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    failure: ProviderError
    for attempt in range(1, attempts + 1):
        try:
            status, response_headers, raw = _http_request(
                url,
                method=method,
                body=body,
                headers=headers,
                timeout_s=timeout_s,
                connect_timeout_s=connect_timeout_s,
            )
        except (OSError, http.client.HTTPException) as exc:
            failure = ProviderUnavailableError(
                f"{provider} failed in transport "
                f"({type(exc).__name__}: {exc}).",
                provider=provider,
                model=model,
            )
        else:
            try:
                _classify(
                    status,
                    response_headers,
                    raw,
                    provider=provider,
                    model=model,
                    error_chars=error_chars,
                    redact=redact,
                )
            except (ProviderRateLimitedError, ProviderUnavailableError) as exc:
                failure = exc
            else:
                return _decode(raw, provider=provider, model=model)
        if attempt >= attempts:
            raise failure
        time.sleep(_delay(failure, attempt, backoff, ceiling))
    raise ProviderError(
        f"provider_transport.retry_attempts is {attempts}; it must be at "
        f"least 1 for any request to be sent at all.",
        provider=provider,
        model=model,
    )


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout_s: float,
    connect_timeout_s: float,
    provider: str,
    redact: tuple[str, ...],
    model: str | None = None,
) -> dict[str, Any]:
    """POST a JSON body and return the decoded JSON response.

    Args:
        url: Absolute request URL.
        payload: Request body, encoded as JSON.
        headers: Request headers, already carrying auth.
        timeout_s: Seconds a socket may wait for response data.
        connect_timeout_s: Seconds allowed to establish the connection.
        provider: Catalog id of the provider, for the error classes.
        redact: Values that must not survive into an error message --
            the resolved API key. Required rather than defaulted: a
            caller that forgets it publishes the credential a 401 body
            quotes back at it.
        model: Model id in play, when one was selected.

    Returns:
        The decoded response object.

    Raises:
        ProviderError: Or one of its subclasses, per status code.
    """
    return _request_json(
        url,
        method="POST",
        payload=payload,
        headers=headers,
        timeout_s=timeout_s,
        connect_timeout_s=connect_timeout_s,
        provider=provider,
        model=model,
        redact=redact,
    )


def get_json(
    url: str,
    headers: dict[str, str],
    *,
    timeout_s: float,
    connect_timeout_s: float,
    provider: str,
    redact: tuple[str, ...],
    model: str | None = None,
) -> dict[str, Any]:
    """GET a JSON document and return it decoded.

    Used for the roster refresh, whose endpoints are read-only. It
    shares the classifier and the retry loop with :func:`post_json` so
    that a rate-limited roster refresh behaves like a rate-limited
    completion rather than like a second, subtly different transport.

    Args:
        url: Absolute request URL.
        headers: Request headers, already carrying auth.
        timeout_s: Seconds a socket may wait for response data.
        connect_timeout_s: Seconds allowed to establish the connection.
        provider: Catalog id of the provider, for the error classes.
        redact: Values that must not survive into an error message.
        model: Model id in play, when one was selected.

    Returns:
        The decoded response object.

    Raises:
        ProviderError: Or one of its subclasses, per status code.
    """
    return _request_json(
        url,
        method="GET",
        payload=None,
        headers=headers,
        timeout_s=timeout_s,
        connect_timeout_s=connect_timeout_s,
        provider=provider,
        model=model,
        redact=redact,
    )
