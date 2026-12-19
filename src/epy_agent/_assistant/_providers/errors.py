"""Typed failures raised by the epy_draft provider adapters.

The split between *retryable* and *non-retryable* is load-bearing
rather than decorative. The batch runner reacts to the class, not to a
status code it would otherwise have to re-derive: a rate limit costs a
pause and a second attempt, while a malformed request costs one file
and moves on. Collapsing both into a bare ``RuntimeError`` would either
burn the user's quota re-sending a request that can never succeed, or
abandon a two-hundred-file batch that a five-second wait would have
completed.

Every failure carries the provider it came from, and the model when one
had already been chosen. ``model`` is ``None`` for failures that happen
before model selection -- credential resolution and roster refresh --
because inventing a model id there would put a false value in a log.

No message assembled in this package may contain an API key, a request
header, or the input document: errors reach log files and bug reports.
"""

from __future__ import annotations

from typing import ClassVar


class ProviderError(RuntimeError):
    """Base class for every provider transport or protocol failure.

    Attributes:
        provider: Catalog id of the provider that failed.
        model: Model id in play, or ``None`` when the failure preceded
            model selection.
        retryable: Whether resending the identical request can succeed.
            The batch runner branches on this attribute.
    """

    retryable: ClassVar[bool] = False

    def __init__(
        self, message: str, *, provider: str, model: str | None = None
    ) -> None:
        """Record the provider context alongside the message.

        Args:
            message: Human-readable description. It must never contain
                an API key, a request header or the input document.
            provider: Catalog id of the provider.
            model: Model id, when one had already been selected.
        """
        super().__init__(message)
        self.provider = provider
        self.model = model


class ProviderAuthError(ProviderError):
    """The credential was rejected, absent, or lacks the needed scope.

    Never retried: a second identical request carries the same rejected
    credential.
    """


class ProviderRateLimitedError(ProviderError):
    """The provider asked the caller to slow down (HTTP 429).

    Attributes:
        retry_after: Seconds the provider asked us to wait, taken from
            the ``Retry-After`` header. ``None`` when the header was
            absent or unparseable, in which case the caller falls back
            to the configured backoff rather than to a guessed number.
    """

    retryable: ClassVar[bool] = True

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Record the provider context and the requested wait.

        Args:
            message: Human-readable description.
            provider: Catalog id of the provider.
            model: Model id, when one had already been selected.
            retry_after: Seconds requested by the provider, if stated.
        """
        super().__init__(message, provider=provider, model=model)
        self.retry_after = retry_after


class ProviderUnavailableError(ProviderError):
    """The provider could not be reached, or failed on its own side.

    Covers network-level failures (DNS, refused connection, TLS, socket
    timeout) and 5xx responses, including Anthropic's 529 *overloaded*.
    Retried, because the identical request may well succeed once the
    far side recovers.
    """

    retryable: ClassVar[bool] = True


class ProviderRequestError(ProviderError):
    """The provider rejected the request itself (a non-429 4xx).

    Never retried. A 400 for a rejected sampling parameter, a 404 for an
    unknown model or a 413 for an oversized body all fail identically on
    every attempt; retrying only multiplies the cost of the mistake.
    """


class ProviderRefusalError(ProviderError):
    """The model declined to answer.

    This is a successful HTTP round trip whose content must not be used:
    the body may carry no text at all, or a partial answer produced
    before the refusal. Returning that as if it were a normal answer is
    the failure mode this class exists to prevent.

    Attributes:
        category: The provider's own reason label when it states one --
            Anthropic reports it as ``stop_details.category`` -- else
            ``None``.
        stop_reason: The raw stop or finish reason as reported.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str | None = None,
        category: str | None = None,
        stop_reason: str | None = None,
    ) -> None:
        """Record the provider context and the refusal labels.

        Args:
            message: Human-readable description.
            provider: Catalog id of the provider.
            model: Model id, when one had already been selected.
            category: The provider's reason label, when stated.
            stop_reason: The raw stop or finish reason as reported.
        """
        super().__init__(message, provider=provider, model=model)
        self.category = category
        self.stop_reason = stop_reason


class ProviderNotApprovedError(ProviderError):
    """The user did not approve sending the session to a hosted provider.

    Raised before any request leaves the machine. Never retried: the
    same session asks again on its next message.
    """
