"""Tests for the typed provider failures."""

from __future__ import annotations

import pytest

from epy_agent._assistant._providers import errors


def test_every_failure_carries_its_context() -> None:
    failure = errors.ProviderError("m", provider="p", model="x")
    assert (str(failure), failure.provider, failure.model) == ("m", "p", "x")
    assert errors.ProviderError("m", provider="p").model is None


@pytest.mark.parametrize(
    ("cls", "retryable"),
    [
        (errors.ProviderError, False),
        (errors.ProviderAuthError, False),
        (errors.ProviderRequestError, False),
        (errors.ProviderRefusalError, False),
        (errors.ProviderRateLimitedError, True),
        (errors.ProviderUnavailableError, True),
    ],
)
def test_only_rate_limits_and_outages_are_retryable(
    cls: type[errors.ProviderError], retryable: bool
) -> None:
    assert cls.retryable is retryable
    assert issubclass(cls, RuntimeError)


def test_a_rate_limit_remembers_the_requested_wait() -> None:
    limited = errors.ProviderRateLimitedError(
        "m", provider="p", retry_after=4.0
    )
    assert limited.retry_after == 4.0
    assert (
        errors.ProviderRateLimitedError("m", provider="p").retry_after is None
    )


def test_a_refusal_remembers_its_labels() -> None:
    refusal = errors.ProviderRefusalError(
        "m", provider="p", model="x", category="safety", stop_reason="refusal"
    )
    assert (refusal.category, refusal.stop_reason) == ("safety", "refusal")
    bare = errors.ProviderRefusalError("m", provider="p")
    assert (bare.category, bare.stop_reason) == (None, None)
