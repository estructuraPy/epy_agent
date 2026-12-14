"""Tests for the HTTP transport, with the network boundary faked."""

from __future__ import annotations

import email.message
import email.utils
import io
import time
import urllib.error
import urllib.request
from http.client import HTTPConnection, HTTPSConnection, IncompleteRead
from typing import TYPE_CHECKING, Any

import pytest

from epy_agent._assistant._providers import base
from epy_agent._assistant._providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitedError,
    ProviderRequestError,
    ProviderUnavailableError,
)
from epy_agent._core._loaders import _loader

if TYPE_CHECKING:
    from tests.conftest import FakeHttp

_CALL: dict[str, Any] = {
    "timeout_s": 5.0,
    "connect_timeout_s": 1.0,
    "provider": "prov",
    "redact": ("sk-secret",),
}


def _policy(**changes: float) -> dict[str, float]:
    policy = {
        "retry_attempts": 3,
        "retry_backoff_s": 5,
        "max_retry_wait_s": 120,
        "error_body_chars": 600,
    }
    return {**policy, **changes}


# --- the bundled policy -----------------------------------------------------


def test_the_transport_reads_the_bundled_policy(http: FakeHttp) -> None:
    http.queue_json({"ok": True})
    base.post_json("http://x/y", {"a": 1}, {"h": "v"}, **_CALL)
    assert http.sent[0]["timeout_s"] == 5.0
    assert http.sent[0]["connect_timeout_s"] == 1.0
    assert http.sent[0]["body"] == {"a": 1}
    assert http.sent[0]["method"] == "POST"


def test_get_json_sends_no_body(http: FakeHttp) -> None:
    http.queue_json({"models": []})
    assert base.get_json("http://x", {}, **_CALL) == {"models": []}
    assert http.sent[0]["method"] == "GET"
    assert http.sent[0]["body"] is None


def test_a_transient_failure_is_retried_with_the_declared_attempts(
    http: FakeHttp,
) -> None:
    attempts = _loader.load_settings("provider_transport")["retry_attempts"]
    backoff = _loader.load_settings("provider_transport")["retry_backoff_s"]
    http.replies.extend([(503, {}, b"busy")] * (attempts - 1))
    http.queue_json({"ok": 1})
    assert base.get_json("http://x", {}, **_CALL) == {"ok": 1}
    assert len(http.sent) == attempts
    assert http.sleeps == [backoff * n for n in range(1, attempts)]


def test_a_transport_catalog_missing_a_key_fails_naming_the_key(
    monkeypatch: pytest.MonkeyPatch, http: FakeHttp
) -> None:
    monkeypatch.setattr(base, "load_settings", lambda name: {"timeout_s": 5})
    http.queue_json({})
    with pytest.raises(KeyError, match="retry_attempts"):
        base.get_json("http://x", {}, **_CALL)


# --- retry behaviour --------------------------------------------------------


def test_the_last_failure_is_raised_once_the_attempts_are_spent(
    http: FakeHttp,
) -> None:
    http.replies.extend([(500, {}, b"down")] * 3)
    with pytest.raises(ProviderUnavailableError, match="HTTP 500"):
        base.get_json("http://x", {}, **_CALL)
    assert len(http.sent) == 3
    assert len(http.sleeps) == 2


def test_network_failures_are_typed_and_retried(http: FakeHttp) -> None:
    http.replies.extend([OSError("refused"), _truncated()])
    http.queue_json({"ok": 2})
    assert base.get_json("http://x", {}, **_CALL) == {"ok": 2}
    assert len(http.sent) == 3


def _truncated() -> Exception:
    """Build the truncated-response failure that is not an OSError."""
    return IncompleteRead(b"par", 10)


def test_a_transport_failure_that_never_recovers_is_unavailable(
    http: FakeHttp,
) -> None:
    http.replies.extend([OSError("refused"), OSError("x"), _truncated()])
    with pytest.raises(ProviderUnavailableError, match="IncompleteRead"):
        base.get_json("http://x", {}, **_CALL)


def test_a_request_error_is_never_retried(http: FakeHttp) -> None:
    http.replies.append((400, {}, b"bad"))
    with pytest.raises(ProviderRequestError, match="HTTP 400"):
        base.post_json("http://x", {}, {}, model="m", **_CALL)
    assert len(http.sent) == 1
    assert http.sleeps == []


def test_a_rejected_credential_is_never_retried_and_never_echoed(
    http: FakeHttp,
) -> None:
    http.replies.append((401, {}, b"Incorrect API key: sk-secret"))
    with pytest.raises(ProviderAuthError) as caught:
        base.get_json("http://x", {}, **_CALL)
    assert "sk-secret" not in str(caught.value)
    assert base.REDACTED in str(caught.value)
    assert len(http.sent) == 1


def test_a_stated_retry_after_replaces_the_backoff(http: FakeHttp) -> None:
    http.replies.append((429, {"retry-after": "7"}, b"slow"))
    http.queue_json({"ok": 3})
    assert base.get_json("http://x", {}, **_CALL) == {"ok": 3}
    assert http.sleeps == [7.0]


def test_a_retry_after_above_the_ceiling_is_refused(http: FakeHttp) -> None:
    http.replies.append((429, {"retry-after": "100000"}, b"quota"))
    with pytest.raises(ProviderRateLimitedError, match="ceiling") as caught:
        base.get_json("http://x", {}, **_CALL)
    assert caught.value.retry_after == 100000.0
    assert len(http.sent) == 1


def test_a_non_json_success_is_a_provider_error(http: FakeHttp) -> None:
    http.replies.append((200, {}, b"<html>"))
    with pytest.raises(ProviderError, match="not JSON"):
        base.get_json("http://x", {}, **_CALL)


def test_zero_attempts_is_refused_loudly(
    monkeypatch: pytest.MonkeyPatch, http: FakeHttp
) -> None:
    monkeypatch.setattr(
        base, "load_settings", lambda name: _policy(retry_attempts=0)
    )
    with pytest.raises(ProviderError, match="at least 1"):
        base.get_json("http://x", {}, **_CALL)
    assert http.sent == []


# --- pieces -----------------------------------------------------------------


def test_error_detail_redacts_before_truncating() -> None:
    body = b"key sk-secret " + b"x" * 50
    text = base._error_detail(body, 14, ("", "sk-secret"))
    assert text == f"key {base.REDACTED}..."


def test_error_detail_collapses_whitespace_and_reports_empty() -> None:
    assert base._error_detail(b"a \n  b", 50, ()) == "a b"
    assert base._error_detail(b"  \n ", 50, ()) == "(empty body)"
    assert base._error_detail(b"\xff", 50, ()) == "�"


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, None),
        ({"retry-after": " 12.5 "}, 12.5),
        ({"retry-after": "0"}, 0.0),
        ({"retry-after": "-30"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "1e400"}, None),
        ({"retry-after": "tomorrow-ish"}, None),
    ],
)
def test_retry_after_reads_seconds_or_reports_none(
    headers: dict[str, str], expected: float | None
) -> None:
    assert base._retry_after(headers) == expected


def test_retry_after_reads_an_http_date() -> None:
    future = email.utils.formatdate(time.time() + 600, usegmt=True)
    past = email.utils.formatdate(time.time() - 600, usegmt=True)
    naive = "Wed, 21 Oct 2099 07:28:00 -0000"
    wait = base._retry_after({"retry-after": future})
    assert wait is not None
    assert 500 < wait <= 600
    assert base._retry_after({"retry-after": past}) == 0.0
    far = base._retry_after({"retry-after": naive})
    assert far is not None
    assert far > 600


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, ProviderAuthError),
        (403, ProviderAuthError),
        (429, ProviderRateLimitedError),
        (404, ProviderRequestError),
        (500, ProviderUnavailableError),
        (529, ProviderUnavailableError),
    ],
)
def test_every_status_maps_to_one_error_class(
    status: int, error: type[ProviderError]
) -> None:
    with pytest.raises(error) as caught:
        base._classify(
            status,
            {},
            b"body",
            provider="p",
            model="m",
            error_chars=50,
            redact=(),
        )
    assert type(caught.value) is error
    assert (caught.value.provider, caught.value.model) == ("p", "m")


def test_a_success_status_is_not_an_error() -> None:
    for status in (200, 204, 299):
        base._classify(
            status,
            {},
            b"",
            provider="p",
            model=None,
            error_chars=5,
            redact=(),
        )


def test_decode_refuses_non_objects_and_bad_bytes() -> None:
    assert base._decode(b'{"a": 1}', provider="p", model=None) == {"a": 1}
    for body, kind in ((b"[1]", "list"), (b"\xff", "UnicodeDecodeError")):
        with pytest.raises(ProviderError, match=kind):
            base._decode(body, provider="p", model="m")


def test_delay_prefers_the_stated_wait_and_otherwise_backs_off() -> None:
    stated = ProviderRateLimitedError("m", provider="p", retry_after=9.0)
    unstated = ProviderRateLimitedError("m", provider="p")
    other = ProviderUnavailableError("m", provider="p")
    assert base._delay(stated, 1, 5.0, 120.0) == 9.0
    assert base._delay(unstated, 2, 5.0, 120.0) == 10.0
    assert base._delay(other, 3, 5.0, 120.0) == 15.0


# --- the real round trip, through a fake opener -----------------------------


class _Response:
    status = 200

    def __init__(self) -> None:
        self.headers = email.message.Message()
        self.headers["X-Thing"] = "Yes"

    def read(self) -> bytes:
        return b'{"ok": true}'

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _Opener:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.seen: list[tuple[urllib.request.Request, float]] = []

    def open(
        self, request: urllib.request.Request, timeout: float
    ) -> _Response:
        self.seen.append((request, timeout))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        assert isinstance(self.outcome, _Response)
        return self.outcome


def test_http_request_returns_status_headers_and_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opener = _Opener(_Response())
    built: list[float] = []

    def build(read_timeout: float) -> _Opener:
        built.append(read_timeout)
        return opener

    monkeypatch.setattr(base, "_build_opener", build)
    result = base._http_request(
        "http://h/p",
        method="POST",
        body=b"{}",
        headers={"X-A": "1"},
        timeout_s=40.0,
        connect_timeout_s=3.0,
    )
    assert result == (200, {"x-thing": "Yes"}, b'{"ok": true}')
    request, timeout = opener.seen[0]
    assert built == [40.0]
    assert timeout == 3.0
    assert request.get_method() == "POST"
    assert request.data == b"{}"
    assert request.get_header("X-a") == "1"


def test_http_request_returns_an_error_status_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = email.message.Message()
    headers["Retry-After"] = "9"
    error = urllib.error.HTTPError(
        "http://h", 429, "slow", headers, io.BytesIO(b"later")
    )
    monkeypatch.setattr(base, "_build_opener", lambda t: _Opener(error))
    assert base._http_request(
        "http://h",
        method="GET",
        body=None,
        headers={},
        timeout_s=1.0,
        connect_timeout_s=1.0,
    ) == (429, {"retry-after": "9"}, b"later")


def test_the_opener_carries_the_read_timeout_to_both_schemes() -> None:
    opener = base._build_opener(12.5)
    plain = [
        h
        for h in opener.handlers
        if isinstance(h, base._SplitTimeoutHTTPHandler)
    ][0]
    tls = [
        h
        for h in opener.handlers
        if isinstance(h, base._SplitTimeoutHTTPSHandler)
    ][0]
    assert plain._connection.read_timeout_s == 12.5
    assert tls._connection.read_timeout_s == 12.5


def test_the_handlers_open_through_their_bound_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[tuple[str, object, object]] = []

    def fake_open(
        name: str,
    ) -> Any:
        def do_open(self: Any, connection: object, req: object) -> str:
            opened.append((name, connection, req))
            return name

        return do_open

    monkeypatch.setattr(
        urllib.request.HTTPHandler,
        "do_open",
        fake_open("plain"),
        raising=False,
    )
    monkeypatch.setattr(
        urllib.request.HTTPSHandler, "do_open", fake_open("tls"), raising=False
    )
    request = urllib.request.Request("http://h")
    plain = base._SplitTimeoutHTTPHandler(base._SplitTimeoutHTTPConnection)
    tls = base._SplitTimeoutHTTPSHandler(base._SplitTimeoutHTTPSConnection)
    assert plain.http_open(request) == "plain"
    assert tls.https_open(request) == "tls"
    assert opened[0][1] is base._SplitTimeoutHTTPConnection
    assert opened[1][1] is base._SplitTimeoutHTTPSConnection


class _Sock:
    timeout: float | None = None

    def settimeout(self, value: float) -> None:
        self.timeout = value


@pytest.mark.parametrize(
    ("cls", "parent"),
    [
        (base._SplitTimeoutHTTPConnection, HTTPConnection),
        (base._SplitTimeoutHTTPSConnection, HTTPSConnection),
    ],
)
def test_a_connection_re_arms_the_socket_once_connected(
    monkeypatch: pytest.MonkeyPatch, cls: Any, parent: Any
) -> None:
    sock = _Sock()

    def connect(self: Any) -> None:
        self.sock = sock

    monkeypatch.setattr(parent, "connect", connect)
    connection = cls("example.invalid")
    connection.read_timeout_s = 77.0
    connection.connect()
    assert sock.timeout == 77.0


@pytest.mark.parametrize(
    ("cls", "parent"),
    [
        (base._SplitTimeoutHTTPConnection, HTTPConnection),
        (base._SplitTimeoutHTTPSConnection, HTTPSConnection),
    ],
)
def test_a_connection_without_a_socket_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, cls: Any, parent: Any
) -> None:
    monkeypatch.setattr(parent, "connect", lambda self: None)
    connection = cls("example.invalid")
    connection.connect()
    assert connection.sock is None
