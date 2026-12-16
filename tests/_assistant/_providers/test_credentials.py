"""Tests for key lookup: environment first, then the OS keyring."""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING, Any

import pytest
from keyring.errors import KeyringError

from epy_agent._assistant._providers import credentials
from epy_agent._assistant._providers.errors import ProviderError

if TYPE_CHECKING:
    from tests.conftest import FakeKeyring

_SERVICE = credentials.SERVICE_NAME
SECRET = "sk-ant-super-secret-value"


def test_local_providers_need_no_key() -> None:
    assert credentials.requires_key("ollama") is False
    assert credentials.requires_key("llamacpp") is False
    assert credentials.requires_key("anthropic") is True


def test_an_unknown_provider_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="No provider 'ghost'"):
        credentials.requires_key("ghost")


def test_a_local_provider_never_reads_its_host_variable_as_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    assert credentials.resolve_key("ollama") is None


def test_the_environment_wins_over_the_keyring(
    monkeypatch: pytest.MonkeyPatch, keyring: FakeKeyring
) -> None:
    keyring.store[(_SERVICE, "openai")] = "from-vault"
    monkeypatch.setenv("OPENAI_API_KEY", "  from-env \n")
    assert credentials.resolve_key("openai") == "from-env"


def test_a_blank_variable_falls_through_to_the_keyring(
    monkeypatch: pytest.MonkeyPatch, keyring: FakeKeyring
) -> None:
    keyring.store[(_SERVICE, "openai")] = " from-vault "
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert credentials.resolve_key("openai") == "from-vault"


def test_no_key_anywhere_is_none(keyring: FakeKeyring) -> None:
    assert credentials.resolve_key("openai") is None
    keyring.store[(_SERVICE, "openai")] = "   "
    assert credentials.resolve_key("openai") is None


def test_a_broken_keyring_is_reported_without_its_message(
    keyring: FakeKeyring,
) -> None:
    keyring.fail_with = RuntimeError("secret-in-backend-text")
    with pytest.raises(ProviderError) as caught:
        credentials.resolve_key("openai")
    assert "RuntimeError" in str(caught.value)
    assert "secret-in-backend-text" not in str(caught.value)
    assert caught.value.provider == "openai"


def test_a_missing_keyring_package_is_a_broken_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)
    with pytest.raises(ProviderError, match="not installed"):
        credentials.resolve_key("openai")


def test_store_key_saves_the_stripped_key(keyring: FakeKeyring) -> None:
    credentials.store_key("openai", "  sk-1 ")
    assert keyring.store == {(_SERVICE, "openai"): "sk-1"}


def test_store_key_refuses_an_empty_key(keyring: FakeKeyring) -> None:
    with pytest.raises(ValueError, match="empty key"):
        credentials.store_key("openai", "  ")
    assert keyring.store == {}


def test_store_key_reports_a_refusing_vault(keyring: FakeKeyring) -> None:
    keyring.fail_with = OSError("locked")
    with pytest.raises(ProviderError, match="OSError"):
        credentials.store_key("openai", "sk")


def test_delete_key_tells_removed_from_absent(keyring: FakeKeyring) -> None:
    assert credentials.delete_key("openai") is False
    keyring.store[(_SERVICE, "openai")] = "sk"
    assert credentials.delete_key("openai") is True
    assert keyring.store == {}


def test_programming_errors_are_raised_before_the_vault_is_touched(
    keyring: FakeKeyring,
) -> None:
    keyring.fail_with = RuntimeError("must not be reached")
    with pytest.raises(ValueError, match="Unknown keyring operation"):
        credentials._keyring_call("openai", "wipe")
    with pytest.raises(ValueError, match="needs a value"):
        credentials._keyring_call("openai", "set_password")


class LegacyKeyring:
    """Minimal keyring backend recording what it was asked to do."""

    def __init__(
        self, stored: dict[tuple[str, str], str] | None = None
    ) -> None:
        self.stored = dict(stored or {})
        self.calls: list[tuple[str, str, str]] = []
        self.raises: Exception | None = None

    def get_password(self, service: str, username: str) -> str | None:
        self.calls.append(("get", service, username))
        if self.raises is not None:
            raise self.raises
        return self.stored.get((service, username))

    def set_password(
        self, service: str, username: str, password: str
    ) -> None:
        self.calls.append(("set", service, username))
        if self.raises is not None:
            raise self.raises
        self.stored[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        self.calls.append(("delete", service, username))
        if self.raises is not None:
            raise self.raises
        del self.stored[(service, username)]


def install_legacy_keyring(
    monkeypatch: pytest.MonkeyPatch, fake: LegacyKeyring
) -> LegacyKeyring:
    module = types.ModuleType("keyring")
    errors = types.ModuleType("keyring.errors")
    errors.__dict__["KeyringError"] = KeyringError
    module.__dict__["errors"] = errors
    monkeypatch.setitem(sys.modules, "keyring.errors", errors)
    for name in ("get_password", "set_password", "delete_password"):
        setattr(module, name, getattr(fake, name))
    monkeypatch.setitem(sys.modules, "keyring", module)
    return fake


def test_adoption_is_a_noop_once_the_legacy_name_is_retired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The constant is documented as "empty until a rename lands" --
    # simulating that future state is the only way to reach the guard
    # without waiting for a real deprecation to land in this module.
    monkeypatch.setattr(credentials, "_LEGACY_SERVICE_NAMES", ())
    assert credentials.adopt_legacy_keys() == []


def test_adoption_is_a_noop_when_keyring_is_not_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = (
        __builtins__["__import__"]
        if isinstance(__builtins__, dict)
        else __builtins__.__import__
    )

    def fail(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "keyring":
            raise ImportError("No module named 'keyring'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "keyring", raising=False)
    monkeypatch.setattr("builtins.__import__", fail)
    assert credentials.adopt_legacy_keys() == []


def test_a_legacy_key_is_copied_verified_and_then_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = credentials._LEGACY_SERVICE_NAMES[0]
    fake = install_legacy_keyring(
        monkeypatch,
        LegacyKeyring(
            {
                (legacy, "anthropic"): SECRET,
                (legacy, "openai"): "an-old-openai-key",
                # openai already has a current-service key: running
                # this twice must not clobber a key entered since.
                (credentials.SERVICE_NAME, "openai"): "already-current",
            }
        ),
    )
    moved = credentials.adopt_legacy_keys()
    assert moved == ["anthropic"]
    assert fake.stored[(credentials.SERVICE_NAME, "anthropic")] == SECRET
    assert (legacy, "anthropic") not in fake.stored
    # Untouched: openai was skipped before its legacy key was even read.
    assert fake.stored[(credentials.SERVICE_NAME, "openai")] == (
        "already-current"
    )
    assert fake.stored[(legacy, "openai")] == "an-old-openai-key"


def test_a_locked_vault_on_the_new_service_check_skips_that_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = credentials._LEGACY_SERVICE_NAMES[0]
    fake = install_legacy_keyring(
        monkeypatch, LegacyKeyring({(legacy, "anthropic"): SECRET})
    )

    def raising_get(service: str, username: str) -> str | None:
        fake.calls.append(("get", service, username))
        if service == credentials.SERVICE_NAME:
            raise KeyringError("vault locked")
        return fake.stored.get((service, username))

    monkeypatch.setitem(
        sys.modules["keyring"].__dict__, "get_password", raising_get
    )
    moved = credentials.adopt_legacy_keys()
    assert moved == []
    # The legacy key survives untouched: the failure aborted this
    # provider's migration before the legacy side was ever inspected.
    assert fake.stored[(legacy, "anthropic")] == SECRET


def test_a_verification_mismatch_after_writing_skips_the_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = credentials._LEGACY_SERVICE_NAMES[0]
    fake = install_legacy_keyring(
        monkeypatch, LegacyKeyring({(legacy, "anthropic"): SECRET})
    )

    def flaky_get(service: str, username: str) -> str | None:
        fake.calls.append(("get", service, username))
        if service == credentials.SERVICE_NAME:
            # Always reads back as absent, even right after set_password
            # wrote it -- simulates a vault that silently drops a write.
            return None
        return fake.stored.get((service, username))

    monkeypatch.setitem(
        sys.modules["keyring"].__dict__, "get_password", flaky_get
    )
    moved = credentials.adopt_legacy_keys()
    assert moved == []
    # Never deleted: an unverified write must not cost the user their
    # only remaining copy of the key.
    assert fake.stored[(legacy, "anthropic")] == SECRET
    assert ("delete", legacy, "anthropic") not in fake.calls


def test_a_failure_reading_the_legacy_key_is_skipped_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = credentials._LEGACY_SERVICE_NAMES[0]
    fake = install_legacy_keyring(monkeypatch, LegacyKeyring())

    def flaky_get(service: str, username: str) -> str | None:
        fake.calls.append(("get", service, username))
        if service == legacy:
            raise KeyringError("legacy vault unavailable")
        return fake.stored.get((service, username))

    monkeypatch.setitem(
        sys.modules["keyring"].__dict__, "get_password", flaky_get
    )
    # Must not raise: a legacy-side failure is swallowed exactly like a
    # locked vault anywhere else in this best-effort migration.
    assert credentials.adopt_legacy_keys() == []


def test_a_non_keyring_failure_during_adoption_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = install_legacy_keyring(monkeypatch, LegacyKeyring())

    def broken_get(service: str, username: str) -> str | None:
        fake.calls.append(("get", service, username))
        raise RuntimeError("backend bug")

    monkeypatch.setitem(
        sys.modules["keyring"].__dict__, "get_password", broken_get
    )
    with pytest.raises(RuntimeError, match="backend bug"):
        credentials.adopt_legacy_keys()


def test_a_backend_that_fails_on_delete_is_reported(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    # delete_key reads first and deletes second. A failure on the second
    # call must not be reported as "there was nothing to delete".
    fake = LegacyKeyring({(credentials.SERVICE_NAME, "anthropic"): SECRET})
    install_legacy_keyring(monkeypatch, fake)

    original = fake.delete_password

    def failing(service: str, username: str) -> None:
        original(service, username)
        raise RuntimeError(f"vault locked while holding {SECRET}")

    monkeypatch.setitem(
        sys.modules["keyring"].__dict__, "delete_password", failing
    )
    with pytest.raises(ProviderError) as raised:
        credentials.delete_key("anthropic")
    assert SECRET not in str(raised.value)


def test_the_keys_move_with_the_service_name() -> None:
    # The docstring on SERVICE_NAME refuses a SILENT change -- one
    # that orphans every key with no error to say why. It does not
    # refuse an actual migration, and the instruction was that the
    # old identity disappear completely: a rename that leaves the
    # credential behind is a fossil with a story attached.
    assert credentials.SERVICE_NAME == "epy_draft"
    assert credentials._LEGACY_SERVICE_NAMES == ("epy_craft",)


def test_moving_twice_moves_nothing_the_second_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Idempotent by construction: a provider that already has a key
    # under the new name is skipped, so a second run cannot overwrite
    # a key entered since.
    import keyring

    vault = {(credentials.SERVICE_NAME, 'anthropic'): 'entered-since'}
    monkeypatch.setattr(
        keyring, 'get_password', lambda s, u: vault.get((s, u))
    )
    monkeypatch.setattr(
        keyring, 'set_password',
        lambda s, u, v: vault.__setitem__((s, u), v),
    )
    monkeypatch.setattr(
        keyring, 'delete_password', lambda s, u: vault.pop((s, u), None)
    )

    assert credentials.adopt_legacy_keys() == []
    assert vault[(credentials.SERVICE_NAME, 'anthropic')] == 'entered-since'


def test_the_key_is_copied_verified_and_only_then_deleted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The order is the whole design. Deleting before a verified read
    # is how a key is lost for good: the OS vault has no undo.
    import keyring

    vault = {('epy_old', 'anthropic'): 'sk-test'}
    order: list[str] = []

    monkeypatch.setattr(
        credentials, '_LEGACY_SERVICE_NAMES', ('epy_old',)
    )
    monkeypatch.setattr(
        keyring, 'get_password',
        lambda s, u: (order.append('get'), vault.get((s, u)))[1],
    )
    monkeypatch.setattr(
        keyring, 'set_password',
        lambda s, u, v: (order.append('set'),
                         vault.__setitem__((s, u), v))[0],
    )
    monkeypatch.setattr(
        keyring, 'delete_password',
        lambda s, u: (order.append('delete'),
                      vault.pop((s, u), None))[0],
    )

    moved = credentials.adopt_legacy_keys()

    assert moved == ['anthropic']
    assert vault[(credentials.SERVICE_NAME, 'anthropic')] == 'sk-test'
    assert ('epy_old', 'anthropic') not in vault
    assert order.index('set') < order.index('delete')
