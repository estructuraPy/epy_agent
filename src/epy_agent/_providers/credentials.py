"""Where a provider's API key comes from, and where it never goes.

The cascade is environment variable, then OS keyring, then ``None``.
Environment first because that is how a key reaches a CI run or a
one-off shell session without being written to disk anywhere; the
keyring second because that is where an interactive user's key belongs;
``None`` last, and only as an honest report that no key is stored.

The keyring is deliberately *not* treated as "absent key" when it
fails. A locked Windows Credential Manager, a missing D-Bus session or
a backend raising on an unlocked-keyring prompt are all conditions the
user can fix, and reporting them as "no key configured" sends the user
to re-type a key that is already stored correctly.

No function here puts a key -- or anything a backend hands back with it
-- into an exception message. A backend is free to embed the secret in
its own error text, so only the exception *type* of a backend failure
is quoted, never its message.

The import of ``keyring`` sits inside the function that needs it. It
pulls in a backend chain that can touch D-Bus or the Windows credential
store at import time, and this package must stay cheap to import.
"""

from __future__ import annotations

import os
from typing import Any

from .._config._loader import require
from .errors import ProviderError

SERVICE_NAME = "epy_draft"
"""Keyring service name under which every provider key is stored.

Stable across releases: changing it orphans every key the user already
saved, with no error to tell them why the app suddenly asks again.

**It moves, and the keys move with it.** The rule above refuses a
SILENT change -- one that orphans every key with no error to say
why. It does not refuse an actual migration, and a rename that
leaves the credential behind is not a rename; it is a fossil with a
story attached. See :func:`adopt_legacy_keys`, which copies,
verifies, and only then deletes.
"""

_LEGACY_SERVICE_NAMES: tuple[str, ...] = ("epy_craft",)
"""Service names this application stored keys under before.

Empty until a rename lands. Read on the first key lookup after one, and
emptied again once a release has shipped with the migration in it.
"""


def adopt_legacy_keys() -> list[str]:
    """Move keys stored under a previous service name, once.

    The docstring on :data:`SERVICE_NAME` refuses a SILENT change -- one
    that orphans every key with no error to say why. It does not refuse
    an actual move, and a rename that leaves the credential behind is
    not a rename, it is a fossil with a story attached.

    Copy, verify, then delete, in that order: deleting before a verified
    read is how a key is lost for good, and the OS vault has no undo. A
    provider that already has a key under the new name is skipped, so
    running this twice cannot overwrite a key entered since.

    Returns:
        The provider ids whose key was moved, for a message to the user.
        Empty is the normal answer after the first run.
    """
    if not _LEGACY_SERVICE_NAMES:
        return []
    try:
        import keyring
    except ImportError:
        return []

    from .registry import list_providers

    moved: list[str] = []
    for provider_id in list_providers():
        try:
            if keyring.get_password(SERVICE_NAME, provider_id):
                continue
        except Exception:  # noqa: BLE001 - a locked vault is not a failure
            continue
        for legacy in _LEGACY_SERVICE_NAMES:
            try:
                secret = keyring.get_password(legacy, provider_id)
                if not secret:
                    continue
                keyring.set_password(SERVICE_NAME, provider_id, secret)
                # Verified before the delete, never after.
                if keyring.get_password(SERVICE_NAME, provider_id) != secret:
                    continue
                keyring.delete_password(legacy, provider_id)
                moved.append(provider_id)
                break
            except Exception:  # noqa: BLE001 - see above
                continue
    return moved

_NO_AUTH_SCHEME = "none"

_GET = "get_password"
_SET = "set_password"
_DELETE = "delete_password"


def _entry(provider_id: str) -> dict[str, Any]:
    """Return one provider's catalog entry.

    ``registry`` is imported here rather than at module scope because
    ``registry`` imports this module for :func:`resolve_key`; a
    module-level import in both directions is a cycle.

    Args:
        provider_id: Catalog id of the provider.

    Returns:
        The catalog entry.
    """
    from .registry import get_provider

    return get_provider(provider_id)


def requires_key(provider_id: str) -> bool:
    """Report whether this provider needs a credential at all.

    Args:
        provider_id: Catalog id of the provider.

    Returns:
        ``False`` for a provider whose catalog auth scheme is ``none``
        -- the local Ollama and llama.cpp servers -- and ``True``
        otherwise.
    """
    scheme = require(_entry(provider_id), "auth", "scheme")
    return str(scheme) != _NO_AUTH_SCHEME


def resolve_key(provider_id: str) -> str | None:
    """Find this provider's API key, or report that there is none.

    A provider that needs no credential short-circuits to ``None``
    before the environment is consulted. That is not a shortcut: the
    local providers declare ``env_var`` values such as ``OLLAMA_HOST``,
    which hold a base URL, and reading one as a key would put a URL in
    an authentication header.

    Args:
        provider_id: Catalog id of the provider.

    Returns:
        The key, or ``None`` when none is stored and none is needed.

    Raises:
        ProviderError: If the keyring backend is unusable. Reported
            rather than swallowed, because "the vault is locked" and
            "no key was ever saved" call for different actions from the
            user.
    """
    if not requires_key(provider_id):
        return None
    env_var = str(require(_entry(provider_id), "env_var"))
    from_env = os.environ.get(env_var)
    if from_env is not None and from_env.strip():
        return from_env.strip()
    stored = _keyring_call(provider_id, _GET)
    if stored is not None and stored.strip():
        return stored.strip()
    return None


def store_key(provider_id: str, key: str) -> None:
    """Save this provider's API key in the OS keyring.

    Args:
        provider_id: Catalog id of the provider.
        key: The credential to store.

    Raises:
        ValueError: If ``key`` is empty. The value is never echoed.
        ProviderError: If the keyring backend refuses the write.
    """
    if not key.strip():
        raise ValueError(
            f"Refusing to store an empty key for {provider_id!r}. Use "
            f"delete_key() to remove a stored credential."
        )
    _keyring_call(provider_id, _SET, key.strip())


def delete_key(provider_id: str) -> bool:
    """Remove this provider's API key from the OS keyring.

    Args:
        provider_id: Catalog id of the provider.

    Returns:
        ``True`` when a key was removed, ``False`` when there was none
        stored. The two are reported apart rather than collapsed so the
        caller can tell the user which of them happened.

    Raises:
        ProviderError: If the keyring backend is unusable.
    """
    if _keyring_call(provider_id, _GET) is None:
        return False
    _keyring_call(provider_id, _DELETE)
    return True


def _keyring_call(
    provider_id: str, operation: str, value: str | None = None
) -> str | None:
    """Run one keyring operation, turning backend failure into an error.

    Every backend exception is caught, rather than a curated list of
    them: the backends raise their own platform's errors -- pywin32,
    D-Bus, Keychain -- and a list written here would only ever be the
    ones seen so far. Only the exception type is quoted into the
    message, never the backend's own text, which is free to contain the
    secret it was handling.

    Args:
        provider_id: Catalog id of the provider, used as the keyring
            username under :data:`SERVICE_NAME`.
        operation: One of ``get_password``, ``set_password`` or
            ``delete_password``.
        value: The key, required for ``set_password``.

    Returns:
        The stored key for ``get_password``, otherwise ``None``.

    Raises:
        ValueError: If ``operation`` is unknown, or ``set_password`` is
            called with no value. Both are programming errors and are
            raised before any backend is touched, so they are never
            mistaken for a vault failure.
        ProviderError: If ``keyring`` is not installed, or the backend
            raises.
    """
    if operation not in (_GET, _SET, _DELETE):
        raise ValueError(f"Unknown keyring operation {operation!r}")
    if operation == _SET and value is None:
        raise ValueError("set_password needs a value to store")
    try:
        import keyring
    except ImportError as exc:
        raise ProviderError(
            "The 'keyring' package is not installed, so stored API keys "
            "cannot be read. It is a declared dependency of epy_draft; "
            "a missing one means a broken install.",
            provider=provider_id,
        ) from exc
    try:
        if operation == _GET:
            return keyring.get_password(SERVICE_NAME, provider_id)
        if operation == _SET:
            keyring.set_password(SERVICE_NAME, provider_id, str(value))
            return None
        keyring.delete_password(SERVICE_NAME, provider_id)
    except Exception as exc:
        raise ProviderError(
            f"The OS keyring refused a {operation} for {provider_id!r} "
            f"({type(exc).__name__}). The vault may be locked or its "
            f"backend unavailable; that is not the same as having no "
            f"key stored. The credential itself is never shown here.",
            provider=provider_id,
        ) from exc
    return None
