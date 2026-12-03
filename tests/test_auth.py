"""Unit tests for identity loading and bearer-token resolution."""

import json

import pytest

from src.auth import (
    ALERTS,
    APPROVER,
    IdentityConfigError,
    IdentityProvider,
    hash_token,
    identity_from_env,
    parse_bearer,
)

TOKEN = "a-reasonably-long-random-token-value-0123456789"


def _entry(**overrides):
    entry = {
        "actor_id": "alice",
        "roles": [APPROVER],
        "token_sha256": hash_token(TOKEN),
    }
    entry.update(overrides)
    return entry


def test_hash_token_is_a_stable_sha256_hex_digest():
    digest = hash_token(TOKEN)
    assert digest == hash_token(TOKEN)
    assert len(digest) == 64
    assert int(digest, 16) >= 0
    assert TOKEN not in digest


def test_resolve_returns_the_matching_principal_only():
    provider = IdentityProvider.from_entries([_entry()])
    principal = provider.resolve(TOKEN)
    assert principal is not None
    assert principal.actor_id == "alice"
    assert principal.roles == frozenset({APPROVER})
    assert provider.resolve(TOKEN + "x") is None
    assert provider.resolve("") is None


def test_an_empty_provider_is_not_configured_and_resolves_nothing():
    provider = IdentityProvider.from_entries([])
    assert provider.configured is False
    assert provider.resolve(TOKEN) is None


def test_a_provider_with_identities_is_configured():
    assert IdentityProvider.from_entries([_entry()]).configured is True


@pytest.mark.parametrize(
    "header,expected",
    [
        (f"Bearer {TOKEN}", TOKEN),
        (f"bearer {TOKEN}", TOKEN),
        (f"BEARER {TOKEN}", TOKEN),
        (None, None),
        ("", None),
        ("Bearer", None),
        ("Bearer ", None),
        (f"Basic {TOKEN}", None),
        (TOKEN, None),
        (f"Bearer {TOKEN} extra", None),
        ("Bearer " + "x" * 600, None),
    ],
)
def test_parse_bearer_accepts_only_a_single_well_formed_token(header, expected):
    assert parse_bearer(header) == expected


@pytest.mark.parametrize(
    "mutation,message",
    [
        ({"roles": ["admin"]}, "role"),
        ({"roles": []}, "role"),
        ({"roles": "approver"}, "role"),
        ({"token_sha256": "not-hex"}, "token_sha256"),
        ({"token_sha256": "ab" * 10}, "token_sha256"),
        ({"token_sha256": TOKEN}, "token_sha256"),
        ({"actor_id": ""}, "actor_id"),
        ({"actor_id": "has space"}, "actor_id"),
        ({"actor_id": "x" * 100}, "actor_id"),
        ({"extra": "field"}, "unexpected"),
    ],
)
def test_malformed_identity_entries_are_rejected_at_startup(mutation, message):
    with pytest.raises(IdentityConfigError, match=message):
        IdentityProvider.from_entries([_entry(**mutation)])


def test_duplicate_actor_ids_are_rejected():
    with pytest.raises(IdentityConfigError, match="duplicate actor_id"):
        IdentityProvider.from_entries(
            [_entry(), _entry(token_sha256=hash_token("another-token-value-xxxxxxxxxxxxxxx"))]
        )


def test_duplicate_tokens_are_rejected():
    with pytest.raises(IdentityConfigError, match="duplicate token"):
        IdentityProvider.from_entries([_entry(), _entry(actor_id="bob")])


def test_alerts_and_approver_roles_can_no_longer_be_combined():
    """Separation of duties: opening and deciding must be held by different identities."""
    with pytest.raises(IdentityConfigError, match="separation of duties"):
        IdentityProvider.from_entries([_entry(roles=[ALERTS, APPROVER])])


def test_identity_from_env_is_empty_and_unconfigured_when_unset():
    provider = identity_from_env({})
    assert provider.configured is False


def test_identity_from_env_loads_json():
    provider = identity_from_env({"SENTINEL_IDENTITIES": json.dumps([_entry()])})
    assert provider.configured is True
    assert provider.resolve(TOKEN) is not None


@pytest.mark.parametrize("raw", ["not json", "{}", '"text"', "[1]", "[null]"])
def test_identity_from_env_rejects_malformed_json_shapes(raw):
    with pytest.raises(IdentityConfigError):
        identity_from_env({"SENTINEL_IDENTITIES": raw})


def test_config_errors_never_include_token_digests_or_tokens():
    with pytest.raises(IdentityConfigError) as excinfo:
        IdentityProvider.from_entries([_entry(roles=["admin"])])
    text = str(excinfo.value)
    assert TOKEN not in text
    assert hash_token(TOKEN) not in text
