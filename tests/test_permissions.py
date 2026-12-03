"""Permission-based authorisation: endpoints check permissions, roles are bundles of them.

The behaviour of the existing ``alerts`` and ``approver`` roles must not change; these
tests add the guarantees that make future roles cheap and safe to introduce.
"""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

import src.auth as auth
from src.api import create_app
from src.auth import (
    ALERTS,
    APPROVER,
    DECIDE_INCIDENT,
    OPEN_INCIDENT,
    PERMISSIONS,
    ROLE_PERMISSIONS,
    IdentityConfigError,
    IdentityProvider,
    Principal,
    hash_token,
    require_permission,
)
from src.nodes import DiagnosisOutput
from tests.auth_support import ALERT_HEADERS, make_identity_provider

SAFE_COMMAND = "kubectl rollout undo deployment/checkout-api"


# --- the role -> permission table ------------------------------------------------------


def test_the_built_in_roles_grant_exactly_one_permission_each():
    assert ROLE_PERMISSIONS[ALERTS] == frozenset({OPEN_INCIDENT})
    assert ROLE_PERMISSIONS[APPROVER] == frozenset({DECIDE_INCIDENT})


def test_the_table_is_internally_consistent():
    granted = set()
    for role, permissions in ROLE_PERMISSIONS.items():
        assert permissions, f"role {role!r} grants nothing"
        assert permissions <= PERMISSIONS, f"role {role!r} grants an unknown permission"
        granted |= permissions
    assert granted == PERMISSIONS, "every permission must be reachable through some role"
    assert auth.ROLES == frozenset(ROLE_PERMISSIONS)


def test_the_table_cannot_be_mutated_at_runtime():
    with pytest.raises(TypeError):
        ROLE_PERMISSIONS["admin"] = frozenset({OPEN_INCIDENT})  # type: ignore[index]
    with pytest.raises(AttributeError):
        ROLE_PERMISSIONS[ALERTS].add(DECIDE_INCIDENT)  # type: ignore[attr-defined]


# --- principals ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "roles,expected",
    [
        ([], set()),
        ([ALERTS], {OPEN_INCIDENT}),
        ([APPROVER], {DECIDE_INCIDENT}),
        ([ALERTS, APPROVER], {OPEN_INCIDENT, DECIDE_INCIDENT}),
    ],
)
def test_a_principals_permissions_are_the_union_of_its_roles(roles, expected):
    principal = Principal("someone", frozenset(roles))
    assert principal.permissions == frozenset(expected)


def test_a_role_missing_from_the_table_grants_nothing():
    """Fail closed: a role that was removed from the table must not keep any access."""
    stale = Principal("someone", frozenset({"role-that-was-removed"}))
    assert stale.permissions == frozenset()
    assert not any(stale.has_permission(permission) for permission in PERMISSIONS)

    mixed = Principal("someone", frozenset({APPROVER, "role-that-was-removed"}))
    assert mixed.permissions == frozenset({DECIDE_INCIDENT})


def test_has_permission_reflects_the_roles_held():
    approver = Principal("alice", frozenset({APPROVER}))
    assert approver.has_permission(DECIDE_INCIDENT)
    assert not approver.has_permission(OPEN_INCIDENT)
    assert not approver.has_permission("incident:delete")


def test_identities_loaded_from_config_resolve_to_permissions():
    provider = IdentityProvider.from_entries(
        [{"actor_id": "alice", "roles": [APPROVER], "token_sha256": hash_token("t" * 40)}]
    )
    principal = provider.resolve("t" * 40)
    assert principal is not None
    assert principal.permissions == frozenset({DECIDE_INCIDENT})


# --- the dependency --------------------------------------------------------------------


def test_requiring_an_unknown_permission_fails_at_construction_not_at_request_time():
    with pytest.raises(ValueError, match="unknown permission"):
        require_permission("incident:opne")  # a typo must not silently deny (or allow) all


@pytest.mark.asyncio
async def test_a_refused_request_logs_the_permission_it_lacked(caplog):
    app = create_app(MemorySaver(), identity=make_identity_provider())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        with caplog.at_level(logging.WARNING, logger="sentinel.audit"):
            response = await client.post(
                "/webhooks/approve",
                json={"thread_id": "i", "decision": "yes"},
                headers=ALERT_HEADERS,
            )

    assert response.status_code == 403
    assert any(DECIDE_INCIDENT in record.getMessage() for record in caplog.records)
    assert DECIDE_INCIDENT not in response.text  # not disclosed to the caller


# --- flexibility: a new role is a table entry, not an endpoint change ------------------


def _wire_llm(mock_get_llm) -> None:
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value=DiagnosisOutput(
            hypothesis="OOMKilled.", confidence_score=0.95, proposed_command=SAFE_COMMAND
        )
    )
    mock_get_llm.return_value.with_structured_output.return_value = structured


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_a_new_role_needs_only_a_table_entry(mock_get_llm, monkeypatch):
    """A hypothetical ``night-approver`` role works with no endpoint changes: it can decide
    (like ``approver``) and, because it grants nothing else, cannot open incidents."""
    _wire_llm(mock_get_llm)
    extended = {**ROLE_PERMISSIONS, "night-approver": frozenset({DECIDE_INCIDENT})}
    monkeypatch.setattr(auth, "ROLE_PERMISSIONS", extended)
    monkeypatch.setattr(auth, "ROLES", frozenset(extended))

    token = "night-approver-token-" + "x" * 30
    night = IdentityProvider.from_entries(
        [{"actor_id": "nora", "roles": ["night-approver"], "token_sha256": hash_token(token)}]
    )
    night_headers = {"Authorization": f"Bearer {token}"}

    # An alert source (from the standard fixtures) opens; the new role decides.
    providers = IdentityProvider(
        list(make_identity_provider()._entries) + list(night._entries)
    )
    app = create_app(MemorySaver(), identity=providers)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        opened = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-night", "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )
        cannot_open = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-night-2", "alert_summary": "502 errors"},
            headers=night_headers,
        )
        decided = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-night", "decision": "yes"},
            headers=night_headers,
        )

    assert opened.status_code == 202
    assert cannot_open.status_code == 403
    assert decided.status_code == 202
    assert decided.json()["state"]["approved_by"] == "nora"


def test_a_role_that_is_not_in_the_table_is_still_rejected_at_startup():
    with pytest.raises(IdentityConfigError, match="unknown role"):
        IdentityProvider.from_entries(
            [{"actor_id": "x", "roles": ["duty-lead"], "token_sha256": hash_token("t" * 40)}]
        )
