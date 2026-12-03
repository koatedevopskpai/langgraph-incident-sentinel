"""Authentication, authorisation and approver-recording tests for the webhooks."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from src.api import create_app
from src.auth import IdentityProvider
from src.nodes import DiagnosisOutput
from tests.auth_support import (
    ALERT_ACTOR,
    ALERT_HEADERS,
    APPROVER_ACTOR,
    APPROVER_HEADERS,
    APPROVER_TOKEN,
    SECOND_APPROVER_ACTOR,
    SECOND_APPROVER_HEADERS,
    UNKNOWN_TOKEN,
    bearer,
    make_identity_provider,
)

SAFE_COMMAND = "kubectl rollout undo deployment/checkout-api"


def _wire_llm(mock_get_llm) -> None:
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value=DiagnosisOutput(
            hypothesis="OOMKilled after commit 9a4b2c1.",
            confidence_score=0.95,
            proposed_command=SAFE_COMMAND,
        )
    )
    mock_get_llm.return_value.with_structured_output.return_value = structured


def _client(app) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://sentinel.test")


def _app(identity: IdentityProvider | None = None):
    return create_app(MemorySaver(), identity=identity or make_identity_provider())


async def _open_incident(client: AsyncClient, incident_id: str) -> None:
    response = await client.post(
        "/webhooks/alert",
        json={"incident_id": incident_id, "alert_summary": "502 errors"},
        headers=ALERT_HEADERS,
    )
    assert response.status_code == 202
    assert response.json()["status"] == "paused"


# --- fail closed -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_endpoints_fail_closed_when_no_identities_are_configured():
    app = _app(IdentityProvider.from_entries([]))
    async with _client(app) as client:
        alert = await client.post(
            "/webhooks/alert",
            json={"incident_id": "i", "alert_summary": "s"},
            headers=ALERT_HEADERS,
        )
        approve = await client.post(
            "/webhooks/approve",
            json={"thread_id": "i", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )
        health = await client.get("/healthz")

    assert alert.status_code == 503
    assert approve.status_code == 503
    assert health.status_code == 200


# --- authentication --------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,body",
    [
        ("/webhooks/alert", {"incident_id": "i", "alert_summary": "s"}),
        ("/webhooks/approve", {"thread_id": "i", "decision": "yes"}),
    ],
)
@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer "},
        {"Authorization": f"Basic {APPROVER_TOKEN}"},
        {"Authorization": APPROVER_TOKEN},
        {"Authorization": f"Bearer {APPROVER_TOKEN} extra"},
        bearer(UNKNOWN_TOKEN),
        bearer(APPROVER_TOKEN + "x"),
    ],
)
async def test_missing_or_invalid_credentials_get_401_with_a_generic_body(path, body, headers):
    app = _app()
    async with _client(app) as client:
        response = await client.post(path, json=body, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {
        "detail": "Invalid or missing credentials.",
        "code": "invalid_credentials",
    }


@pytest.mark.asyncio
async def test_a_rejected_credential_leaks_nothing_about_why():
    app = _app()
    async with _client(app) as client:
        missing = await client.post(
            "/webhooks/approve", json={"thread_id": "i", "decision": "yes"}
        )
        wrong = await client.post(
            "/webhooks/approve",
            json={"thread_id": "i", "decision": "yes"},
            headers=bearer(UNKNOWN_TOKEN),
        )

    assert missing.json() == wrong.json()
    assert UNKNOWN_TOKEN not in wrong.text


# --- authorisation ---------------------------------------------------------------------


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_an_alert_source_cannot_approve_and_an_approver_cannot_raise_alerts(mock_get_llm):
    _wire_llm(mock_get_llm)
    app = _app()
    async with _client(app) as client:
        await _open_incident(client, "inc-roles-1")

        alert_source_approves = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-roles-1", "decision": "yes"},
            headers=ALERT_HEADERS,
        )
        approver_raises_alert = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-roles-2", "alert_summary": "s"},
            headers=APPROVER_HEADERS,
        )

    assert alert_source_approves.status_code == 403
    assert approver_raises_alert.status_code == 403


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_a_refused_approval_attempt_does_not_resume_the_incident(mock_get_llm):
    _wire_llm(mock_get_llm)
    app = _app()
    async with _client(app) as client:
        await _open_incident(client, "inc-refused-1")

        for headers in ({}, bearer(UNKNOWN_TOKEN), ALERT_HEADERS):
            refused = await client.post(
                "/webhooks/approve",
                json={"thread_id": "inc-refused-1", "decision": "yes"},
                headers=headers,
            )
            assert refused.status_code in (401, 403)

        replay = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-refused-1", "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )
        assert replay.json()["status"] == "paused"
        assert replay.json()["state"]["remediation_result"] is None

        approved = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-refused-1", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )

    assert approved.status_code == 202
    assert approved.json()["status"] == "completed"


# --- recording who did what ------------------------------------------------------------


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_the_requester_and_the_approver_are_recorded_from_the_credential(mock_get_llm):
    _wire_llm(mock_get_llm)
    app = _app()
    async with _client(app) as client:
        alert = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-record-1", "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )
        approval = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-record-1", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )

    assert alert.json()["state"]["requested_by"] == ALERT_ACTOR
    state = approval.json()["state"]
    assert state["requested_by"] == ALERT_ACTOR
    assert state["approved_by"] == APPROVER_ACTOR
    assert state["approval_outcome"] == "approved"
    assert state["remediation_result"].startswith("EXECUTED:")


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_identity_fields_in_the_request_body_cannot_spoof_the_record(mock_get_llm):
    _wire_llm(mock_get_llm)
    app = _app()
    async with _client(app) as client:
        await client.post(
            "/webhooks/alert",
            json={
                "incident_id": "inc-spoof-1",
                "alert_summary": "502 errors",
                "requested_by": "mallory",
            },
            headers=ALERT_HEADERS,
        )
        approval = await client.post(
            "/webhooks/approve",
            json={
                "thread_id": "inc-spoof-1",
                "decision": "yes",
                "approver": "mallory",
                "approved_by": "mallory",
            },
            headers=APPROVER_HEADERS,
        )

    state = approval.json()["state"]
    assert state["requested_by"] == ALERT_ACTOR
    assert state["approved_by"] == APPROVER_ACTOR


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_a_rejection_records_who_rejected_and_executes_nothing(mock_get_llm):
    _wire_llm(mock_get_llm)
    app = _app()
    async with _client(app) as client:
        await _open_incident(client, "inc-reject-1")
        response = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-reject-1", "decision": "no"},
            headers=SECOND_APPROVER_HEADERS,
        )

    state = response.json()["state"]
    assert state["approved_by"] == SECOND_APPROVER_ACTOR
    assert state["approval_outcome"] == "rejected"
    assert state["remediation_result"].startswith("ABORTED")


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_an_override_is_recorded_as_such_and_still_guardrail_validated(mock_get_llm):
    _wire_llm(mock_get_llm)
    app = _app()
    async with _client(app) as client:
        await _open_incident(client, "inc-override-ok")
        accepted = await client.post(
            "/webhooks/approve",
            json={
                "thread_id": "inc-override-ok",
                "decision": "kubectl scale deployment checkout-api --replicas=4",
            },
            headers=APPROVER_HEADERS,
        )
        await _open_incident(client, "inc-override-bad")
        blocked = await client.post(
            "/webhooks/approve",
            json={
                "thread_id": "inc-override-bad",
                "decision": "kubectl rollout undo deployment/checkout-api; id",
            },
            headers=APPROVER_HEADERS,
        )

    ok_state = accepted.json()["state"]
    assert ok_state["approval_outcome"] == "overridden"
    assert ok_state["approved_by"] == APPROVER_ACTOR
    assert ok_state["remediation_result"].startswith("EXECUTED:")

    bad_state = blocked.json()["state"]
    assert bad_state["approval_outcome"] == "blocked"
    assert bad_state["approved_by"] == APPROVER_ACTOR
    assert bad_state["remediation_result"].startswith("BLOCKED BY GUARDRAIL:")


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_a_second_approver_cannot_overwrite_the_first_record(mock_get_llm):
    _wire_llm(mock_get_llm)
    app = _app()
    async with _client(app) as client:
        await _open_incident(client, "inc-double-1")
        first = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-double-1", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )
        second = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-double-1", "decision": "no"},
            headers=SECOND_APPROVER_HEADERS,
        )
        replay = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-double-1", "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )

    assert first.status_code == 202
    assert second.status_code == 409
    assert replay.json()["state"]["approved_by"] == APPROVER_ACTOR
    assert replay.json()["state"]["approval_outcome"] == "approved"
