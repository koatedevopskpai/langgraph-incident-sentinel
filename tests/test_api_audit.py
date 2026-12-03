"""The audit trail through the webhooks: write-ahead, fail-closed, and attributable."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from src.api import create_app
from src.audit import (
    DECISION_RECORDED,
    INCIDENT_OPENED,
    AuditError,
    AuditEvent,
    InMemoryAuditStore,
)
from src.nodes import DiagnosisOutput
from tests.auth_support import (
    ALERT_ACTOR,
    ALERT_HEADERS,
    APPROVER_ACTOR,
    APPROVER_HEADERS,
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


class FlakyAuditStore(InMemoryAuditStore):
    """Fails the first ``failures`` writes, as an unreachable database would."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.attempts = 0

    async def record(self, event: AuditEvent) -> None:
        self.attempts += 1
        if self.failures > 0:
            self.failures -= 1
            raise AuditError("audit store unavailable")
        await super().record(event)


def _app(audit: InMemoryAuditStore):
    return create_app(MemorySaver(), identity=make_identity_provider(), audit=audit)


async def _alert(client, incident_id):
    return await client.post(
        "/webhooks/alert",
        json={"incident_id": incident_id, "alert_summary": "502 errors"},
        headers=ALERT_HEADERS,
    )


async def _decide(client, incident_id, decision, headers=APPROVER_HEADERS):
    return await client.post(
        "/webhooks/approve",
        json={"thread_id": incident_id, "decision": decision},
        headers=headers,
    )


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_opening_an_incident_records_who_raised_it_once(mock_get_llm):
    _wire_llm(mock_get_llm)
    audit = InMemoryAuditStore()
    async with _client(_app(audit)) as client:
        await _alert(client, "inc-a1")
        await _alert(client, "inc-a1")  # replay must not add a second row

    rows = await audit.list_events("inc-a1")
    assert [(r["event_type"], r["actor_id"]) for r in rows] == [(INCIDENT_OPENED, ALERT_ACTOR)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision,outcome,command",
    [
        ("yes", "approved", SAFE_COMMAND),
        ("no", "rejected", None),
        ("kubectl scale deployment checkout-api --replicas=4", "overridden",
         "kubectl scale deployment checkout-api --replicas=4"),
        ("kubectl rollout undo deployment/checkout-api; id", "blocked",
         "kubectl rollout undo deployment/checkout-api; id"),
    ],
)
@patch("src.nodes.get_llm")
async def test_every_decision_is_recorded_with_actor_outcome_and_command(
    mock_get_llm, decision, outcome, command
):
    _wire_llm(mock_get_llm)
    audit = InMemoryAuditStore()
    async with _client(_app(audit)) as client:
        await _alert(client, "inc-d1")
        response = await _decide(client, "inc-d1", decision)
        assert response.status_code == 202

    rows = await audit.list_events("inc-d1")
    assert [r["event_type"] for r in rows] == [INCIDENT_OPENED, DECISION_RECORDED]
    row = rows[-1]
    assert row["actor_id"] == APPROVER_ACTOR
    assert row["outcome"] == outcome
    assert row["command"] == command


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_refused_requests_write_nothing(mock_get_llm):
    _wire_llm(mock_get_llm)
    audit = InMemoryAuditStore()
    async with _client(_app(audit)) as client:
        await _alert(client, "inc-r1")
        before = len(await audit.list_events("inc-r1"))
        for headers in ({}, bearer(UNKNOWN_TOKEN), ALERT_HEADERS):
            refused = await _decide(client, "inc-r1", "yes", headers=headers)
            assert refused.status_code in (401, 403)

    assert len(await audit.list_events("inc-r1")) == before


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_the_decision_is_recorded_before_the_command_runs(mock_get_llm, mock_execute):
    _wire_llm(mock_get_llm)
    audit = InMemoryAuditStore()
    seen_at_execution: list[int] = []

    async def execute(command: str) -> str:
        rows = await audit.list_events("inc-w1")
        seen_at_execution.append(sum(r["event_type"] == DECISION_RECORDED for r in rows))
        return f"EXECUTED: `{command}`"

    mock_execute.side_effect = execute
    async with _client(_app(audit)) as client:
        await _alert(client, "inc-w1")
        await _decide(client, "inc-w1", "yes")

    assert seen_at_execution == [1]


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_if_the_audit_write_fails_nothing_executes_and_the_decision_can_be_retried(
    mock_get_llm, mock_execute
):
    _wire_llm(mock_get_llm)
    mock_execute.return_value = f"EXECUTED: `{SAFE_COMMAND}`"
    audit = FlakyAuditStore(failures=0)
    async with _client(_app(audit)) as client:
        await _alert(client, "inc-f1")
        audit.failures = 1  # the decision write will fail once

        failed = await _decide(client, "inc-f1", "yes")
        assert failed.status_code == 503
        assert failed.json() == {
            "detail": "Audit store unavailable; the decision was not applied.",
            "code": "audit_unavailable",
        }
        mock_execute.assert_not_called()

        still_open = await _alert(client, "inc-f1")
        assert still_open.json()["status"] == "paused"
        assert still_open.json()["state"]["remediation_result"] is None

        retried = await _decide(client, "inc-f1", "yes")
        assert retried.status_code == 202
        assert retried.json()["state"]["approved_by"] == APPROVER_ACTOR
        mock_execute.assert_called_once()

    decisions = [r for r in await audit.list_events("inc-f1") if r["event_type"] == DECISION_RECORDED]
    assert len(decisions) == 1


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_if_the_audit_write_fails_the_incident_is_not_opened(mock_get_llm):
    _wire_llm(mock_get_llm)
    audit = FlakyAuditStore(failures=1)
    async with _client(_app(audit)) as client:
        failed = await _alert(client, "inc-o1")
        assert failed.status_code == 503

        retried = await _alert(client, "inc-o1")
        assert retried.status_code == 202
        assert retried.json()["status"] == "paused"

    rows = await audit.list_events("inc-o1")
    assert [r["event_type"] for r in rows] == [INCIDENT_OPENED]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "incident_id",
    ["", "has\nnewline", "nul\x00byte", "tab\there", "x" * 201],
)
async def test_malformed_incident_ids_are_rejected_before_anything_is_recorded(incident_id):
    audit = InMemoryAuditStore()
    async with _client(_app(audit)) as client:
        alert = await client.post(
            "/webhooks/alert",
            json={"incident_id": incident_id, "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )
        approval = await client.post(
            "/webhooks/approve",
            json={"thread_id": incident_id, "decision": "yes"},
            headers=APPROVER_HEADERS,
        )

    assert alert.status_code == 422
    assert approval.status_code == 422
    assert audit._rows == []
