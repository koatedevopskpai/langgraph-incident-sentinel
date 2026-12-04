"""Approval expiry: a proposal can only be approved inside its window.

The deadline is stamped once when the incident reaches the approval step, is enforced in
the remediation node (so every caller is covered), and a late decision is refused, audited
and closes the incident with the outcome ``expired``.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from src.api import create_app
from src.audit import DECISION_RECORDED, AuditError, InMemoryAuditStore
from src.errors import APPROVAL_EXPIRED
from src.expiry import (
    DEFAULT_TTL_SECONDS,
    MAX_TTL_SECONDS,
    MIN_TTL_SECONDS,
    ApprovalTtlError,
    is_expired,
    ttl_from_env,
    validate_ttl,
)
from src.nodes import DiagnosisOutput, make_remediation_node
from tests.auth_support import (
    ALERT_HEADERS,
    APPROVER_ACTOR,
    APPROVER_HEADERS,
    SECOND_APPROVER_ACTOR,
    SECOND_APPROVER_HEADERS,
    make_identity_provider,
)

SAFE_COMMAND = "kubectl rollout undo deployment/checkout-api"
START = 1_800_000_000.0
TTL = 600


class FakeClock:
    def __init__(self, now: float = START) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _wire_llm(mock_get_llm) -> None:
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value=DiagnosisOutput(
            hypothesis="OOMKilled.", confidence_score=0.95, proposed_command=SAFE_COMMAND
        )
    )
    mock_get_llm.return_value.with_structured_output.return_value = structured


def _app(clock: FakeClock, audit: InMemoryAuditStore | None = None):
    audit = audit or InMemoryAuditStore()
    app = create_app(
        MemorySaver(),
        identity=make_identity_provider(),
        audit=audit,
        approval_ttl=TTL,
        clock=clock,
    )
    return app, audit


async def _open(client, incident_id: str):
    return await client.post(
        "/webhooks/alert",
        json={"incident_id": incident_id, "alert_summary": "502 errors"},
        headers=ALERT_HEADERS,
    )


async def _decide(client, incident_id: str, decision: str = "yes", headers=APPROVER_HEADERS):
    return await client.post(
        "/webhooks/approve",
        json={"thread_id": incident_id, "decision": decision},
        headers=headers,
    )


# --- configuration --------------------------------------------------------------------


def test_the_default_window_is_one_hour_and_the_environment_can_change_it():
    assert ttl_from_env({}) == DEFAULT_TTL_SECONDS == 3600
    assert ttl_from_env({"SENTINEL_APPROVAL_TTL_SECONDS": "  "}) == DEFAULT_TTL_SECONDS
    assert ttl_from_env({"SENTINEL_APPROVAL_TTL_SECONDS": " 900 "}) == 900


@pytest.mark.parametrize(
    "value", ["abc", "1.5", "0", "-5", str(MIN_TTL_SECONDS - 1), str(MAX_TTL_SECONDS + 1)]
)
def test_an_unusable_window_stops_the_service(value):
    with pytest.raises(ApprovalTtlError) as excinfo:
        ttl_from_env({"SENTINEL_APPROVAL_TTL_SECONDS": value})
    assert excinfo.value.args  # a message, never the raw environment value


@pytest.mark.parametrize("value", [True, 1.5, "600", None, MIN_TTL_SECONDS - 1])
def test_validate_ttl_rejects_non_integers_and_out_of_range_values(value):
    with pytest.raises(ApprovalTtlError):
        validate_ttl(value)


def test_the_error_does_not_echo_a_malformed_value():
    with pytest.raises(ApprovalTtlError) as excinfo:
        ttl_from_env({"SENTINEL_APPROVAL_TTL_SECONDS": "secret-looking-text"})
    assert "secret-looking-text" not in str(excinfo.value)


def test_the_deadline_itself_counts_as_expired():
    assert not is_expired(100.0, 99.999)
    assert is_expired(100.0, 100.0)
    assert is_expired(100.0, 101.0)
    assert not is_expired(None, 10**12)  # no deadline recorded: cannot expire


# --- through the webhooks ---------------------------------------------------------------


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_the_deadline_is_stamped_once_and_shown_to_the_caller(mock_get_llm, mock_execute):
    _wire_llm(mock_get_llm)
    clock = FakeClock()
    app, _ = _app(clock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        opened = await _open(client, "inc-exp-1")

    body = opened.json()
    assert body["status"] == "paused"
    assert body["state"]["approval_expires_at"] == "2027-01-15T08:10:00+00:00"
    assert body["interrupt"]["expires_at"] == "2027-01-15T08:10:00+00:00"


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_a_decision_inside_the_window_runs_and_is_recorded_as_approved(
    mock_get_llm, mock_execute
):
    _wire_llm(mock_get_llm)
    mock_execute.return_value = "EXECUTED"
    clock = FakeClock()
    app, audit = _app(clock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        await _open(client, "inc-exp-2")
        clock.now = START + TTL - 1
        response = await _decide(client, "inc-exp-2")

    assert response.status_code == 202
    assert response.json()["state"]["approval_outcome"] == "approved"
    mock_execute.assert_called_once()
    rows = await audit.list_events("inc-exp-2")
    assert [r["outcome"] for r in rows if r["event_type"] == DECISION_RECORDED] == ["approved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("late_by", [0, 1, 86_400])
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_a_late_decision_is_refused_audited_and_closes_the_incident(
    mock_get_llm, mock_execute, late_by
):
    _wire_llm(mock_get_llm)
    clock = FakeClock()
    app, audit = _app(clock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        await _open(client, "inc-exp-3")
        clock.now = START + TTL + late_by
        late = await _decide(client, "inc-exp-3")
        again = await _decide(client, "inc-exp-3", headers=SECOND_APPROVER_HEADERS)

    assert late.status_code == 409
    assert late.json()["code"] == APPROVAL_EXPIRED
    assert "inc-exp-3" in late.json()["detail"]
    mock_execute.assert_not_called()

    # The incident is closed: it cannot be resurrected by a second approver.
    assert again.status_code == 409
    assert again.json()["code"] == "incident_not_awaiting_approval"
    mock_execute.assert_not_called()

    rows = await audit.list_events("inc-exp-3")
    decisions = [(r["actor_id"], r["outcome"], r["command"]) for r in rows[1:]]
    assert decisions == [(APPROVER_ACTOR, "expired", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["no", "kubectl delete pod web-1"])
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_expiry_applies_to_rejections_and_overrides_too(mock_get_llm, mock_execute, decision):
    """Whatever was decided, a late answer is an expired incident, and an override command
    typed after the window is never executed."""
    _wire_llm(mock_get_llm)
    clock = FakeClock()
    app, audit = _app(clock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        await _open(client, "inc-exp-4")
        clock.now = START + TTL + 5
        late = await _decide(client, "inc-exp-4", decision)

    assert late.status_code == 409 and late.json()["code"] == APPROVAL_EXPIRED
    mock_execute.assert_not_called()
    rows = await audit.list_events("inc-exp-4")
    assert [r["outcome"] for r in rows[1:]] == ["expired"]


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_a_refused_attempt_does_not_move_or_restart_the_window(mock_get_llm, mock_execute):
    """Time passes between attempts: the window is measured from when the proposal was
    made, not from the latest attempt, so retrying cannot keep an incident alive."""
    _wire_llm(mock_get_llm)
    mock_execute.return_value = "EXECUTED"
    clock = FakeClock()
    app, _ = _app(clock)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        opened = await _open(client, "inc-exp-5")
        deadline = opened.json()["state"]["approval_expires_at"]
        # The alert source cannot decide, but its failed attempt must not touch the deadline.
        clock.now = START + TTL - 10
        denied = await _decide(client, "inc-exp-5", headers=ALERT_HEADERS)
        assert denied.status_code == 403
        replay = await _open(client, "inc-exp-5")
        assert replay.json()["state"]["approval_expires_at"] == deadline
        clock.now = START + TTL + 1
        late = await _decide(client, "inc-exp-5")

    assert late.status_code == 409 and late.json()["code"] == APPROVAL_EXPIRED
    mock_execute.assert_not_called()


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_the_opener_is_refused_before_expiry_is_considered(mock_get_llm, mock_execute):
    """Separation of duties comes first: the opener cannot close an incident as expired
    either. A different approver still gets the (expired) answer."""
    _wire_llm(mock_get_llm)
    clock = FakeClock()
    audit = InMemoryAuditStore()
    # An identity allowed to open and decide, built by bypassing the loader (layer 1).
    from src.auth import ALERTS, APPROVER, IdentityProvider, Principal, _Entry, hash_token

    token = "dual-role-token-" + "q" * 30
    dual = IdentityProvider([_Entry(Principal("dual.actor", frozenset({ALERTS, APPROVER})), hash_token(token))])
    standard = make_identity_provider()
    provider = IdentityProvider(list(dual._entries) + list(standard._entries))
    app = create_app(MemorySaver(), identity=provider, audit=audit, approval_ttl=TTL, clock=clock)
    dual_headers = {"Authorization": f"Bearer {token}"}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-exp-6", "alert_summary": "502 errors"},
            headers=dual_headers,
        )
        clock.now = START + TTL + 60
        opener = await _decide(client, "inc-exp-6", headers=dual_headers)
        other = await _decide(client, "inc-exp-6", headers=SECOND_APPROVER_HEADERS)

    assert opener.status_code == 403 and opener.json()["code"] == "separation_of_duties"
    assert other.status_code == 409 and other.json()["code"] == APPROVAL_EXPIRED
    rows = await audit.list_events("inc-exp-6")
    assert [(r["actor_id"], r["outcome"]) for r in rows[1:]] == [(SECOND_APPROVER_ACTOR, "expired")]


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_if_the_expiry_cannot_be_audited_the_caller_can_retry_and_nothing_ran(
    mock_get_llm, mock_execute
):
    _wire_llm(mock_get_llm)
    clock = FakeClock()
    audit = InMemoryAuditStore()
    app, _ = _app(clock, audit)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        await _open(client, "inc-exp-7")
        clock.now = START + TTL + 1
        with patch.object(audit, "record", AsyncMock(side_effect=AuditError("down"))):
            failed = await _decide(client, "inc-exp-7")
        retried = await _decide(client, "inc-exp-7")

    assert failed.status_code == 503 and failed.json()["code"] == "audit_unavailable"
    assert retried.status_code == 409 and retried.json()["code"] == APPROVAL_EXPIRED
    mock_execute.assert_not_called()


# --- the node on its own (the action boundary for non-webhook callers) -----------------------


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.interrupt")
async def test_a_checkpoint_paused_before_expiry_existed_is_not_stranded(mock_interrupt, mock_execute):
    """No deadline on record means nothing to compare: the decision goes through (with a
    warning) instead of turning a deployment into an outage for a live incident."""
    mock_interrupt.return_value = {"decision": "yes", "approver": "alice.oncall"}
    mock_execute.return_value = "EXECUTED"
    audit = InMemoryAuditStore()
    node = make_remediation_node(audit, clock=FakeClock(START * 10))

    result = await node(
        {
            "incident_id": "inc-legacy",
            "alert_summary": "502s",
            "hypothesis": "OOM",
            "confidence_score": 0.9,
            "proposed_command": SAFE_COMMAND,
            "requested_by": "monitor",
        }
    )

    assert result["approval_outcome"] == "approved"
    mock_execute.assert_called_once()


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.interrupt")
async def test_the_node_refuses_a_late_decision_without_a_webhook(mock_interrupt, mock_execute):
    mock_interrupt.return_value = {"decision": "yes", "approver": "alice.oncall"}
    audit = InMemoryAuditStore()
    node = make_remediation_node(audit, clock=FakeClock(START + TTL))

    result = await node(
        {
            "incident_id": "inc-cli",
            "alert_summary": "502s",
            "hypothesis": "OOM",
            "confidence_score": 0.9,
            "proposed_command": SAFE_COMMAND,
            "requested_by": "cli.simulated-alert",
            "approval_expires_at": START + TTL,
        }
    )

    assert result["approval_outcome"] == "expired"
    assert result["remediation_result"].startswith("EXPIRED")
    mock_execute.assert_not_called()
