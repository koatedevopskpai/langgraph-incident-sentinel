"""Separation of duties, enforced in code at two layers.

Layer 1 (configuration): no identity, and no role, may hold both ``incident:open`` and
``incident:decide``. A misconfiguration stops the service at startup.

Layer 2 (action boundary): even if layer 1 were bypassed, the actor who opened an incident
cannot decide it. The check sits in the remediation node, immediately before anything is
recorded or executed, so it holds for every caller of the graph (API and CLI alike).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

import src.auth as auth
from src.api import create_app
from src.audit import DECISION_RECORDED, InMemoryAuditStore
from src.auth import (
    ALERTS,
    APPROVER,
    DECIDE_INCIDENT,
    OPEN_INCIDENT,
    CONFLICTING_PERMISSIONS,
    IdentityConfigError,
    IdentityProvider,
    Principal,
    hash_token,
    validate_role_table,
    _Entry,
)
from src.duties import SeparationOfDutiesError, ensure_distinct_actors
from src.errors import SEPARATION_OF_DUTIES as SEPARATION_CODE
from src.graph import build_graph
from src.nodes import DiagnosisOutput
from tests.auth_support import APPROVER_HEADERS, APPROVER_ACTOR, ALERT_ACTOR, make_identity_provider

SAFE_COMMAND = "kubectl rollout undo deployment/checkout-api"
TOKEN = "dual-role-token-" + "z" * 30


def _wire_llm(mock_get_llm) -> None:
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value=DiagnosisOutput(
            hypothesis="OOMKilled.", confidence_score=0.95, proposed_command=SAFE_COMMAND
        )
    )
    mock_get_llm.return_value.with_structured_output.return_value = structured


# --- layer 1: configuration -----------------------------------------------------------


def test_the_policy_names_open_and_decide_as_conflicting():
    assert frozenset({OPEN_INCIDENT, DECIDE_INCIDENT}) in CONFLICTING_PERMISSIONS


@pytest.mark.parametrize("roles", [[ALERTS], [APPROVER]])
def test_an_identity_with_a_single_role_is_accepted(roles):
    provider = IdentityProvider.from_entries(
        [{"actor_id": "x", "roles": roles, "token_sha256": hash_token(TOKEN)}]
    )
    assert provider.configured


@pytest.mark.parametrize("roles", [[ALERTS, APPROVER], [APPROVER, ALERTS]])
def test_an_identity_holding_both_duties_is_rejected_at_startup(roles):
    with pytest.raises(IdentityConfigError, match="separation of duties"):
        IdentityProvider.from_entries(
            [{"actor_id": "dual", "roles": roles, "token_sha256": hash_token(TOKEN)}]
        )


def test_the_rejection_names_the_identity_but_never_the_token():
    with pytest.raises(IdentityConfigError) as excinfo:
        IdentityProvider.from_entries(
            [{"actor_id": "dual", "roles": [ALERTS, APPROVER], "token_sha256": hash_token(TOKEN)}]
        )
    text = str(excinfo.value)
    assert "identity #1" in text
    assert TOKEN not in text and hash_token(TOKEN) not in text


def test_two_separate_identities_can_each_hold_one_duty():
    provider = IdentityProvider.from_entries(
        [
            {"actor_id": "monitor", "roles": [ALERTS], "token_sha256": hash_token("a" * 40)},
            {"actor_id": "alice", "roles": [APPROVER], "token_sha256": hash_token("b" * 40)},
        ]
    )
    assert provider.resolve("a" * 40).actor_id == "monitor"
    assert provider.resolve("b" * 40).actor_id == "alice"


def test_a_role_that_bundles_both_duties_is_refused_when_the_table_is_validated():
    bad = {"duty-lead": frozenset({OPEN_INCIDENT, DECIDE_INCIDENT})}
    with pytest.raises(RuntimeError, match="separation of duties"):
        validate_role_table(bad)


def test_a_role_with_an_unknown_permission_is_refused_when_the_table_is_validated():
    with pytest.raises(RuntimeError, match="unknown permission"):
        validate_role_table({"oops": frozenset({"incident:opne"})})


def test_the_shipped_role_table_passes_its_own_validation():
    validate_role_table(auth.ROLE_PERMISSIONS)


def test_the_token_generator_refuses_a_conflicting_role_pair(capsys):
    from scripts.generate_token import main

    assert main(["generate_token.py", "dual", "alerts,approver"]) == 2
    captured = capsys.readouterr()
    assert "separation of duties" in captured.err
    assert "Token (shown once" not in captured.out


# --- layer 2: the action boundary -----------------------------------------------------


def test_the_pure_check_refuses_the_same_actor_and_allows_different_ones():
    with pytest.raises(SeparationOfDutiesError):
        ensure_distinct_actors("alice", "alice")
    ensure_distinct_actors("monitor", "alice")


@pytest.mark.parametrize("requested_by", [None, ""])
def test_the_check_cannot_apply_when_the_opener_was_never_recorded(requested_by):
    ensure_distinct_actors(requested_by, "alice")  # no opener on record: nothing to compare


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_the_node_refuses_the_opener_and_the_incident_stays_decidable(
    mock_get_llm, mock_execute
):
    """The backstop for non-webhook callers. It must refuse *without* raising: after an
    exception LangGraph replays the refused resume value forever, so the incident could
    never be decided. Instead the node asks again and a different approver gets through."""
    _wire_llm(mock_get_llm)
    mock_execute.return_value = "EXECUTED"
    audit = InMemoryAuditStore()
    graph = build_graph(MemorySaver(), audit)
    config = {"configurable": {"thread_id": "inc-sod-1"}}

    async def drain(payload):
        async for _ in graph.astream(payload, config, stream_mode="updates"):
            pass

    await drain(
        {
            "incident_id": "inc-sod-1",
            "alert_summary": "502 errors",
            "findings": [],
            "iteration": 0,
            "guardrail_error": "",
            "requested_by": "alice",
        }
    )

    # The opener tries to decide: nothing raises, nothing runs, nothing is recorded.
    await drain(Command(resume={"decision": "yes", "approver": "alice"}))
    snapshot = await graph.aget_state(config)
    assert snapshot.next, "the incident must still be awaiting a decision"
    pending = snapshot.tasks[0].interrupts[0].value
    assert pending["refused"] == "separation_of_duties"
    assert pending["refused_actor"] == "alice"
    assert mock_execute.call_count == 0
    assert await audit.list_events("inc-sod-1") == []

    # The opener may try again; still refused, still decidable.
    await drain(Command(resume={"decision": "yes", "approver": "alice"}))
    assert (await graph.aget_state(config)).next
    assert mock_execute.call_count == 0

    # A different actor decides the same incident.
    await drain(Command(resume={"decision": "yes", "approver": "bob"}))
    final = await graph.aget_state(config)
    assert not final.next
    assert final.values["approved_by"] == "bob"
    rows = await audit.list_events("inc-sod-1")
    assert [(r["event_type"], r["actor_id"]) for r in rows] == [(DECISION_RECORDED, "bob")]
    mock_execute.assert_called_once()


def _dual_role_provider() -> IdentityProvider:
    """An identity holding both duties, built by bypassing the loader (simulating a bug or
    a future policy change) so layer 2 is tested on its own."""
    dual = Principal("dual.actor", frozenset({ALERTS, APPROVER}))
    return IdentityProvider([_Entry(dual, hash_token(TOKEN))])


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_through_the_api_the_opener_gets_403_and_a_different_approver_can_recover(
    mock_get_llm, mock_execute
):
    _wire_llm(mock_get_llm)
    mock_execute.return_value = "EXECUTED"
    audit = InMemoryAuditStore()
    # The dual-role identity (loader bypassed) plus the standard approver from the fixtures.
    standard = make_identity_provider()
    provider = IdentityProvider(list(_dual_role_provider()._entries) + list(standard._entries))
    app = create_app(MemorySaver(), identity=provider, audit=audit)
    dual_headers = {"Authorization": f"Bearer {TOKEN}"}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        opened = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-sod-2", "alert_summary": "502 errors"},
            headers=dual_headers,
        )
        assert opened.status_code == 202

        for _ in range(2):  # repeated attempts stay refused and change nothing
            refused = await client.post(
                "/webhooks/approve",
                json={"thread_id": "inc-sod-2", "decision": "yes"},
                headers=dual_headers,
            )
            assert refused.status_code == 403
            assert refused.json() == {
                "detail": "The actor who opened an incident cannot decide it.",
                "code": SEPARATION_CODE,
            }

        mock_execute.assert_not_called()
        assert [r["event_type"] for r in await audit.list_events("inc-sod-2")] == [
            "incident_opened"
        ]

        # A genuinely different approver recovers the incident.
        recovered = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-sod-2", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )

    assert recovered.status_code == 202
    assert recovered.json()["state"]["approved_by"] == APPROVER_ACTOR
    assert recovered.json()["state"]["requested_by"] == "dual.actor"
    mock_execute.assert_called_once()
    rows = await audit.list_events("inc-sod-2")
    assert [(r["event_type"], r["actor_id"]) for r in rows] == [
        ("incident_opened", "dual.actor"),
        (DECISION_RECORDED, APPROVER_ACTOR),
    ]


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_normal_two_identity_flow_is_unaffected(mock_get_llm, mock_execute):
    _wire_llm(mock_get_llm)
    mock_execute.return_value = "EXECUTED"
    from tests.auth_support import ALERT_HEADERS

    audit = InMemoryAuditStore()
    app = create_app(MemorySaver(), identity=make_identity_provider(), audit=audit)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
        await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-sod-3", "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )
        decided = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-sod-3", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )

    assert decided.status_code == 202
    state = decided.json()["state"]
    assert (state["requested_by"], state["approved_by"]) == (ALERT_ACTOR, APPROVER_ACTOR)


# --- the CLI ---------------------------------------------------------------------------


def test_the_cli_opens_incidents_as_a_simulated_alert_source_distinct_from_the_operator():
    from scripts.run_incident import SIMULATED_ALERT_SOURCE, _operator

    assert SIMULATED_ALERT_SOURCE != _operator()
    # Both must be valid audit actors.
    from src.audit import AuditEvent

    AuditEvent("incident_opened", "inc-cli", SIMULATED_ALERT_SOURCE)
    AuditEvent("incident_opened", "inc-cli", _operator())
