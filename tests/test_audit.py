"""Unit tests for audit events and the offline audit stores."""

import logging

import pytest

from src.audit import (
    DECISION_RECORDED,
    INCIDENT_OPENED,
    MAX_COMMAND_LENGTH,
    AuditEvent,
    InMemoryAuditStore,
    LogAuditStore,
)


def _decision(**overrides) -> AuditEvent:
    values = dict(
        event_type=DECISION_RECORDED,
        incident_id="inc-1",
        actor_id="alice.oncall",
        outcome="approved",
        command="kubectl rollout undo deployment/checkout-api",
    )
    values.update(overrides)
    return AuditEvent(**values)


def test_an_opened_event_carries_no_outcome_or_command():
    event = AuditEvent(INCIDENT_OPENED, "inc-1", "pagerduty-webhook")
    assert event.outcome is None and event.command is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"event_type": "something_else"},
        {"incident_id": ""},
        {"incident_id": "x" * 201},
        {"actor_id": ""},
        {"actor_id": "has space"},
        {"actor_id": "line\nbreak"},
        {"outcome": None},
        {"outcome": "maybe"},
    ],
)
def test_invalid_decision_events_are_rejected(overrides):
    with pytest.raises(ValueError):
        _decision(**overrides)


def test_an_opened_event_with_an_outcome_is_rejected():
    with pytest.raises(ValueError):
        AuditEvent(INCIDENT_OPENED, "inc-1", "pagerduty-webhook", outcome="approved")


def test_long_commands_are_truncated_not_rejected():
    event = _decision(command="kubectl " + "x" * 1000)
    assert len(event.command) == MAX_COMMAND_LENGTH


@pytest.mark.asyncio
async def test_the_in_memory_store_keeps_events_in_order_per_incident():
    store = InMemoryAuditStore()
    await store.record(AuditEvent(INCIDENT_OPENED, "inc-1", "pagerduty-webhook"))
    await store.record(AuditEvent(INCIDENT_OPENED, "inc-2", "pagerduty-webhook"))
    await store.record(_decision())

    rows = await store.list_events("inc-1")
    assert [row["event_type"] for row in rows] == [INCIDENT_OPENED, DECISION_RECORDED]
    assert rows[0]["id"] < rows[1]["id"]
    assert rows[1]["actor_id"] == "alice.oncall"
    assert rows[1]["outcome"] == "approved"
    assert await store.list_events("unknown") == []


@pytest.mark.asyncio
async def test_the_log_store_writes_one_escaped_line_per_event(caplog):
    store = LogAuditStore()
    with caplog.at_level(logging.INFO, logger="sentinel.audit"):
        await store.record(_decision(command="kubectl scale x\nFORGED line", incident_id="inc-1"))

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "\n" not in message
    assert "\\n" in message
    assert "alice.oncall" in message


@pytest.mark.asyncio
async def test_the_log_store_cannot_list_events():
    assert await LogAuditStore().list_events("inc-1") == []
