"""PostgreSQL audit table tests.

The integration tests run only when ``SENTINEL_TEST_DATABASE_URL`` points at a disposable
database (CI provides one). The table is append-only by design, so these tests never try
to clean it up: use a throwaway database.
"""

import asyncio
import os
import sys
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import psycopg
import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from src.api import create_app
from src.audit import (
    DECISION_RECORDED,
    INCIDENT_OPENED,
    AuditError,
    AuditEvent,
    PostgresAuditStore,
)
from src.nodes import DiagnosisOutput
from tests.auth_support import (
    ALERT_ACTOR,
    ALERT_HEADERS,
    APPROVER_ACTOR,
    APPROVER_HEADERS,
    make_identity_provider,
)

DSN = os.environ.get("SENTINEL_TEST_DATABASE_URL")
needs_database = pytest.mark.skipif(
    not DSN, reason="set SENTINEL_TEST_DATABASE_URL to a disposable PostgreSQL database"
)


def run(coro):
    """Run a coroutine on a loop psycopg's async driver supports (not Windows' Proactor)."""
    factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    with asyncio.Runner(loop_factory=factory) as runner:
        return runner.run(coro)


def _incident() -> str:
    return f"inc-{uuid.uuid4().hex[:12]}"


async def _with_store(body):
    async with PostgresAuditStore(DSN) as store:
        await store.setup()
        return await body(store)


@needs_database
def test_setup_is_idempotent():
    async def body(store):
        await store.setup()
        await store.setup()

    run(_with_store(body))


@needs_database
def test_events_round_trip_in_order():
    incident = _incident()

    async def body(store):
        await store.record(AuditEvent(INCIDENT_OPENED, incident, "pagerduty-webhook"))
        await store.record(
            AuditEvent(
                DECISION_RECORDED,
                incident,
                "alice.oncall",
                outcome="overridden",
                command="kubectl scale deployment checkout-api --replicas=4",
            )
        )
        return await store.list_events(incident)

    rows = run(_with_store(body))
    assert [r["event_type"] for r in rows] == [INCIDENT_OPENED, DECISION_RECORDED]
    assert rows[0]["id"] < rows[1]["id"]
    assert rows[0]["occurred_at"] is not None
    assert rows[1]["actor_id"] == "alice.oncall"
    assert rows[1]["outcome"] == "overridden"
    assert rows[1]["command"].endswith("--replicas=4")


@needs_database
@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE audit_events SET actor_id = 'mallory'",
        "DELETE FROM audit_events",
        "TRUNCATE audit_events",
    ],
)
def test_the_table_is_append_only(statement):
    incident = _incident()

    async def body(store):
        await store.record(AuditEvent(INCIDENT_OPENED, incident, "pagerduty-webhook"))
        async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as conn:
            with pytest.raises(psycopg.Error, match="append-only"):
                await conn.execute(statement)
        return await store.list_events(incident)

    assert len(run(_with_store(body))) == 1


@needs_database
@pytest.mark.parametrize(
    "event_type,outcome",
    [("bogus", None), (DECISION_RECORDED, "maybe"), (INCIDENT_OPENED, "approved")],
)
def test_the_database_rejects_invalid_rows_even_if_the_application_does_not(event_type, outcome):
    async def body(store):
        async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as conn:
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(
                    "INSERT INTO audit_events (event_type, incident_id, actor_id, outcome) "
                    "VALUES (%s, 'inc-x', 'someone', %s)",
                    (event_type, outcome),
                )

    run(_with_store(body))


@needs_database
@patch("src.nodes.get_llm")
def test_the_webhooks_write_the_real_table_end_to_end(mock_get_llm):
    command = "kubectl rollout undo deployment/checkout-api"
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value=DiagnosisOutput(
            hypothesis="OOMKilled.", confidence_score=0.95, proposed_command=command
        )
    )
    mock_get_llm.return_value.with_structured_output.return_value = structured
    incident = _incident()

    async def body(store):
        app = create_app(MemorySaver(), identity=make_identity_provider(), audit=store)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://sentinel.test"
        ) as client:
            opened = await client.post(
                "/webhooks/alert",
                json={"incident_id": incident, "alert_summary": "502 errors"},
                headers=ALERT_HEADERS,
            )
            decided = await client.post(
                "/webhooks/approve",
                json={"thread_id": incident, "decision": "yes"},
                headers=APPROVER_HEADERS,
            )
        assert opened.status_code == 202 and decided.status_code == 202
        return await store.list_events(incident)

    rows = run(_with_store(body))
    assert [(r["event_type"], r["actor_id"], r["outcome"], r["command"]) for r in rows] == [
        (INCIDENT_OPENED, ALERT_ACTOR, None, None),
        (DECISION_RECORDED, APPROVER_ACTOR, "approved", command),
    ]


def test_an_unreachable_database_raises_a_generic_audit_error_without_leaking_the_dsn():
    secret = "s3cr3t-password-value"
    dsn = f"postgresql://sentinel:{secret}@127.0.0.1:1/nodb?connect_timeout=2"

    async def body():
        store = PostgresAuditStore(dsn, open_timeout=3)
        try:
            await store.open()
        except AuditError as exc:
            return exc
        pytest.fail("expected AuditError")

    error = run(body())
    assert secret not in str(error)
    assert "127.0.0.1" not in str(error)


@needs_database
def test_a_table_created_before_the_expired_outcome_is_upgraded_in_place():
    """Deployments that already have the table must accept ``expired`` after upgrading,
    keep their rows, and stay append-only. Uses its own schema so the shared table is
    untouched."""
    from src.audit import _SCHEMA

    schema = f"mig_{uuid.uuid4().hex[:10]}"
    old_schema = _SCHEMA.replace(", 'expired'", "")
    assert old_schema != _SCHEMA and "expired" not in old_schema

    async def body():
        async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f"CREATE SCHEMA {schema}")
            await conn.execute(f"SET search_path TO {schema}")
            await conn.execute(old_schema)
            await conn.execute(
                "INSERT INTO audit_events (event_type, incident_id, actor_id, outcome) "
                "VALUES ('decision_recorded', 'old-row', 'alice', 'approved')"
            )
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(
                    "INSERT INTO audit_events (event_type, incident_id, actor_id, outcome) "
                    "VALUES ('decision_recorded', 'old-1', 'alice', 'expired')"
                )

        scoped = DSN + ("&" if "?" in DSN else "?") + f"options=-csearch_path%3D{schema}"
        async with PostgresAuditStore(scoped) as store:
            await store.setup()
            await store.setup()  # idempotent once upgraded
            await store.record(AuditEvent(DECISION_RECORDED, "new-1", "alice", outcome="expired"))
            rows = await store.list_events("new-1")
            assert [r["outcome"] for r in rows] == ["expired"]
            assert [r["outcome"] for r in await store.list_events("old-row")] == ["approved"]

        async with await psycopg.AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f"SET search_path TO {schema}")
            with pytest.raises(psycopg.errors.RaiseException):
                await conn.execute("UPDATE audit_events SET outcome = 'approved'")
            with pytest.raises(psycopg.errors.CheckViolation):
                await conn.execute(
                    "INSERT INTO audit_events (event_type, incident_id, actor_id, outcome) "
                    "VALUES ('decision_recorded', 'x', 'alice', 'bogus')"
                )
            await conn.execute(f"DROP SCHEMA {schema} CASCADE")

    run(body())
