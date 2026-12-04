"""Append-only audit trail for incidents and remediation decisions.

Who opened an incident and who decided, with what outcome and which command, is written
to a PostgreSQL table. The write is **write-ahead**: a decision is recorded *before* the
command runs, and if the audit write fails the command does not run (fail closed). The
checkpoint state also carries ``approved_by``/``approval_outcome``, but checkpoints are
working state; this table is the record.

``audit_events`` is append-only at the database level: triggers reject ``UPDATE``,
``DELETE`` and ``TRUNCATE``. That stops the application, and an application bug or
injected statement, from rewriting history. It does **not** stop the table owner or a
superuser, who can drop the triggers. Run the service as a role that only has ``INSERT``
and ``SELECT`` on the table, and keep the owner credentials elsewhere, to make that
protection real. The table is not hash-chained, so it is append-only but not
tamper-evident against a privileged user.

Failures surface as ``AuditError`` with a generic message: connection details and driver
errors are logged by type only, never returned to callers.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

INCIDENT_OPENED = "incident_opened"
DECISION_RECORDED = "decision_recorded"
EVENT_TYPES = frozenset({INCIDENT_OPENED, DECISION_RECORDED})
OUTCOMES = frozenset({"approved", "rejected", "overridden", "blocked", "expired"})

MAX_COMMAND_LENGTH = 300
MAX_INCIDENT_ID_LENGTH = 200

_ACTOR_ID = re.compile(r"[A-Za-z0-9._@-]{1,64}")
# Printable text only: no control characters (NUL cannot be stored in PostgreSQL text and
# newlines would let an id forge a log line).
INCIDENT_ID_PATTERN = r"^[^\x00-\x1f\x7f]{1,%d}$" % MAX_INCIDENT_ID_LENGTH
_INCIDENT_ID = re.compile(INCIDENT_ID_PATTERN)

audit_log = logging.getLogger("sentinel.audit")

_GENERIC_FAILURE = "audit store unavailable"


class AuditError(RuntimeError):
    """The audit trail could not be written or read. Never carries connection details."""


@dataclass(frozen=True)
class AuditEvent:
    event_type: str
    incident_id: str
    actor_id: str
    outcome: str | None = None
    command: str | None = None

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise ValueError(f"unknown audit event type {self.event_type!r}")
        if not _INCIDENT_ID.fullmatch(self.incident_id):
            raise ValueError("incident_id must be 1-200 printable characters")
        if not _ACTOR_ID.fullmatch(self.actor_id):
            raise ValueError("actor_id must be 1-64 characters of letters, digits . _ @ -")
        if self.event_type == DECISION_RECORDED:
            if self.outcome not in OUTCOMES:
                raise ValueError(f"a decision needs an outcome from {sorted(OUTCOMES)}")
        elif self.outcome is not None:
            raise ValueError("only a decision event carries an outcome")
        if self.command is not None:
            # Operator-typed text: drop NUL (unstorable) and cap the length.
            object.__setattr__(
                self, "command", self.command.replace("\x00", "")[:MAX_COMMAND_LENGTH]
            )


class AuditStore(Protocol):
    async def record(self, event: AuditEvent) -> None: ...

    async def list_events(self, incident_id: str) -> list[dict[str, Any]]: ...


class LogAuditStore:
    """Log-only store: the default when no database store is configured.

    Events go to the ``sentinel.audit`` logger on one escaped line each. Nothing is
    retained by the application, so this is not an audit trail on its own.
    """

    async def record(self, event: AuditEvent) -> None:
        # %r keeps client-influenced text on one line so it cannot forge log entries.
        audit_log.info(
            "audit event=%s incident=%r actor=%s outcome=%s command=%r",
            event.event_type,
            event.incident_id,
            event.actor_id,
            event.outcome,
            event.command,
        )

    async def list_events(self, incident_id: str) -> list[dict[str, Any]]:
        return []


class InMemoryAuditStore:
    """Keeps events in memory, for tests and local experiments."""

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    async def record(self, event: AuditEvent) -> None:
        self._rows.append(
            {
                "id": len(self._rows) + 1,
                "occurred_at": datetime.now(timezone.utc),
                "event_type": event.event_type,
                "incident_id": event.incident_id,
                "actor_id": event.actor_id,
                "outcome": event.outcome,
                "command": event.command,
            }
        )

    async def list_events(self, incident_id: str) -> list[dict[str, Any]]:
        return [dict(row) for row in self._rows if row["incident_id"] == incident_id]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_events (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    event_type  TEXT NOT NULL
        CHECK (event_type IN ('incident_opened', 'decision_recorded')),
    incident_id TEXT NOT NULL CHECK (char_length(incident_id) BETWEEN 1 AND 200),
    actor_id    TEXT NOT NULL CHECK (char_length(actor_id) BETWEEN 1 AND 64),
    outcome     TEXT
        CHECK (outcome IN ('approved', 'rejected', 'overridden', 'blocked', 'expired')),
    command     TEXT CHECK (char_length(command) <= 300),
    CONSTRAINT audit_events_outcome_matches_type CHECK (
        (event_type = 'decision_recorded' AND outcome IS NOT NULL)
        OR (event_type = 'incident_opened' AND outcome IS NULL)
    )
);

CREATE INDEX IF NOT EXISTS audit_events_incident_idx ON audit_events (incident_id, id);

CREATE OR REPLACE FUNCTION audit_events_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_events is append-only';
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS audit_events_no_change ON audit_events;
CREATE TRIGGER audit_events_no_change
    BEFORE UPDATE OR DELETE ON audit_events
    FOR EACH ROW EXECUTE FUNCTION audit_events_append_only();

DROP TRIGGER IF EXISTS audit_events_no_truncate ON audit_events;
CREATE TRIGGER audit_events_no_truncate
    BEFORE TRUNCATE ON audit_events
    FOR EACH STATEMENT EXECUTE FUNCTION audit_events_append_only();
"""

# Tables created before the ``expired`` outcome existed carry the older CHECK. Widen it in
# place (only when needed, so a current table is left alone). Existing rows stay valid.
_MIGRATE_OUTCOMES = """
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'audit_events'::regclass
          AND conname = 'audit_events_outcome_check'
          AND pg_get_constraintdef(oid) LIKE '%expired%'
    ) THEN
        ALTER TABLE audit_events DROP CONSTRAINT IF EXISTS audit_events_outcome_check;
        ALTER TABLE audit_events ADD CONSTRAINT audit_events_outcome_check CHECK (
            outcome IN ('approved', 'rejected', 'overridden', 'blocked', 'expired')
        );
    END IF;
END
$$;
"""

# Serialises concurrent ``setup()`` calls from several pods starting together.
_SETUP_LOCK_KEY = 7241001


class PostgresAuditStore:
    """Audit store backed by the ``audit_events`` table.

    Use as an async context manager (``async with PostgresAuditStore(dsn) as store``) and
    call ``setup()`` once at startup to create the table idempotently.
    """

    def __init__(
        self,
        conninfo: str,
        *,
        min_size: int = 1,
        max_size: int = 4,
        open_timeout: float = 10.0,
        acquire_timeout: float = 5.0,
    ) -> None:
        # Imported lazily so offline/test environments need no Postgres driver.
        from psycopg_pool import AsyncConnectionPool

        self._open_timeout = open_timeout
        self._pool = AsyncConnectionPool(
            conninfo,
            min_size=min_size,
            max_size=max_size,
            timeout=acquire_timeout,
            open=False,
        )

    async def open(self) -> None:
        try:
            await self._pool.open(wait=True, timeout=self._open_timeout)
        except Exception as exc:
            self._failed("open", exc)

    async def close(self) -> None:
        await self._pool.close()

    async def __aenter__(self) -> PostgresAuditStore:
        await self.open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def setup(self) -> None:
        try:
            async with self._pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT pg_advisory_xact_lock(%s)", (_SETUP_LOCK_KEY,))
                    await conn.execute(_SCHEMA)
                    await conn.execute(_MIGRATE_OUTCOMES)
        except Exception as exc:
            self._failed("setup", exc)

    async def record(self, event: AuditEvent) -> None:
        try:
            async with self._pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO audit_events "
                    "(event_type, incident_id, actor_id, outcome, command) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (
                        event.event_type,
                        event.incident_id,
                        event.actor_id,
                        event.outcome,
                        event.command,
                    ),
                )
        except Exception as exc:
            self._failed("record", exc)

    async def list_events(self, incident_id: str) -> list[dict[str, Any]]:
        from psycopg.rows import dict_row

        try:
            async with self._pool.connection() as conn:
                async with conn.cursor(row_factory=dict_row) as cursor:
                    await cursor.execute(
                        "SELECT id, occurred_at, event_type, incident_id, actor_id, "
                        "outcome, command FROM audit_events "
                        "WHERE incident_id = %s ORDER BY id",
                        (incident_id,),
                    )
                    return list(await cursor.fetchall())
        except Exception as exc:
            self._failed("list_events", exc)
            raise  # unreachable: _failed always raises

    @staticmethod
    def _failed(operation: str, exc: Exception) -> None:
        # Log the failure by type only: driver messages can carry connection details.
        audit_log.error("audit store %s failed: %s", operation, type(exc).__name__)
        raise AuditError(_GENERIC_FAILURE) from None
