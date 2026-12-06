"""Stateless FastAPI webhooks for Slack/PagerDuty human-in-the-loop approvals.

The API holds no per-incident memory: every request resolves the graph state from the
checkpointer by ``thread_id``, so any pod can accept an approval after the worker that
started the incident has exited.
"""

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import Depends, FastAPI
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.auth import (
    DECIDE_INCIDENT,
    OPEN_INCIDENT,
    IdentityProvider,
    Principal,
    identity_from_env,
    require_permission,
)
from src.auth import audit_log
from src.audit import (
    INCIDENT_ID_PATTERN,
    INCIDENT_OPENED,
    AuditError,
    AuditEvent,
    AuditStore,
    InMemoryAuditStore,
)
from src.config import get_database_url
from src.duties import SeparationOfDutiesError, ensure_distinct_actors
from src.errors import (
    APPROVAL_EXPIRED,
    AUDIT_UNAVAILABLE,
    INCIDENT_NOT_AWAITING_APPROVAL,
    INCIDENT_NOT_FOUND,
    SEPARATION_OF_DUTIES,
    ApiError,
    error_responses,
    install_error_handlers,
)
from src.expiry import Clock, iso, system_clock, ttl_from_env, validate_ttl
from src.graph import build_graph


class AlertRequest(BaseModel):
    incident_id: str = Field(
        pattern=INCIDENT_ID_PATTERN,
        description="Checkpoint thread id for this incident (1-200 printable characters).",
    )
    alert_summary: str = Field(min_length=1, description="Alert text from PagerDuty/Slack.")


class ApprovalRequest(BaseModel):
    thread_id: str = Field(
        pattern=INCIDENT_ID_PATTERN, description="Incident thread id awaiting approval."
    )
    decision: str = Field(
        min_length=1,
        description="'yes', 'no', or a custom CLI command (validated by guardrails).",
    )


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _pending_interrupt(snapshot) -> Optional[dict]:
    if not snapshot.next:
        return None
    for task in snapshot.tasks:
        for pending in task.interrupts:
            return pending.value
    return None


def _summarize(snapshot) -> dict:
    values = snapshot.values
    pending = _pending_interrupt(snapshot)
    return {
        "status": (
            "paused" if pending else "stopped" if values.get("stop_reason") else "completed"
        ),
        "next": list(snapshot.next),
        "interrupt": pending,
        "state": {
            "iteration": values.get("iteration"),
            "hypothesis": values.get("hypothesis"),
            "confidence_score": values.get("confidence_score"),
            "proposed_command": values.get("proposed_command"),
            "remediation_result": values.get("remediation_result"),
            "requested_by": values.get("requested_by"),
            "approved_by": values.get("approved_by"),
            "approval_outcome": values.get("approval_outcome"),
            "stop_reason": values.get("stop_reason"),
            "approval_expires_at": (
                iso(values["approval_expires_at"]) if values.get("approval_expires_at") else None
            ),
        },
    }


async def _drain(graph, payload, config: dict) -> None:
    """Drive the graph until it completes or parks on an interrupt()."""
    async for _ in graph.astream(payload, config, stream_mode="updates"):
        pass


def create_app(
    checkpointer=None,
    identity: IdentityProvider | None = None,
    audit: AuditStore | None = None,
    approval_ttl: int | None = None,
    clock: Clock = system_clock,
) -> FastAPI:
    """
    Build the app.

    Passing a checkpointer (e.g. ``MemorySaver()``) wires the graph immediately, which
    keeps tests offline. Omitting it defers to a shared AsyncPostgresSaver pool opened
    during application lifespan.

    ``identity`` defaults to the identities in ``SENTINEL_IDENTITIES``. With none
    configured the webhooks fail closed (503); ``/healthz`` stays open.

    ``audit`` is the audit store. With an injected checkpointer it defaults to an
    in-memory store; otherwise the app creates the PostgreSQL ``audit_events`` table in
    the same database as the checkpoints and uses it.

    ``approval_ttl`` is the approval window in seconds (default: ``SENTINEL_APPROVAL_TTL_SECONDS``,
    else one hour). A decision after it is refused with 409 ``approval_expired``.
    """
    ttl = ttl_from_env() if approval_ttl is None else validate_ttl(approval_ttl)
    injected_audit = audit if audit is not None else InMemoryAuditStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if checkpointer is not None:
            app.state.audit = injected_audit
            app.state.graph = build_graph(checkpointer, injected_audit, approval_ttl=ttl, clock=clock)
            yield
            return

        # Imported lazily so offline/test environments need no Postgres driver.
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        from src.audit import PostgresAuditStore

        async with AsyncPostgresSaver.from_conn_string(get_database_url()) as saver:
            await saver.setup()
            if audit is not None:
                app.state.audit = audit
                app.state.graph = build_graph(saver, audit, approval_ttl=ttl, clock=clock)
                yield
                return

            async with PostgresAuditStore(get_database_url()) as store:
                await store.setup()
                app.state.audit = store
                app.state.graph = build_graph(saver, store, approval_ttl=ttl, clock=clock)
                yield

    app = FastAPI(title="On-Call Sentinel", version="0.1.0", lifespan=lifespan)
    app.state.identity = identity if identity is not None else identity_from_env()
    install_error_handlers(app)

    if checkpointer is not None:
        app.state.audit = injected_audit
        app.state.graph = build_graph(checkpointer, injected_audit, approval_ttl=ttl, clock=clock)

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.post("/webhooks/alert", status_code=202, responses=error_responses(401, 403, 422, 503))
    async def receive_alert(
        request: AlertRequest,
        principal: Principal = Depends(require_permission(OPEN_INCIDENT)),
    ) -> dict:
        graph = app.state.graph
        config = _thread_config(request.incident_id)

        existing = await graph.aget_state(config)
        if existing.values:
            # Idempotent: replaying an alert must not restart a paused investigation.
            return {"thread_id": request.incident_id, **_summarize(existing)}

        try:
            await app.state.audit.record(
                AuditEvent(INCIDENT_OPENED, request.incident_id, principal.actor_id)
            )
        except AuditError:
            raise ApiError(
                503, AUDIT_UNAVAILABLE, "Audit store unavailable; the incident was not opened."
            ) from None

        await _drain(
            graph,
            {
                "incident_id": request.incident_id,
                "alert_summary": request.alert_summary,
                "findings": [],
                "iteration": 0,
                "guardrail_error": "",
                "requested_by": principal.actor_id,
            },
            config,
        )
        snapshot = await graph.aget_state(config)
        return {"thread_id": request.incident_id, **_summarize(snapshot)}

    @app.post(
        "/webhooks/approve",
        status_code=202,
        responses=error_responses(401, 403, 404, 409, 422, 503),
    )
    async def receive_approval(
        request: ApprovalRequest,
        principal: Principal = Depends(require_permission(DECIDE_INCIDENT)),
    ) -> dict:
        graph = app.state.graph
        config = _thread_config(request.thread_id)

        snapshot = await graph.aget_state(config)
        if not snapshot.values:
            raise ApiError(
                404, INCIDENT_NOT_FOUND, f"Unknown incident thread: {request.thread_id}"
            )
        if not snapshot.next:
            raise ApiError(
                409,
                INCIDENT_NOT_AWAITING_APPROVAL,
                f"Incident {request.thread_id} is not awaiting approval.",
            )

        # Separation of duties: refuse *before* resuming, so a refused request never touches
        # the graph. (The node re-checks at the action boundary as a backstop.)
        try:
            ensure_distinct_actors(snapshot.values.get("requested_by"), principal.actor_id)
        except SeparationOfDutiesError:
            audit_log.warning(
                "separation_of_duties actor=%s incident=%r", principal.actor_id, request.thread_id
            )
            raise ApiError(
                403, SEPARATION_OF_DUTIES, "The actor who opened an incident cannot decide it."
            ) from None

        # The approver is the authenticated principal, never a request field.
        resume = {"decision": request.decision, "approver": principal.actor_id}
        try:
            await _drain(graph, Command(resume=resume), config)
        except AuditError:
            # The decision is written before anything executes, so nothing ran and the
            # incident is still awaiting approval: the same decision can be retried.
            raise ApiError(
                503, AUDIT_UNAVAILABLE, "Audit store unavailable; the decision was not applied."
            ) from None
        resumed = await graph.aget_state(config)
        if resumed.values.get("approval_outcome") == "expired":
            # Nothing ran; the refusal is audited and the incident is closed.
            raise ApiError(
                409,
                APPROVAL_EXPIRED,
                f"The approval window for incident {request.thread_id} had closed; "
                "the decision was not applied.",
            )
        return {"thread_id": request.thread_id, **_summarize(resumed)}

    return app


app = create_app()
