import logging

from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.audit import DECISION_RECORDED, AuditEvent, AuditStore, LogAuditStore
from src.config import get_llm
from src.duties import SeparationOfDutiesError, ensure_distinct_actors
from src.expiry import DEFAULT_TTL_SECONDS, Clock, iso, is_expired, system_clock
from src.guardrails import validate_command_safety
from src.resilience import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_TIMEOUT_SECONDS,
    LlmStopped,
    call_with_retries,
)
from src.state import IncidentState, InvestigationTask
from src.tools import (
    execute_remediation_cli,
    fetch_k8s_logs,
    fetch_metrics,
    fetch_recent_commits,
)

duties_log = logging.getLogger("sentinel.audit")


class DiagnosisOutput(BaseModel):
    hypothesis: str = Field(
        description="Root cause analysis based on current findings."
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0, description="Confidence from 0.0 to 1.0."
    )
    proposed_command: str = Field(
        description="Safe kubectl remediation command (e.g., 'kubectl rollout undo deployment/checkout-api')."
    )


async def planner_node(state: IncidentState) -> dict:
    """Initializes or carries forward the current investigation iteration.

    Note: guardrail_error is deliberately left untouched here. synthesizer_node reads it
    to inject policy feedback into the self-correction prompt, and clears it on success.
    """
    return {"iteration": state.get("iteration", 0)}


async def investigator_worker(task: InvestigationTask, state: IncidentState) -> dict:
    """Async worker node executed concurrently via Send()."""
    source = task["source"]
    query = task["query"]
    iteration = state.get("iteration", 0)

    if source == "k8s_logs":
        result = await fetch_k8s_logs(query, iteration)
    elif source == "git_commits":
        result = await fetch_recent_commits(query)
    else:
        result = await fetch_metrics(query)

    return {"findings": [f"(Iter {iteration}) {result}"]}


def make_synthesizer_node(
    timeout: float = DEFAULT_TIMEOUT_SECONDS, max_attempts: int = DEFAULT_MAX_ATTEMPTS
):
    """Build the synthesizer with a per-attempt timeout and a bounded number of attempts.

    If the model cannot be used the node does not raise: it sets ``stop_reason`` and the
    graph routes to ``escalate``, so the incident ends in an explicit state.
    """

    async def node(state: IncidentState) -> dict:
        return await _synthesize(state, timeout, max_attempts)

    return node


async def synthesizer_node(state: IncidentState) -> dict:
    """The synthesizer with default limits."""
    return await _synthesize(state, DEFAULT_TIMEOUT_SECONDS, DEFAULT_MAX_ATTEMPTS)


async def escalate_node(state: IncidentState) -> dict:
    """Terminal node for an incident the model could not diagnose. Nothing is proposed,
    so there is nothing to approve: a human has to investigate."""
    return {
        "remediation_result": (
            f"ESCALATED ({state.get('stop_reason')}): the model could not produce a "
            "diagnosis; no remediation was proposed or run. Investigate manually."
        )
    }


async def _synthesize(state: IncidentState, timeout: float, max_attempts: int) -> dict:
    """Evaluates bounded findings asynchronously and produces a confidence-scored diagnosis."""
    structured_llm = get_llm().with_structured_output(DiagnosisOutput)
    findings_text = "\n".join(state["findings"])

    guardrail_feedback = ""
    if state.get("guardrail_error"):
        guardrail_feedback = (
            f"\nPREVIOUS COMMAND REJECTED BY SECURITY POLICY: {state['guardrail_error']}. "
            "You MUST propose a compliant kubectl command."
        )

    prompt = (
        f"Alert: {state['alert_summary']}\n"
        f"Iteration: {state['iteration']}\n"
        f"Collected Evidence:\n{findings_text}\n"
        f"{guardrail_feedback}\n\n"
        "Synthesize the root cause. If evidence is merely superficial (e.g., generic 502s "
        "without exact error codes), keep confidence_score below 0.8."
    )
    try:
        diagnosis: DiagnosisOutput = await call_with_retries(
            lambda: structured_llm.ainvoke(prompt), timeout=timeout, max_attempts=max_attempts
        )
    except LlmStopped as stopped:
        duties_log.error(
            "incident_stopped incident=%r reason=%s attempts=%d",
            state.get("incident_id"),
            stopped.reason,
            stopped.attempts,
        )
        return {"stop_reason": stopped.reason}

    is_safe, reason = validate_command_safety(diagnosis.proposed_command)

    return {
        "hypothesis": diagnosis.hypothesis,
        "confidence_score": diagnosis.confidence_score,
        "proposed_command": diagnosis.proposed_command,
        "guardrail_error": "" if is_safe else reason,
        "iteration": state["iteration"] + 1,
    }


def make_open_approval_node(ttl_seconds: int = DEFAULT_TTL_SECONDS, clock: Clock = system_clock):
    """Build the node that starts the approval window.

    It is a node of its own, ahead of the one that pauses, so the deadline is saved in the
    checkpoint once and is not recomputed every time the pausing node re-runs on resume.
    """

    async def open_approval_node(state: IncidentState) -> dict:
        return {"approval_expires_at": clock() + ttl_seconds}

    return open_approval_node


def make_remediation_node(audit: AuditStore, clock: Clock = system_clock):
    """Build the approval-and-remediate node around an audit store.

    The decision is written to ``audit`` *before* anything is executed. If that write
    raises ``AuditError`` the node stops with nothing run, the checkpoint stays paused at
    this node, and the same decision can be retried.

    A decision that arrives after ``approval_expires_at`` is refused: it is recorded as
    ``expired`` (write-ahead, like any decision), nothing is executed and the incident
    ends. ``clock`` is read when the decision arrives.
    """

    async def human_approval_and_remediate_node(state: IncidentState) -> dict:
        """Pauses execution using native interrupt() until a human approves or overrides."""
        approval_payload = {
            "alert": state["alert_summary"],
            "root_cause": state["hypothesis"],
            "confidence": state["confidence_score"],
            "proposed_command": state["proposed_command"],
            "expires_at": (
                iso(state["approval_expires_at"]) if state.get("approval_expires_at") else None
            ),
            "instructions": "Approve ('yes'), reject ('no'), or provide an override CLI command.",
        }

        # Separation of duties at the action boundary: before anything is recorded or
        # executed, the actor who opened this incident may not decide it. The webhook
        # already refuses this before resuming; this is the backstop for any other
        # caller. It re-asks (a further interrupt) rather than raising, because after an
        # exception LangGraph would replay the refused resume value on every retry and the
        # incident could never be decided. Each refusal consumes one resume value, in
        # order, so a different approver's decision reaches the next interrupt.
        payload = approval_payload
        while True:
            decision, approver = _read_decision(interrupt(payload))
            try:
                ensure_distinct_actors(state.get("requested_by"), approver)
                break
            except SeparationOfDutiesError:
                duties_log.warning(
                    "separation_of_duties actor=%s incident=%r refused at the action boundary",
                    approver,
                    state.get("incident_id"),
                )
                payload = {
                    **approval_payload,
                    "refused": "separation_of_duties",
                    "refused_actor": approver,
                }
        lowered = decision.lower()

        expires_at = state.get("approval_expires_at")
        if expires_at is None:
            duties_log.warning(
                "approval_without_deadline incident=%r: paused before expiry existed",
                state.get("incident_id"),
            )

        async def record(outcome: str, command: str | None) -> None:
            await audit.record(
                AuditEvent(
                    DECISION_RECORDED,
                    state["incident_id"],
                    approver,
                    outcome=outcome,
                    command=command,
                )
            )

        if is_expired(expires_at, clock()):
            # Refused whatever was decided, including "no": the incident is closed as
            # expired so it cannot be resurrected, and who tried, and when, is on record.
            await record("expired", None)
            return {
                "remediation_result": "EXPIRED: the approval window closed; nothing was run.",
                "approved_by": approver,
                "approval_outcome": "expired",
            }

        if lowered == "no":
            await record("rejected", None)
            return {
                "remediation_result": "ABORTED: Operator rejected remediation.",
                "approved_by": approver,
                "approval_outcome": "rejected",
            }

        if lowered == "yes":
            command_to_run, outcome = state["proposed_command"], "approved"
        else:
            command_to_run, outcome = decision, "overridden"

        # Re-validate even human overrides against security guardrails
        is_safe, reason = validate_command_safety(command_to_run)
        if not is_safe:
            await record("blocked", command_to_run)
            return {
                "remediation_result": f"BLOCKED BY GUARDRAIL: {reason}",
                "approved_by": approver,
                "approval_outcome": "blocked",
            }

        await record(outcome, command_to_run)  # write-ahead: recorded before it runs
        output = await execute_remediation_cli(command_to_run)
        return {
            "remediation_result": output,
            "approved_by": approver,
            "approval_outcome": outcome,
        }

    return human_approval_and_remediate_node


# Log-only default for callers that do not configure a database audit store.
human_approval_and_remediate_node = make_remediation_node(LogAuditStore())


UNRECORDED_APPROVER = "unrecorded"


def _read_decision(response: object) -> tuple[str, str]:
    """Split a resume value into (decision, approver).

    Callers resume with ``{"decision": ..., "approver": ...}``. A bare string is still
    accepted (for example a checkpoint paused before approvers were recorded) but the
    approver is then honestly marked as unrecorded.
    """
    if isinstance(response, dict):
        decision = str(response.get("decision", "")).strip()
        approver = str(response.get("approver") or UNRECORDED_APPROVER)
    else:
        decision = str(response).strip()
        approver = UNRECORDED_APPROVER
    return decision, approver
