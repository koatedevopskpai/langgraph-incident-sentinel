from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.audit import AuditStore, LogAuditStore
from src.expiry import DEFAULT_TTL_SECONDS, Clock, system_clock
from src.nodes import (
    investigator_worker,
    make_open_approval_node,
    make_remediation_node,
    planner_node,
    synthesizer_node,
)
from src.state import IncidentState


def fan_out_investigations(state: IncidentState) -> list[Send]:
    """Dynamically spawns parallel async workers based on current iteration."""
    if state["iteration"] == 0:
        tasks = [
            {"source": "k8s_logs", "query": "checkout-api errors"},
            {"source": "git_commits", "query": "checkout-api recent"},
            {"source": "metrics", "query": "checkout-api memory cpu"},
        ]
    else:
        tasks = [{"source": "k8s_logs", "query": "checkout-api OOM exit codes"}]

    return [
        Send("investigate", {"source": t["source"], "query": t["query"], **state})
        for t in tasks
    ]


def route_after_synthesis(state: IncidentState) -> str:
    """
    Deterministic routing policy:
    1. Hard stop if max retries (3) reached -> escalate to human.
    2. If proposed command failed security guardrail -> retry synthesis directly with
       policy feedback (no need to re-collect evidence).
    3. If confidence < 0.8 -> loop back to planner for deeper investigation.
    4. Otherwise -> proceed to HITL approval.
    """
    if state["iteration"] >= 3:
        return "remediate"
    if state.get("guardrail_error"):
        return "synthesizer"
    if state["confidence_score"] < 0.8:
        return "planner"
    return "remediate"


async def _investigate_dispatch(state: dict) -> dict:
    return await investigator_worker(
        {"source": state["source"], "query": state["query"]}, state
    )


def build_graph(
    checkpointer,
    audit: AuditStore | None = None,
    *,
    approval_ttl: int = DEFAULT_TTL_SECONDS,
    clock: Clock = system_clock,
):
    """Compile the graph. ``audit`` defaults to a log-only store; pass a database-backed
    store (``PostgresAuditStore``) so decisions are recorded before they execute.

    ``approval_ttl`` is how long, in seconds, a proposal can be approved after it is made;
    ``clock`` is injectable for tests."""
    builder = StateGraph(IncidentState)

    builder.add_node("planner", planner_node)
    builder.add_node("investigate", _investigate_dispatch)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("open_approval", make_open_approval_node(approval_ttl, clock))
    builder.add_node(
        "remediate",
        make_remediation_node(audit if audit is not None else LogAuditStore(), clock),
    )

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", fan_out_investigations, ["investigate"])
    builder.add_edge("investigate", "synthesizer")
    builder.add_conditional_edges(
        "synthesizer",
        route_after_synthesis,
        {
            "planner": "planner",
            "synthesizer": "synthesizer",
            # The routing decision still says "remediate"; the approval window opens first.
            "remediate": "open_approval",
        },
    )
    builder.add_edge("open_approval", "remediate")
    builder.add_edge("remediate", END)

    return builder.compile(checkpointer=checkpointer)
