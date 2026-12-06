# On-Call Sentinel 🚨

**An async, fault-tolerant incident triage and remediation state machine built with LangGraph, FastAPI, and PostgreSQL.**

On-Call Sentinel demonstrates how to engineer production AI systems as **deterministic state machines** rather than fragile `while` loops or opaque autonomous agent wrappers. When an infrastructure alert fires, Sentinel concurrently fans out diagnostic workers, protects context-window budgets via head+tail bounded state reducers, validates LLM-proposed CLI commands against deterministic security guardrails, persists every super-step to PostgreSQL, and suspends execution via native human-in-the-loop (`interrupt()`) before touching production infrastructure.

---

## 🏗️ Why LangGraph Over Plain Loops or Autonomous Frameworks?

| Architecture | Where It Excels | Where It Breaks Down in Production |
| :--- | :--- | :--- |
| **Plain Python Loop** | Simple linear chains, DAGs, and single-turn tool calls where state fits in memory. | Requires brittle boilerplate to manage async fan-out/fan-in, state serialization across container restarts, and multi-day human approval pauses. |
| **High-Level Agent Frameworks** *(e.g., CrewAI, AutoGen)* | Rapid prototyping with opinionated role-playing abstractions. | Hides prompt construction, context growth, and routing behind framework magic—making infinite loops and misroutes hard to debug or bound. |
| **LangGraph** *(This Repo)* | Complex cyclic workflows, concurrent map-reduce, and long-running stateful processes. | Treats the LLM as a node inside a **predictable state machine**—giving you explicit control over state schemas, reducers, guardrails, and durable checkpoints. |

---

## 🔀 Graph Topology

Exported directly via `graph.get_graph().draw_mermaid()`:

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	investigate(investigate)
	synthesizer(synthesizer)
	remediate(remediate)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	investigate --> synthesizer;
	planner -.-> investigate;
	synthesizer -.-> planner;
	synthesizer -.-> remediate;
	remediate --> __end__;
	synthesizer -.-> synthesizer;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### Production Engineering Mechanics Demonstrated
1. **True Async Concurrency (`Send` API + `AsyncPostgresSaver`):** `planner` dynamically dispatches concurrent `investigate` coroutines across Kubernetes logs, Git commits, and metrics on the `asyncio` event loop.
2. **Head+Tail Bounded Context Reducer (`bounded_findings_reducer`):** Instead of appending unbounded stack traces into state forever, a custom reducer deduplicates entries, preserves the head (service/timestamp metadata) and tail (root exceptions/exit codes) of oversized logs, and maintains a sliding window of the most recent evidence.
3. **Deterministic Security Guardrails & Self-Correction (`guardrails.py`):** Before a proposed CLI command can reach a human operator, a strict allowlist grammar validates it: exact permitted `kubectl` forms (rollout undo/restart/status, bounded scale, single-pod delete, literal `set env`), no shell metacharacters, no namespace/context/selector flags, and a short denylist that names the obvious destructive patterns. Unsafe LLM proposals (e.g., `rm -rf`, `kubectl delete namespace`, or `...; curl evil | sh`) are rejected deterministically and routed back to `synthesizer` with policy feedback to self-correct.
4. **Confidence-Gated Cycles with Hard Bounds:** `synthesizer` uses Pydantic structured outputs. If `confidence_score < 0.8`, conditional edges loop back to `planner` for targeted deeper log inspection—strictly capped at `iteration >= 3` to guarantee termination.
5. **Native Human-in-the-Loop (`interrupt()`) & Time-Travel Debugging:** Execution checkpoints to PostgreSQL and halts cleanly without holding open threads or HTTP connections. Operators can kill the worker process (`Ctrl+C`), resume seamlessly via CLI or stateless webhooks by `thread_id`, or rewind history (`aget_state_history`) to fork state and replay alternate remediations.

---

## 🚀 Quickstart

### 1. Start PostgreSQL & Configure Environment
```bash
docker compose up -d
uv sync --extra dev
cp .env.example .env  # then set OPENAI_API_KEY and POSTGRES_PASSWORD
```

`uv` reads `.python-version` (3.12) and installs the locked dependency set from `uv.lock` into `.venv`, so every machine resolves identically. Prefer pip? `pip install -e ".[dev]"` still works.

The Postgres password is never committed: `docker compose` reads `POSTGRES_PASSWORD` from your untracked `.env`, and `src/config.py` assembles the checkpoint DSN from the same `POSTGRES_*` variables. Set `DATABASE_URL` only to point somewhere else entirely.

> **Port note:** the container publishes on **5433** so it never collides with a local PostgreSQL on `5432`. Override with `POSTGRES_PORT` if needed.

### 2. CLI Mode: Run an Incident & Test Crash Recovery
```bash
uv run python scripts/run_incident.py incident-101
```
1. Watch the graph concurrently fan out 3 async workers on Iteration 0, detect low confidence (`< 0.8`), and loop back for deeper K8s `OOMKilled` logs.
2. When the graph pauses at `=== HUMAN APPROVAL REQUIRED ===`, **press `Ctrl+C` to simulate a worker crash**.
3. Re-run `uv run python scripts/run_incident.py incident-101`. LangGraph loads the checkpoint from PostgreSQL and resumes directly at the approval prompt without re-running prior LLM calls.
4. Enter `yes` (or type a custom override command—note that human overrides are also validated by `guardrails.py`).

### 3. Time-Travel Debugging
Inspect saved super-steps in PostgreSQL, rewind to the checkpoint prior to remediation, inject a modified command, and replay:
```bash
uv run python scripts/time_travel.py incident-101
```

### 4. Event-Driven Webhook Mode (Slack / PagerDuty Integration)
In production, on-call engineers approve actions from Slack or PagerDuty rather than a terminal. `src/api.py` exposes stateless FastAPI webhooks backed by a shared `AsyncPostgresSaver` connection pool—allowing worker processes to exit completely while paused at `interrupt()` and resume on any pod when an approval webhook arrives:

```bash
# Start the FastAPI webhook server
uv run uvicorn src.api:app --reload --port 8000

# 1. Simulate an incoming PagerDuty alert (runs until interrupt() and pauses)
curl -X POST http://localhost:8000/webhooks/alert \
  -H "Authorization: Bearer $ALERT_TOKEN" -H "Content-Type: application/json" \
  -d '{"incident_id": "inc-500", "alert_summary": "502 errors on checkout-api"}'

# 2. Simulate an operator clicking 'Approve' in Slack (resumes from Postgres)
curl -X POST http://localhost:8000/webhooks/approve \
  -H "Authorization: Bearer $APPROVER_TOKEN" -H "Content-Type: application/json" \
  -d '{"thread_id": "inc-500", "decision": "yes"}'
```

Both endpoints return `status: "paused"` plus the pending `interrupt` payload, or `status: "completed"` once remediation finishes. Re-posting an alert for an existing `incident_id` is idempotent—it will not restart a paused investigation.

#### Authentication and who approved

Both webhooks require `Authorization: Bearer <token>` and a role:

| Role | Permission | May call | Intended for |
| --- | --- | --- | --- |
| `alerts` | `incident:open` | `POST /webhooks/alert` | a monitoring source such as PagerDuty |
| `approver` | `incident:decide` | `POST /webhooks/approve` | a human on call |

Endpoints require a **permission**, never a role name; a role is a named bundle of permissions, defined in one table (`ROLE_PERMISSIONS` in `src/auth.py`). Identities are still configured with `roles: [...]`, and an identity holding several roles gets the union of their permissions. A role missing from the table grants nothing, and an unknown role in the configuration stops the service at startup.

To add a role (for example a read-only `viewer` or an `auditor` who can read the audit table but not decide): add the permission to `PERMISSIONS`, grant it in `ROLE_PERMISSIONS`, and have the new endpoint require it with `require_permission(...)`. Existing endpoints and the configuration format do not change. Declaring a route with a permission that does not exist raises immediately, so a typo cannot silently allow or deny everyone.

The roles are separate on purpose: an alert source cannot approve its own proposal, and an approver cannot raise alerts. Missing or invalid credentials get a generic `401`, the wrong role gets `403`, and with no identities configured the webhooks answer `503` (fail closed). `/healthz` stays open.

Issue a credential, then configure only its digest:

```bash
uv run python scripts/generate_token.py alice.oncall approver   # token shown once
export SENTINEL_IDENTITIES='[{"actor_id":"alice.oncall","roles":["approver"],"token_sha256":"<digest>"}]'
```

The service never stores or logs a token. Who opened and who decided are recorded in the incident state (`requested_by`, `approved_by`, `approval_outcome`) from the verified credential, never from the request body. `approval_outcome` is one of `approved`, `rejected`, `overridden`, `blocked` or `expired`. The CLI runner records the local OS user as `cli.<user>`.

#### Separation of duties

Whoever can open an incident must not be able to decide it. This is enforced in code at two layers, so a mistake in one does not remove the control:

1. **Configuration.** `CONFLICTING_PERMISSIONS` in `src/auth.py` lists permissions that no single identity or role may hold together (today `incident:open` with `incident:decide`). An identity configured with both roles, or a role that bundles both permissions, **stops the service at startup** with an error naming the identity (never a token). Use separate identities, one per duty. `scripts/generate_token.py` applies the same check.
2. **The incident.** The actor who *opened* an incident cannot *decide* it, whatever permissions they hold. The webhook refuses first (`403`, code `separation_of_duties`) before the graph is touched, and the remediation node re-checks immediately before anything is recorded or executed, for any other caller. A refusal records nothing and runs nothing; the incident stays open and a different approver can still decide it.

The incident-level rule compares the *recorded* opener with the approver, so it applies to incidents that have a recorded `requested_by` (the webhook and the CLI runner always set it). The CLI runner opens incidents as the simulated alert source `cli.simulated-alert`, because its alert text is hard-coded, and records the local OS user as the approver.

Refused attempts are logged to `sentinel.audit` but not written to the audit table (the table's schema has no event type for them).

#### Model timeouts, retries and stop states

The synthesizer is the only step that calls an external model (`src/resilience.py`). Each call has:

- **A per-attempt timeout**, `SENTINEL_LLM_TIMEOUT_SECONDS` (default 20, range 1-120), so a hung call cannot stall the webhook.
- **A bounded number of attempts**, `SENTINEL_LLM_MAX_ATTEMPTS` (default 3, range 1-5), with exponential backoff (1s, 2s, 4s, capped at 8s) and full jitter. Only failures that can plausibly succeed are retried: timeouts, connection errors, HTTP 408, 429 and 5xx. A bad key or an invalid request (400, 401, 403, ...) is not retried. The OpenAI client's own retries are switched off so attempts do not multiply. Worst case with defaults is about a minute.
- **An explicit stop state.** If the model cannot be used the node does not crash: it sets `stop_reason` (`llm_unavailable` after retries are exhausted, `llm_error` for a failure retrying cannot fix) and the graph routes to an `escalate` node. Nothing is proposed, so nothing can be approved: the webhook reports `status: "stopped"` with `state.stop_reason` and `remediation_result` starting `ESCALATED`, a later `/webhooks/approve` gets `409 incident_not_awaiting_approval`, and a human has to investigate. Re-sending the alert does not restart it (alerts are idempotent); open a new incident id once the model is back.
- **No leaks.** Provider messages (which can contain request details) are never stored or logged; only the exception type and HTTP status are, to `sentinel.audit`. Bad limit values stop the service at startup and are never echoed.

Limits: a stopped incident is logged but not written to the audit table (it has no event type for it), the retry loop covers the model call only, not the investigation tools, and there is no circuit breaker across incidents.

#### Approval expiry

A remediation proposal describes the cluster *when it was made*, so it can only be approved for a limited time. When an incident reaches the approval step, a deadline is saved with it (`approval_expires_at`, shown to callers as an ISO timestamp and in the interrupt payload as `expires_at`). It is set once and is never moved by later attempts.

- **Window.** `SENTINEL_APPROVAL_TTL_SECONDS`, default `3600` (one hour), allowed range 60 to 86400. A bad value stops the service at startup; it is never echoed.
- **Late decisions are refused.** A decision received at or after the deadline, whatever it says (`yes`, `no` or an override command), is recorded in the audit table as outcome `expired` (write-ahead, with the actor who tried), nothing is executed, the incident ends, and the webhook answers `409` with code `approval_expired`. A second approver cannot revive it: further attempts get `incident_not_awaiting_approval`. Open a new incident for the same alert instead.
- **Enforced at the action boundary.** The check is in the remediation node, so it covers the CLI runner as well as the webhook. Separation of duties is checked first, so the opener gets `separation_of_duties` rather than closing the incident.
- **Not a timer.** Nothing happens at the deadline by itself: an incident nobody answers stays paused until someone tries, and there is no endpoint that lists stale incidents. A sweeper that closes or escalates unanswered incidents is a separate piece of work.
- **Upgrading.** The audit table's `outcome` check is widened in place on startup if the table predates `expired`. Incidents that were already paused before this version have no deadline on record; they are allowed through with a warning rather than stranded mid-incident.

#### Error responses

Every error body is `{"detail": ..., "code": ...}`. `detail` is human-readable and may be reworded, so do not parse it; `code` is a stable identifier to branch on (new codes may be added, existing ones are never repurposed):

| `code` | Status | Meaning | Retry? |
| --- | --- | --- | --- |
| `invalid_credentials` | 401 | Credential missing, malformed or unknown (also sends `WWW-Authenticate: Bearer`) | No, fix the credential |
| `forbidden` | 403 | Valid credential, lacking the permission this endpoint requires | No |
| `separation_of_duties` | 403 | The actor who opened the incident tried to decide it; the incident stays open | Only with a different approver |
| `auth_not_configured` | 503 | The service has no identities configured | After an operator configures it |
| `audit_unavailable` | 503 | The audit table could not be written; nothing was changed | Yes, the same request is safe to retry |
| `incident_not_found` | 404 | No incident with that id | No |
| `incident_not_awaiting_approval` | 409 | The incident is not paused for a decision (for example already decided) | No |
| `approval_expired` | 409 | The approval window had closed; the decision was refused, nothing ran and the incident is now closed | No, a new alert is needed |
| `validation_error` | 422 | The body failed validation; `detail` is a list of field errors | No, fix the request |

The two `503`s are deliberately different: `auth_not_configured` is a deployment problem, while `audit_unavailable` is transient. The OpenAPI schema (`/docs` in development) documents these responses on both webhooks.

#### Audit table

The record of who did what is the PostgreSQL table `audit_events` (created on startup in the same database as the checkpoints; `src/audit.py`):

| Column | Meaning |
| --- | --- |
| `id`, `occurred_at` | Monotonic id and database timestamp |
| `event_type` | `incident_opened` or `decision_recorded` |
| `incident_id`, `actor_id` | The incident and the verified actor |
| `outcome` | `approved`, `rejected`, `overridden`, `blocked`, `expired` (decisions only) |
| `command` | The command approved, overridden or blocked, capped at 300 characters |

- **Write-ahead, fail closed.** A decision is written *before* its command runs. If the audit write fails the command does not run, the incident stays paused, the webhook returns `503`, and the same decision can be retried. Opening an incident is audited the same way.
- **Append-only.** Triggers reject `UPDATE`, `DELETE` and `TRUNCATE`, and `CHECK` constraints reject invalid rows even if the application were bypassed.
- **No detail leaks.** Callers get a generic `503`; driver errors are logged by type only.
- Incident ids must be 1-200 printable characters (control characters are rejected with `422`).

Query an incident's history with `SELECT * FROM audit_events WHERE incident_id = '...' ORDER BY id;`.

Limits: the triggers do not stop the table owner or a superuser, who can drop them. Run the service as a role with only `INSERT` and `SELECT` on `audit_events` (and create the table with a separate owner role) to make that protection real. The table is append-only but not hash-chained, so it is not tamper-evident against a privileged user. Failed authentication attempts are logged, not stored. Tokens are static bearer secrets with no expiry or rotation, any approver can decide any incident, and the webhooks do not verify Slack or PagerDuty's own request signatures. Put the service behind TLS and treat a token like a password.

> **Windows note:** psycopg's async driver cannot use Windows' default `ProactorEventLoop`. The CLI scripts select a `SelectorEventLoop` automatically, and `uvicorn --reload` does the same. Running `uvicorn src.api:app` **without** `--reload` on Windows will fail on the first checkpoint read—use `--reload` locally, or run the server on Linux/Docker.

---

## 🧪 Testing & CI/CD Strategy

### Running Async Unit & Integration Tests Locally
The test suites in `tests/` swap `AsyncPostgresSaver` for LangGraph's in-memory checkpointer (`MemorySaver`) and mock OpenAI structured outputs. This validates head+tail reducers, security guardrails, retry bounds, self-correction loops, FastAPI webhook lifecycles, and `Command(resume=...)` suspension flows deterministically in milliseconds with zero network or API costs:

```bash
uv run pytest -v
```

The audit-table tests that need a real database are skipped unless `SENTINEL_TEST_DATABASE_URL` points at a **disposable** PostgreSQL (the table is append-only, so tests cannot clean up after themselves). CI provides one:

```bash
docker run -d --rm --name audit-test -e POSTGRES_PASSWORD=throwaway -e POSTGRES_DB=audit_test -p 127.0.0.1:55432:5432 postgres:16-alpine
SENTINEL_TEST_DATABASE_URL=postgresql://postgres:throwaway@127.0.0.1:55432/audit_test uv run pytest -v
docker stop audit-test
```

### Continuous Integration
`.github/workflows/ci.yml` runs on every push to `main` and every pull request. It syncs the locked dependency set with `uv` and executes the offline suite. Because the tests substitute `MemorySaver` and mock structured outputs, CI needs **no PostgreSQL service and no API key** — the same suite that runs locally in seconds runs unchanged on a runner.

A second job runs `uv lock --check`, so a dependency edit that forgets to re-lock fails the build instead of drifting silently.

---

## 📂 Project Structure

```text
langgraph-incident-sentinel/
├── .env.example
├── .gitattributes             # LF line-ending normalization for cross-platform checkouts
├── .github/
│   └── workflows/ci.yml       # CI: locked deps, offline async suite, lockfile drift check
├── .gitignore
├── .python-version            # Dev interpreter pin (3.12) for uv / pyenv / mise
├── docker-compose.yaml        # Local PostgreSQL 16 instance for checkpoint persistence
├── pyproject.toml             # Dependencies, dev extras & pytest config
├── uv.lock                    # Committed lockfile for reproducible environments
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py               # Lazy LLM factory & .env loading (import-safe, no credentials)
│   ├── state.py                # TypedDict state schema & head+tail bounded reducer
│   ├── audit.py                # Append-only audit_events table: write-ahead, fail-closed stores
│   ├── auth.py                 # Bearer-token identities, role -> permission table, fail-closed deps
│   ├── duties.py               # Incident-level separation of duties (opener cannot decide)
│   ├── resilience.py           # LLM timeout, bounded retries, stable stop reasons
│   ├── expiry.py               # Approval window: TTL config, clock, deadline check
│   ├── errors.py               # Stable machine-readable error codes and the error response model
│   ├── guardrails.py           # Deterministic CLI command allowlist grammar & denylist policy
│   ├── tools.py                # Async mock K8s, Git, and metrics observability tools
│   ├── nodes.py                # Async planner, workers, structured synthesizer, HITL node
│   ├── graph.py                # StateGraph wiring, Send() map-reduce, cycle & safety edges
│   └── api.py                  # Stateless FastAPI webhook endpoints for Slack/PagerDuty HITL
├── scripts/
│   ├── __init__.py
│   ├── run_incident.py         # Async CLI runner with AsyncPostgresSaver & crash resume
│   └── time_travel.py          # Async state history inspection, rewinding & state forking
└── tests/
    ├── __init__.py
    ├── test_llm_resilience.py  # Timeouts, retry classification, stop states
    ├── test_approval_expiry.py # Approval window, late-decision refusal and audit
    ├── test_graph_routing.py   # Offline async pytest suite for routing, reducers & guardrails
    ├── test_guardrails.py      # Adversarial grammar tests: chaining, substitution, scope escapes
    ├── test_auth.py            # Identity loading, bearer parsing, config validation
    ├── test_api_auth.py        # Webhook 401/403/503, role separation, approver recording
    ├── test_permissions.py     # Role -> permission table, union of roles, fail-closed, new-role flexibility
    ├── test_separation_of_duties.py  # Config-time conflicts, opener-cannot-decide at API and node
    ├── test_error_codes.py     # Every error response carries a stable code; OpenAPI documents them
    ├── test_audit.py           # Audit event validation, in-memory and log stores
    ├── test_api_audit.py       # Write-ahead, fail-closed and retry behaviour through the webhooks
    ├── test_audit_postgres.py  # Real-PostgreSQL table tests (need SENTINEL_TEST_DATABASE_URL)
    ├── auth_support.py         # Synthetic test-only tokens and identity provider
    └── test_api.py             # Async HTTP lifecycle tests for alert & approval webhooks
```
