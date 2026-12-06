"""LLM timeouts, bounded retries and explicit stop states."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from src.api import create_app
from src.audit import InMemoryAuditStore
from src.graph import build_graph, route_after_synthesis
from src.nodes import DiagnosisOutput
from src.resilience import (
    ATTEMPTS_ENV,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_TIMEOUT_SECONDS,
    LLM_ERROR,
    LLM_UNAVAILABLE,
    MAX_DELAY_SECONDS,
    TIMEOUT_ENV,
    LlmConfigError,
    LlmStopped,
    attempts_from_env,
    backoff_delay,
    call_with_retries,
    is_retryable,
    timeout_from_env,
)
from tests.auth_support import ALERT_HEADERS, make_identity_provider

SAFE_COMMAND = "kubectl rollout undo deployment/checkout-api"
GOOD = DiagnosisOutput(
    hypothesis="OOMKilled.", confidence_score=0.95, proposed_command=SAFE_COMMAND
)


class HttpError(Exception):
    def __init__(self, status_code: int, message: str = "provider said no") -> None:
        super().__init__(message)
        self.status_code = status_code


def _no_sleep():
    return patch("src.resilience._sleep", AsyncMock())


# --- configuration --------------------------------------------------------------------


def test_defaults_and_overrides():
    assert timeout_from_env({}) == DEFAULT_TIMEOUT_SECONDS
    assert attempts_from_env({}) == DEFAULT_MAX_ATTEMPTS
    assert timeout_from_env({TIMEOUT_ENV: " 45 "}) == 45
    assert attempts_from_env({ATTEMPTS_ENV: "5"}) == 5
    assert attempts_from_env({ATTEMPTS_ENV: " "}) == DEFAULT_MAX_ATTEMPTS


@pytest.mark.parametrize("value", ["abc", "1.5", "0", "-1", "121"])
def test_a_bad_timeout_stops_startup(value):
    with pytest.raises(LlmConfigError):
        timeout_from_env({TIMEOUT_ENV: value})


@pytest.mark.parametrize("value", ["abc", "0", "6", "-2"])
def test_a_bad_attempt_count_stops_startup(value):
    with pytest.raises(LlmConfigError):
        attempts_from_env({ATTEMPTS_ENV: value})


def test_config_errors_do_not_echo_the_value():
    with pytest.raises(LlmConfigError) as excinfo:
        timeout_from_env({TIMEOUT_ENV: "hunter2-secret"})
    assert "hunter2-secret" not in str(excinfo.value)


# --- classification -------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError(),
        asyncio.TimeoutError(),
        ConnectionError("reset"),
        HttpError(408),
        HttpError(429),
        HttpError(500),
        HttpError(503),
        HttpError(599),
        openai.APIConnectionError(request=httpx.Request("POST", "https://x.invalid")),
        openai.APITimeoutError(request=httpx.Request("POST", "https://x.invalid")),
    ],
)
def test_transient_failures_are_retryable(exc):
    assert is_retryable(exc)


@pytest.mark.parametrize(
    "exc",
    [HttpError(400), HttpError(401), HttpError(403), HttpError(404), HttpError(422),
     ValueError("bad"), KeyError("x"), RuntimeError("boom")],
)
def test_failures_retrying_cannot_fix_are_not_retryable(exc):
    assert not is_retryable(exc)


def test_a_boolean_status_is_not_mistaken_for_an_http_status():
    assert not is_retryable(SimpleNamespace(status_code=True))  # type: ignore[arg-type]


def test_backoff_is_exponential_capped_and_jittered():
    ceilings = [backoff_delay(n, rng=lambda: 1.0) for n in range(1, 8)]
    assert ceilings == [1.0, 2.0, 4.0, 8.0, 8.0, 8.0, 8.0]
    assert all(backoff_delay(n, rng=lambda: 0.0) == 0.0 for n in range(1, 5))
    assert max(ceilings) == MAX_DELAY_SECONDS


# --- the retry loop -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_success_on_the_first_attempt_does_not_sleep():
    call = AsyncMock(return_value="ok")
    with _no_sleep() as sleep:
        assert await call_with_retries(lambda: call(), timeout=1, max_attempts=3) == "ok"
    assert call.await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_transient_failure_is_retried_with_backoff_then_succeeds():
    call = AsyncMock(side_effect=[HttpError(429), HttpError(503), "ok"])
    with _no_sleep() as sleep:
        result = await call_with_retries(
            lambda: call(), timeout=1, max_attempts=3, rng=lambda: 1.0
        )
    assert result == "ok"
    assert call.await_count == 3
    assert [c.args[0] for c in sleep.await_args_list] == [1.0, 2.0]


@pytest.mark.asyncio
async def test_persistent_transient_failure_stops_after_exactly_max_attempts():
    call = AsyncMock(side_effect=HttpError(503))
    with _no_sleep() as sleep:
        with pytest.raises(LlmStopped) as excinfo:
            await call_with_retries(lambda: call(), timeout=1, max_attempts=3)
    assert excinfo.value.reason == LLM_UNAVAILABLE
    assert excinfo.value.attempts == 3
    assert call.await_count == 3
    assert sleep.await_count == 2  # no pointless sleep after the last attempt


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [HttpError(401), HttpError(400), ValueError("bad")])
async def test_a_non_retryable_failure_stops_at_once(exc):
    call = AsyncMock(side_effect=exc)
    with _no_sleep() as sleep:
        with pytest.raises(LlmStopped) as excinfo:
            await call_with_retries(lambda: call(), timeout=1, max_attempts=5)
    assert excinfo.value.reason == LLM_ERROR
    assert call.await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_hung_call_is_cut_off_by_the_per_attempt_timeout():
    async def hang():
        await asyncio.sleep(30)

    with _no_sleep():
        started = asyncio.get_running_loop().time()
        with pytest.raises(LlmStopped) as excinfo:
            await call_with_retries(hang, timeout=0.05, max_attempts=2)
        elapsed = asyncio.get_running_loop().time() - started
    assert excinfo.value.reason == LLM_UNAVAILABLE
    assert elapsed < 2


@pytest.mark.asyncio
async def test_provider_messages_never_reach_the_stop_or_the_logs(caplog):
    secret = "sk-live-VERY-SECRET-key and prompt text"
    call = AsyncMock(side_effect=HttpError(401, secret))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LlmStopped) as excinfo:
            await call_with_retries(lambda: call(), timeout=1, max_attempts=3)
    assert secret not in str(excinfo.value)
    assert secret not in caplog.text
    assert "HttpError" in caplog.text and "401" in caplog.text


@pytest.mark.asyncio
async def test_cancellation_is_not_swallowed():
    async def cancelled():
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await call_with_retries(cancelled, timeout=1, max_attempts=3)


# --- inside the graph -------------------------------------------------------------------


def _llm(mock_get_llm, side_effect) -> MagicMock:
    structured = MagicMock()
    structured.ainvoke = AsyncMock(side_effect=side_effect)
    mock_get_llm.return_value.with_structured_output.return_value = structured
    return structured


def test_a_stop_reason_routes_to_escalate_before_anything_else():
    base = {"iteration": 0, "confidence_score": 0.99, "guardrail_error": ""}
    assert route_after_synthesis({**base, "stop_reason": LLM_UNAVAILABLE}) == "escalate"
    assert route_after_synthesis({**base, "iteration": 9, "stop_reason": LLM_ERROR}) == "escalate"
    assert route_after_synthesis({**base, "stop_reason": ""}) != "escalate"


async def _run(graph, thread: str) -> dict:
    config = {"configurable": {"thread_id": thread}}
    async for _ in graph.astream(
        {
            "incident_id": thread,
            "alert_summary": "502 errors",
            "findings": [],
            "iteration": 0,
            "guardrail_error": "",
        },
        config,
        stream_mode="updates",
    ):
        pass
    return await graph.aget_state(config)


@pytest.mark.asyncio
@patch("src.nodes.execute_remediation_cli")
@patch("src.nodes.get_llm")
async def test_an_unusable_model_ends_the_incident_in_an_explicit_state(mock_get_llm, mock_execute):
    structured = _llm(mock_get_llm, HttpError(503))
    graph = build_graph(MemorySaver(), llm_timeout=1, llm_max_attempts=3)
    with _no_sleep():
        snapshot = await _run(graph, "inc-llm-1")

    assert structured.ainvoke.await_count == 3
    assert snapshot.next == ()
    assert snapshot.values["stop_reason"] == LLM_UNAVAILABLE
    assert snapshot.values["remediation_result"].startswith("ESCALATED (llm_unavailable)")
    assert not snapshot.values.get("proposed_command")
    mock_execute.assert_not_called()


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_a_transient_failure_that_recovers_leaves_no_trace_but_a_retry(mock_get_llm):
    structured = _llm(mock_get_llm, [HttpError(429), GOOD])
    graph = build_graph(MemorySaver(), llm_timeout=1, llm_max_attempts=3)
    with _no_sleep():
        snapshot = await _run(graph, "inc-llm-2")

    assert structured.ainvoke.await_count == 2
    assert snapshot.next == ("remediate",)  # paused for approval as usual
    assert not snapshot.values.get("stop_reason")
    first, second = (c.args[0] for c in structured.ainvoke.call_args_list)
    assert first == second  # a retry repeats the same prompt


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_a_hung_model_is_cut_off_inside_the_graph(mock_get_llm):
    async def hang(_prompt):
        await asyncio.sleep(30)

    structured = MagicMock()
    structured.ainvoke = hang
    mock_get_llm.return_value.with_structured_output.return_value = structured
    graph = build_graph(MemorySaver(), llm_timeout=0.05, llm_max_attempts=2)
    with _no_sleep():
        snapshot = await _run(graph, "inc-llm-3")
    assert snapshot.values["stop_reason"] == LLM_UNAVAILABLE


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_a_bad_key_is_not_retried(mock_get_llm):
    structured = _llm(mock_get_llm, HttpError(401, "Incorrect API key sk-xyz"))
    graph = build_graph(MemorySaver(), llm_timeout=1, llm_max_attempts=3)
    with _no_sleep():
        snapshot = await _run(graph, "inc-llm-4")
    assert structured.ainvoke.await_count == 1
    assert snapshot.values["stop_reason"] == LLM_ERROR
    assert "sk-xyz" not in str(snapshot.values)


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_through_the_webhooks_a_stopped_incident_is_visible_and_cannot_be_approved(
    mock_get_llm, monkeypatch
):
    monkeypatch.setenv(ATTEMPTS_ENV, "2")
    _llm(mock_get_llm, HttpError(503))
    app = create_app(MemorySaver(), identity=make_identity_provider(), audit=InMemoryAuditStore())
    from tests.auth_support import APPROVER_HEADERS

    with _no_sleep():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as client:
            opened = await client.post(
                "/webhooks/alert",
                json={"incident_id": "inc-llm-5", "alert_summary": "502 errors"},
                headers=ALERT_HEADERS,
            )
            late = await client.post(
                "/webhooks/approve",
                json={"thread_id": "inc-llm-5", "decision": "yes"},
                headers=APPROVER_HEADERS,
            )

    body = opened.json()
    assert opened.status_code == 202
    assert body["status"] == "stopped"
    assert body["interrupt"] is None
    assert body["state"]["stop_reason"] == LLM_UNAVAILABLE
    assert body["state"]["remediation_result"].startswith("ESCALATED")
    assert late.status_code == 409
    assert late.json()["code"] == "incident_not_awaiting_approval"
