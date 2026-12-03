"""Every error response carries a stable, machine-readable ``code``.

``detail`` stays human-readable and may be reworded; ``code`` is the contract callers
branch on, so the two 503s (authentication not configured versus audit store down) and
the 401/403 pair can be told apart without parsing prose.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from src.api import create_app
from src.audit import AuditError, AuditEvent, InMemoryAuditStore
from src.auth import IdentityProvider
from src.errors import (
    AUDIT_UNAVAILABLE,
    AUTH_NOT_CONFIGURED,
    FORBIDDEN,
    INCIDENT_NOT_AWAITING_APPROVAL,
    INCIDENT_NOT_FOUND,
    INVALID_CREDENTIALS,
    VALIDATION_ERROR,
    ApiError,
)
from src.nodes import DiagnosisOutput
from tests.auth_support import (
    ALERT_HEADERS,
    APPROVER_HEADERS,
    UNKNOWN_TOKEN,
    bearer,
    make_identity_provider,
)


def _wire_llm(mock_get_llm) -> None:
    structured = MagicMock()
    structured.ainvoke = AsyncMock(
        return_value=DiagnosisOutput(
            hypothesis="OOMKilled.",
            confidence_score=0.95,
            proposed_command="kubectl rollout undo deployment/checkout-api",
        )
    )
    mock_get_llm.return_value.with_structured_output.return_value = structured


def _client(app) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://sentinel.test")


class DownAuditStore(InMemoryAuditStore):
    async def record(self, event: AuditEvent) -> None:
        raise AuditError("audit store unavailable")


def _app(identity=None, audit=None):
    return create_app(
        MemorySaver(),
        identity=identity if identity is not None else make_identity_provider(),
        audit=audit,
    )


def _assert_error(response, status: int, code: str) -> dict:
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"detail", "code"}, body
    assert body["code"] == code
    return body


@pytest.mark.asyncio
async def test_invalid_credentials_are_401_with_a_code_and_the_challenge_header():
    async with _client(_app()) as client:
        missing = await client.post("/webhooks/approve", json={"thread_id": "i", "decision": "yes"})
        wrong = await client.post(
            "/webhooks/approve",
            json={"thread_id": "i", "decision": "yes"},
            headers=bearer(UNKNOWN_TOKEN),
        )

    for response in (missing, wrong):
        _assert_error(response, 401, INVALID_CREDENTIALS)
        assert response.headers["www-authenticate"] == "Bearer"
    assert missing.json() == wrong.json()


@pytest.mark.asyncio
async def test_the_wrong_role_is_403_forbidden():
    async with _client(_app()) as client:
        response = await client.post(
            "/webhooks/approve",
            json={"thread_id": "i", "decision": "yes"},
            headers=ALERT_HEADERS,
        )
    _assert_error(response, 403, FORBIDDEN)


@pytest.mark.asyncio
async def test_unconfigured_authentication_is_a_503_with_its_own_code():
    async with _client(_app(identity=IdentityProvider.from_entries([]))) as client:
        response = await client.post(
            "/webhooks/alert",
            json={"incident_id": "i", "alert_summary": "s"},
            headers=ALERT_HEADERS,
        )
    _assert_error(response, 503, AUTH_NOT_CONFIGURED)


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_an_unavailable_audit_store_is_a_503_with_a_different_code(mock_get_llm):
    _wire_llm(mock_get_llm)
    async with _client(_app(audit=DownAuditStore())) as client:
        response = await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-1", "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )
    _assert_error(response, 503, AUDIT_UNAVAILABLE)


@pytest.mark.asyncio
async def test_the_two_503s_and_the_two_auth_failures_are_distinguishable_by_code():
    codes = {INVALID_CREDENTIALS, FORBIDDEN, AUTH_NOT_CONFIGURED, AUDIT_UNAVAILABLE}
    assert len(codes) == 4


@pytest.mark.asyncio
async def test_an_unknown_incident_is_404_with_a_code():
    async with _client(_app()) as client:
        response = await client.post(
            "/webhooks/approve",
            json={"thread_id": "does-not-exist", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )
    _assert_error(response, 404, INCIDENT_NOT_FOUND)


@pytest.mark.asyncio
@patch("src.nodes.get_llm")
async def test_deciding_twice_is_409_with_a_code(mock_get_llm):
    _wire_llm(mock_get_llm)
    async with _client(_app()) as client:
        await client.post(
            "/webhooks/alert",
            json={"incident_id": "inc-409", "alert_summary": "502 errors"},
            headers=ALERT_HEADERS,
        )
        await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-409", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )
        second = await client.post(
            "/webhooks/approve",
            json={"thread_id": "inc-409", "decision": "yes"},
            headers=APPROVER_HEADERS,
        )
    _assert_error(second, 409, INCIDENT_NOT_AWAITING_APPROVAL)


@pytest.mark.asyncio
async def test_validation_errors_are_422_with_a_code_and_the_field_details():
    async with _client(_app()) as client:
        response = await client.post(
            "/webhooks/alert",
            json={"incident_id": "has\nnewline", "alert_summary": "s"},
            headers=ALERT_HEADERS,
        )

    body = _assert_error(response, 422, VALIDATION_ERROR)
    assert isinstance(body["detail"], list) and body["detail"]
    assert body["detail"][0]["loc"][-1] == "incident_id"


@pytest.mark.asyncio
async def test_error_detail_never_contains_credentials():
    async with _client(_app()) as client:
        response = await client.post(
            "/webhooks/approve",
            json={"thread_id": "i", "decision": "yes"},
            headers=bearer(UNKNOWN_TOKEN),
        )
    assert UNKNOWN_TOKEN not in response.text


def test_api_error_exposes_status_code_and_detail():
    error = ApiError(418, "teapot", "short and stout")
    assert (error.status_code, error.code, error.detail) == (418, "teapot", "short and stout")


def test_the_openapi_schema_documents_the_error_responses():
    schema = _app().openapi()
    approve = schema["paths"]["/webhooks/approve"]["post"]["responses"]
    alert = schema["paths"]["/webhooks/alert"]["post"]["responses"]

    for responses in (approve, alert):
        assert {"401", "403", "503"} <= set(responses)
    assert {"404", "409"} <= set(approve)
    assert "ErrorResponse" in schema["components"]["schemas"]
