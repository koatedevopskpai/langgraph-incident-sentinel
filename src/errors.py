"""Stable, machine-readable error codes for the webhooks.

Every error response has the shape ``{"detail": ..., "code": ...}``:

* ``detail`` is human-readable text (a list of field errors for ``validation_error``). It
  may be reworded between releases, so do not parse it.
* ``code`` is the contract. It is a fixed lowercase identifier from the table below and
  is only ever added to, never repurposed.

==============================  ======  =================================================
code                            status  meaning
==============================  ======  =================================================
``invalid_credentials``         401     credential missing, malformed or unknown
``forbidden``                   403     valid credential, lacking the permission this endpoint
                                        requires
``separation_of_duties``        403     the actor who opened an incident cannot decide it;
                                        the incident stays open for a different approver
``auth_not_configured``         503     the service has no identities configured
``audit_unavailable``           503     the audit store could not be written; nothing was
                                        changed and the request can be retried
``incident_not_found``          404     no incident with that id
``incident_not_awaiting_approval``  409  the incident is not paused for a decision
``approval_expired``            409     the approval window had closed; the decision was
                                        refused, nothing ran and the incident is closed
``validation_error``            422     the request body failed validation
==============================  ======  =================================================

Codes never contain credentials, connection details or other internals.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

INVALID_CREDENTIALS = "invalid_credentials"
FORBIDDEN = "forbidden"
SEPARATION_OF_DUTIES = "separation_of_duties"
AUTH_NOT_CONFIGURED = "auth_not_configured"
AUDIT_UNAVAILABLE = "audit_unavailable"
INCIDENT_NOT_FOUND = "incident_not_found"
INCIDENT_NOT_AWAITING_APPROVAL = "incident_not_awaiting_approval"
APPROVAL_EXPIRED = "approval_expired"
VALIDATION_ERROR = "validation_error"


class ApiError(Exception):
    """An error with an HTTP status, a stable code and a human-readable detail."""

    def __init__(
        self,
        status_code: int,
        code: str,
        detail: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.headers = headers


class ErrorResponse(BaseModel):
    """The body of every error response."""

    detail: str | list[Any] = Field(description="Human-readable text; do not parse it.")
    code: str = Field(description="Stable machine-readable error code.")


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "code": exc.code},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(exc.errors()), "code": VALIDATION_ERROR},
        )


def error_responses(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI ``responses`` entries documenting ``ErrorResponse`` for the given statuses."""
    descriptions = {
        401: "Missing, malformed or unknown credential (invalid_credentials).",
        403: "Valid credential without the required permission (forbidden), or the actor "
        "who opened the incident tried to decide it (separation_of_duties).",
        404: "No incident with that id (incident_not_found).",
        409: "The incident is not awaiting approval (incident_not_awaiting_approval), or "
        "its approval window had closed (approval_expired).",
        422: "The request body failed validation (validation_error).",
        503: "Authentication is not configured (auth_not_configured) or the audit "
        "store is unavailable (audit_unavailable).",
    }
    return {
        status: {"model": ErrorResponse, "description": descriptions[status]}
        for status in statuses
    }
