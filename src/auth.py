"""Bearer-token authentication and role authorisation for the webhooks.

Two roles, deliberately separate:

* ``alerts``   - may open an incident (``POST /webhooks/alert``): a monitoring source.
* ``approver`` - may decide on a paused incident (``POST /webhooks/approve``): a human.

An alert source can therefore never approve its own proposal, and an approver cannot
inject alerts. The caller's identity comes only from the verified credential; nothing
in a request body is trusted as identity.

Tokens are random secrets issued out of band (``scripts/generate_token.py``). The server
is configured with only their SHA-256 digests, so a leaked configuration cannot be
replayed as a credential. A plain SHA-256 digest is appropriate here because tokens are
high-entropy random values, not human-chosen passwords.

The service fails closed: with no identities configured, protected endpoints answer 503.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fastapi import Header, Request

from src.errors import AUTH_NOT_CONFIGURED, FORBIDDEN, INVALID_CREDENTIALS, ApiError

ALERTS = "alerts"
APPROVER = "approver"
ROLES = frozenset({ALERTS, APPROVER})

IDENTITIES_ENV = "SENTINEL_IDENTITIES"
MAX_IDENTITIES = 50
MAX_TOKEN_LENGTH = 512

_ACTOR_ID = re.compile(r"[A-Za-z0-9._@-]{1,64}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_ENTRY_FIELDS = frozenset({"actor_id", "roles", "token_sha256"})

audit_log = logging.getLogger("sentinel.audit")


class IdentityConfigError(ValueError):
    """Identity configuration is malformed. Messages never include token material."""


@dataclass(frozen=True)
class Principal:
    actor_id: str
    roles: frozenset[str]

    def has_role(self, role: str) -> bool:
        return role in self.roles


@dataclass(frozen=True)
class _Entry:
    principal: Principal
    digest: str


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def parse_bearer(header: str | None) -> str | None:
    """Return the token from ``Authorization: Bearer <token>``, or None if malformed."""
    if not header:
        return None
    parts = header.split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1]
    if not token or len(token) > MAX_TOKEN_LENGTH:
        return None
    return token


class IdentityProvider:
    def __init__(self, entries: Sequence[_Entry]) -> None:
        self._entries = tuple(entries)

    @property
    def configured(self) -> bool:
        return bool(self._entries)

    @classmethod
    def from_entries(cls, raw_entries: Sequence[Any]) -> IdentityProvider:
        if len(raw_entries) > MAX_IDENTITIES:
            raise IdentityConfigError(f"at most {MAX_IDENTITIES} identities are supported")

        entries: list[_Entry] = []
        actors: set[str] = set()
        digests: set[str] = set()

        for index, raw in enumerate(raw_entries):
            where = f"identity #{index + 1}"
            if not isinstance(raw, Mapping):
                raise IdentityConfigError(f"{where}: each identity must be an object")

            unexpected = set(raw) - _ENTRY_FIELDS
            missing = _ENTRY_FIELDS - set(raw)
            if unexpected:
                raise IdentityConfigError(f"{where}: unexpected field(s) {sorted(unexpected)}")
            if missing:
                raise IdentityConfigError(f"{where}: missing field(s) {sorted(missing)}")

            actor_id = raw["actor_id"]
            if not isinstance(actor_id, str) or not _ACTOR_ID.fullmatch(actor_id):
                raise IdentityConfigError(
                    f"{where}: actor_id must be 1-64 characters of letters, digits . _ @ -"
                )

            roles = raw["roles"]
            if not isinstance(roles, list) or not roles:
                raise IdentityConfigError(f"{where}: roles must be a non-empty list")
            unknown = [role for role in roles if role not in ROLES]
            if unknown:
                raise IdentityConfigError(
                    f"{where}: unknown role(s) {sorted(map(str, unknown))}; "
                    f"allowed: {sorted(ROLES)}"
                )

            digest = raw["token_sha256"]
            if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
                raise IdentityConfigError(
                    f"{where}: token_sha256 must be 64 lowercase hex characters"
                )

            if actor_id in actors:
                raise IdentityConfigError(f"{where}: duplicate actor_id")
            if digest in digests:
                raise IdentityConfigError(f"{where}: duplicate token digest")
            actors.add(actor_id)
            digests.add(digest)

            entries.append(_Entry(Principal(actor_id, frozenset(roles)), digest))

        return cls(entries)

    def resolve(self, token: str) -> Principal | None:
        presented = hash_token(token)
        match: Principal | None = None
        # Compare against every entry, without early exit, to avoid leaking which
        # configured token was closest.
        for entry in self._entries:
            if hmac.compare_digest(entry.digest, presented):
                match = entry.principal
        return match


def identity_from_env(environ: Mapping[str, str] | None = None) -> IdentityProvider:
    """Load identities from ``SENTINEL_IDENTITIES`` (a JSON array). Unset means none."""
    source = os.environ if environ is None else environ
    raw = source.get(IDENTITIES_ENV)
    if raw is None or not raw.strip():
        return IdentityProvider.from_entries([])
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        # Do not include the value or the parser's excerpt of it.
        raise IdentityConfigError(f"{IDENTITIES_ENV} is not valid JSON") from exc
    if not isinstance(parsed, list):
        raise IdentityConfigError(f"{IDENTITIES_ENV} must be a JSON array")
    return IdentityProvider.from_entries(parsed)


def _unauthorised() -> ApiError:
    return ApiError(
        401,
        INVALID_CREDENTIALS,
        "Invalid or missing credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_role(role: str):
    """FastAPI dependency: authenticate the caller and require ``role``."""

    async def dependency(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Principal:
        provider: IdentityProvider = request.app.state.identity
        if not provider.configured:
            raise ApiError(503, AUTH_NOT_CONFIGURED, "Authentication is not configured.")

        token = parse_bearer(authorization)
        principal = provider.resolve(token) if token is not None else None
        if principal is None:
            audit_log.warning(
                "auth_failed reason=%s path=%s",
                "missing" if not authorization else "invalid",
                request.url.path,
            )
            raise _unauthorised()

        if not principal.has_role(role):
            audit_log.warning(
                "auth_failed reason=forbidden actor=%s required_role=%s path=%s",
                principal.actor_id,
                role,
                request.url.path,
            )
            raise ApiError(403, FORBIDDEN, "Not permitted for this credential.")

        return principal

    return dependency
