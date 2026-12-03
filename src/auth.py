"""Bearer-token authentication and permission-based authorisation for the webhooks.

Endpoints require a *permission*, never a role name. A role is a named bundle of
permissions, and ``ROLE_PERMISSIONS`` below is the single place that defines them:

=============  ==================  ====================================================
role           permission          what it allows
=============  ==================  ====================================================
``alerts``     ``incident:open``   ``POST /webhooks/alert``: a monitoring source
``approver``   ``incident:decide``  ``POST /webhooks/approve``: a human on call
=============  ==================  ====================================================

An alert source can therefore never approve its own proposal, and an approver cannot
inject alerts. The caller's identity comes only from the verified credential; nothing
in a request body is trusted as identity.

Separation of duties is enforced in code. ``CONFLICTING_PERMISSIONS`` lists permissions
that no single identity (or role) may hold together; today, ``incident:open`` with
``incident:decide``. A violating configuration stops the service at startup. The same
rule is applied per incident at the action boundary (``src/duties.py``): the actor who
opened an incident cannot decide it.

Adding a role later (for example a read-only ``viewer`` or an ``auditor``) is a new
entry in ``ROLE_PERMISSIONS`` plus, if it guards a new action, a new permission and an
endpoint that requires it. Existing endpoints and the identity configuration format
(``roles: [...]``) do not change. Unknown roles are rejected at startup, and a principal
holding a role that is not in the table is granted nothing.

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
from types import MappingProxyType
from typing import Any

from fastapi import Header, Request

from src.errors import AUTH_NOT_CONFIGURED, FORBIDDEN, INVALID_CREDENTIALS, ApiError

# Permissions: what an endpoint checks. Named ``<resource>:<action>``.
OPEN_INCIDENT = "incident:open"
DECIDE_INCIDENT = "incident:decide"
PERMISSIONS = frozenset({OPEN_INCIDENT, DECIDE_INCIDENT})

# Roles: what an identity is configured with. Bundles of permissions.
ALERTS = "alerts"
APPROVER = "approver"

# The single source of truth for what each role may do. Read-only at runtime.
ROLE_PERMISSIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        ALERTS: frozenset({OPEN_INCIDENT}),
        APPROVER: frozenset({DECIDE_INCIDENT}),
    }
)
ROLES = frozenset(ROLE_PERMISSIONS)

# Separation of duties: no single identity, and no single role, may hold every permission
# in one of these groups. Whoever can *open* an incident must not be able to *decide* it.
# (The same rule is enforced per incident at the action boundary: see ``src/duties.py``.)
CONFLICTING_PERMISSIONS: tuple[frozenset[str], ...] = (
    frozenset({OPEN_INCIDENT, DECIDE_INCIDENT}),
)


def _conflict(permissions: frozenset[str]) -> frozenset[str] | None:
    for group in CONFLICTING_PERMISSIONS:
        if group <= permissions:
            return group
    return None


def validate_role_table(table: Mapping[str, frozenset[str]]) -> None:
    """Refuse a malformed role table. A typo or a conflicting bundle stops the service at
    import instead of silently granting or denying access."""
    for role, granted in table.items():
        if not granted <= PERMISSIONS:
            raise RuntimeError(f"role {role!r} grants an unknown permission")
        if _conflict(granted) is not None:
            raise RuntimeError(
                f"role {role!r} bundles permissions that must stay separate "
                "(separation of duties)"
            )


validate_role_table(ROLE_PERMISSIONS)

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

    @property
    def permissions(self) -> frozenset[str]:
        """Union of the permissions of every role held. An unknown role grants nothing."""
        granted: frozenset[str] = frozenset()
        for role in self.roles:
            granted |= ROLE_PERMISSIONS.get(role, frozenset())
        return granted

    def has_permission(self, permission: str) -> bool:
        return permission in self.permissions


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

            held: frozenset[str] = frozenset()
            for role in roles:
                held |= ROLE_PERMISSIONS.get(role, frozenset())
            if _conflict(held) is not None:
                raise IdentityConfigError(
                    f"{where}: roles {sorted(map(str, roles))} combine permissions that "
                    "must stay separate (separation of duties); use separate identities"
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


def require_permission(permission: str):
    """FastAPI dependency: authenticate the caller and require ``permission``.

    An unknown permission name raises immediately, when the route is declared, so a
    typo cannot become an endpoint that silently denies everyone or allows anyone.
    """
    if permission not in PERMISSIONS:
        raise ValueError(f"unknown permission {permission!r}; known: {sorted(PERMISSIONS)}")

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

        if not principal.has_permission(permission):
            # The permission is logged for operators but never disclosed to the caller.
            audit_log.warning(
                "auth_failed reason=forbidden actor=%s required_permission=%s path=%s",
                principal.actor_id,
                permission,
                request.url.path,
            )
            raise ApiError(403, FORBIDDEN, "Not permitted for this credential.")

        return principal

    return dependency
