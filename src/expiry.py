"""Approval expiry.

A remediation proposal is a statement about the cluster *at the time it was made*. An
approval that arrives hours later is approving something nobody has looked at since, so
every proposal carries a deadline. ``open_approval_node`` stamps it when the incident
reaches the approval step, and the remediation node refuses a decision that arrives after
it: nothing is executed, the incident is closed with the outcome ``expired``, and the
attempt is audited.

The deadline is measured against a clock that is read when the decision is *received*, not
when the proposal was drafted, and it is enforced in the node (the action boundary) so it
holds for every caller of the graph, not just the webhook.

Incidents already paused before this feature existed have no deadline on record. They are
allowed through with a warning rather than stranded, because refusing them would turn a
deployment into an outage for whoever is mid-incident.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone

Clock = Callable[[], float]

TTL_ENV = "SENTINEL_APPROVAL_TTL_SECONDS"
DEFAULT_TTL_SECONDS = 3600
MIN_TTL_SECONDS = 60
MAX_TTL_SECONDS = 86400

expiry_log = logging.getLogger("sentinel.audit")


class ApprovalTtlError(ValueError):
    """The configured approval window is not usable. Stops the service at startup."""


def validate_ttl(seconds: object) -> int:
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise ApprovalTtlError("approval TTL must be a whole number of seconds")
    if not MIN_TTL_SECONDS <= seconds <= MAX_TTL_SECONDS:
        raise ApprovalTtlError(
            f"approval TTL must be between {MIN_TTL_SECONDS} and {MAX_TTL_SECONDS} seconds"
        )
    return seconds


def ttl_from_env(environ: Mapping[str, str] | None = None) -> int:
    """Read ``SENTINEL_APPROVAL_TTL_SECONDS``. Unset means the default (one hour)."""
    source = os.environ if environ is None else environ
    raw = source.get(TTL_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_TTL_SECONDS
    try:
        value = int(raw.strip())
    except ValueError:
        # Never echo the value back.
        raise ApprovalTtlError(f"{TTL_ENV} must be a whole number of seconds") from None
    return validate_ttl(value)


def iso(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).isoformat(timespec="seconds")


def is_expired(expires_at: float | None, now: float) -> bool:
    """True once ``now`` reaches the deadline. No recorded deadline never expires."""
    return expires_at is not None and now >= expires_at


def system_clock() -> float:
    return time.time()
