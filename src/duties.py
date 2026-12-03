"""Incident-level separation of duties.

Configuration already stops one identity from holding both the permission to open and the
permission to decide (``src/auth.py``). This is the second layer, applied at the action
boundary: the actor who *opened* an incident may not *decide* it, whatever permissions
they hold. It is checked in the remediation node immediately before anything is recorded
or executed, so it protects every caller of the graph, not just the webhook.

The rule can only compare actors that were recorded. If an incident has no recorded
opener (for example it was started by code that did not set ``requested_by``) there is
nothing to compare and the check does not apply; the webhook and the CLI runner always
record the opener.
"""

from __future__ import annotations


class SeparationOfDutiesError(RuntimeError):
    """The actor deciding an incident is the actor who opened it."""


def ensure_distinct_actors(requested_by: str | None, approver: str) -> None:
    if requested_by and requested_by == approver:
        raise SeparationOfDutiesError("The actor who opened an incident cannot decide it.")
