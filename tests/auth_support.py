"""Shared fixtures for authenticated webhook tests.

The tokens below are synthetic, test-only values. Real deployments generate tokens with
``scripts/generate_token.py`` and configure only their SHA-256 digests.
"""

from src.auth import ALERTS, APPROVER, IdentityProvider, hash_token

ALERT_TOKEN = "test-alert-token-0000000000000000000000000000"
APPROVER_TOKEN = "test-approver-token-111111111111111111111111"
SECOND_APPROVER_TOKEN = "test-approver2-token-22222222222222222222222"
UNKNOWN_TOKEN = "test-unknown-token-333333333333333333333333"

ALERT_ACTOR = "pagerduty-webhook"
APPROVER_ACTOR = "alice.oncall"
SECOND_APPROVER_ACTOR = "bob.oncall"


def make_identity_provider() -> IdentityProvider:
    return IdentityProvider.from_entries(
        [
            {
                "actor_id": ALERT_ACTOR,
                "roles": [ALERTS],
                "token_sha256": hash_token(ALERT_TOKEN),
            },
            {
                "actor_id": APPROVER_ACTOR,
                "roles": [APPROVER],
                "token_sha256": hash_token(APPROVER_TOKEN),
            },
            {
                "actor_id": SECOND_APPROVER_ACTOR,
                "roles": [APPROVER],
                "token_sha256": hash_token(SECOND_APPROVER_TOKEN),
            },
        ]
    )


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


ALERT_HEADERS = bearer(ALERT_TOKEN)
APPROVER_HEADERS = bearer(APPROVER_TOKEN)
SECOND_APPROVER_HEADERS = bearer(SECOND_APPROVER_TOKEN)
