"""Generate a webhook credential and the configuration entry for it.

    uv run python scripts/generate_token.py <actor_id> <role>[,<role>]

Roles: ``alerts`` (monitoring source that opens incidents) and ``approver`` (a human who
decides). Prefer one role per credential so an alert source can never approve.

The token is printed once and is not stored anywhere: give it to the caller, and add the
printed JSON object (which holds only the token's SHA-256 digest) to the
``SENTINEL_IDENTITIES`` array.
"""

import json
import secrets
import sys

from src.auth import IdentityConfigError, IdentityProvider, hash_token


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2

    actor_id, roles = argv[1], [role.strip() for role in argv[2].split(",") if role.strip()]
    token = secrets.token_urlsafe(32)
    entry = {"actor_id": actor_id, "roles": roles, "token_sha256": hash_token(token)}

    try:
        IdentityProvider.from_entries([entry])  # reuse the server's own validation
    except IdentityConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print("Token (shown once, give it to the caller, do not commit it):")
    print(f"  {token}\n")
    print("Add this object to the SENTINEL_IDENTITIES JSON array:")
    print(json.dumps(entry))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
