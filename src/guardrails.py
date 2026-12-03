"""Deterministic validation of remediation commands.

A proposed command (from the model or typed by an operator) is accepted only if it
matches one of a small number of exact forms. Anything else is refused. This is an
allowlist grammar, not a prefix check plus a denylist: a prefix check lets
``kubectl scale ... ; anything`` through, and a denylist can never be complete.

Policy decisions, deliberately narrow:

* only ``Deployment`` workloads (and single named pods for ``delete pod``);
* no namespace, context, kubeconfig or selector flags, so a command always acts on
  the executor's own default scope;
* replica counts are bounded to ``1..MAX_REPLICAS``; scaling to zero is an outage,
  not a remediation, and must be done by a human outside this path;
* ``set env`` accepts literal ``KEY=VALUE`` pairs only (no ``--from``, no secrets
  references, no removal).

The executor must still run the validated tokens without a shell. This module
reduces what can be proposed; it does not replace safe execution.
"""

from __future__ import annotations

import re

MAX_COMMAND_LENGTH = 300
MAX_REPLICAS = 20
MAX_ENV_PAIRS = 5
MAX_REVISION = 9999

ALLOWED_FORMS = (
    "kubectl rollout undo|restart|status deployment/<name>",
    "kubectl rollout undo deployment/<name> --to-revision=<n>",
    f"kubectl scale deployment/<name> --replicas=<1-{MAX_REPLICAS}>",
    "kubectl delete pod <pod-name>",
    "kubectl set env deployment/<name> KEY=VALUE [KEY=VALUE ...]",
)

# Defence in depth: obviously destructive patterns are named explicitly so the
# refusal says why. The grammar below is what actually keeps the surface small.
DENYLIST_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bkubectl\s+delete\s+(namespace|ns|node|pv|pvc)\b",
    r"\bdrop\s+(table|database)\b",
    r"\bmkfs\b",
    r":\(\)\{\s*:\|:&\s*\};:",  # Fork bomb
]

# Only these characters may appear at all. In particular there is no shell
# metacharacter (; & | $ ` < > ( ) ' " \ * ?), no newline or tab, and no
# non-ASCII character that could be a lookalike for a Latin letter.
_SAFE_CHARS = re.compile(r"[A-Za-z0-9 _./=:@+-]+")
_NAME = re.compile(r"[a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?")
_ENV_PAIR = re.compile(r"[A-Z_][A-Z0-9_]{0,62}=[A-Za-z0-9_.:/@+-]{0,200}")
_INT = re.compile(r"[0-9]{1,6}")

_ROLLOUT_VERBS = ("undo", "restart", "status")


def _refuse(why: str) -> tuple[bool, str]:
    # The reason is fed back into the next model prompt for self-correction, so it
    # states the rule and the allowed forms but never echoes the rejected text.
    return False, f"Command not permitted: {why}. Allowed forms: " + "; ".join(ALLOWED_FORMS)


def _parse_deployment(tokens: list[str]) -> tuple[str | None, list[str]]:
    """Return (deployment name, remaining tokens) or (None, tokens) if absent/invalid."""
    if not tokens:
        return None, tokens
    first = tokens[0]
    if first.startswith("deployment/"):
        name, rest = first.removeprefix("deployment/"), tokens[1:]
    elif first == "deployment" and len(tokens) >= 2:
        name, rest = tokens[1], tokens[2:]
    else:
        return None, tokens
    if not _NAME.fullmatch(name):
        return None, tokens
    return name, rest


def _check_rollout(args: list[str]) -> tuple[bool, str]:
    if not args or args[0] not in _ROLLOUT_VERBS:
        return _refuse("rollout supports only undo, restart or status")
    verb = args[0]
    name, rest = _parse_deployment(args[1:])
    if name is None:
        return _refuse("rollout needs a single valid deployment name")
    if not rest:
        return True, "OK"
    if verb == "undo" and len(rest) == 1 and rest[0].startswith("--to-revision="):
        value = rest[0].removeprefix("--to-revision=")
        if _INT.fullmatch(value) and 1 <= int(value) <= MAX_REVISION:
            return True, "OK"
        return _refuse("--to-revision must be a whole number")
    return _refuse("unexpected arguments after the deployment name")


def _check_scale(args: list[str]) -> tuple[bool, str]:
    name, rest = _parse_deployment(args)
    if name is None:
        return _refuse("scale needs a single valid deployment name")
    if len(rest) != 1 or not rest[0].startswith("--replicas="):
        return _refuse("scale needs exactly one --replicas=<n> argument")
    value = rest[0].removeprefix("--replicas=")
    if not _INT.fullmatch(value) or not 1 <= int(value) <= MAX_REPLICAS:
        return _refuse(f"replicas must be a whole number from 1 to {MAX_REPLICAS}")
    return True, "OK"


def _check_delete(args: list[str]) -> tuple[bool, str]:
    if len(args) != 2 or args[0] != "pod":
        return _refuse("delete supports only a single named pod")
    if not _NAME.fullmatch(args[1]):
        return _refuse("pod name is not a valid single resource name")
    return True, "OK"


def _check_set(args: list[str]) -> tuple[bool, str]:
    if not args or args[0] != "env":
        return _refuse("set supports only env")
    name, pairs = _parse_deployment(args[1:])
    if name is None:
        return _refuse("set env needs a single valid deployment name")
    if not 1 <= len(pairs) <= MAX_ENV_PAIRS:
        return _refuse(f"set env needs 1 to {MAX_ENV_PAIRS} KEY=VALUE pairs")
    if not all(_ENV_PAIR.fullmatch(pair) for pair in pairs):
        return _refuse("set env accepts only literal UPPER_CASE KEY=VALUE pairs")
    return True, "OK"


_HANDLERS = {
    "rollout": _check_rollout,
    "scale": _check_scale,
    "delete": _check_delete,
    "set": _check_set,
}


def validate_command_safety(command: str) -> tuple[bool, str]:
    """
    Validate a proposed remediation command against the allowlist grammar.

    Returns ``(is_safe, reason)``. ``reason`` is ``"OK"`` when accepted.
    """
    normalized = command.strip()
    if not normalized:
        return False, "Empty command proposed."

    for pattern in DENYLIST_PATTERNS:
        if re.search(pattern, normalized, re.IGNORECASE):
            return False, f"Blocked by security denylist pattern: `{pattern}`"

    if len(normalized) > MAX_COMMAND_LENGTH:
        return _refuse(f"command is longer than {MAX_COMMAND_LENGTH} characters")
    if not _SAFE_CHARS.fullmatch(normalized):
        return _refuse("command contains characters outside the permitted set")

    tokens = normalized.split()
    if len(tokens) < 2 or tokens[0] != "kubectl":
        return _refuse("command must be a kubectl command")

    handler = _HANDLERS.get(tokens[1])
    if handler is None:
        return _refuse("this kubectl subcommand is not permitted")
    return handler(tokens[2:])
