"""Linear-time compatibility checks for legacy email and Web Push inputs."""
import base64
import re

_BASE64URL = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


def legacy_dotted_email(value: str, *, forbid_angle: bool = False) -> bool:
    """Match existing dotted-email syntax exactly, without regex backtracking.

    This is deliberately not an RFC mailbox parser or verification of ownership.
    """
    local, sep, domain = value.partition("@")
    return bool(sep and local and domain and "@" not in domain
                and "." in domain[1:-1]
                and not any(c.isspace() or (forbid_angle and c in "<>") for c in value))


def decode_fixed_base64url(value: str, size: int) -> bytes:
    """Preserve the existing Base64URL acceptance and decoded byte count."""
    if len(value) > 4 * ((size + 2) // 3) + 2:
        raise ValueError()
    unpadded = value.rstrip("=")
    if not unpadded or len(value) - len(unpadded) > 2 or not all(c in _BASE64URL for c in unpadded):
        raise ValueError()
    raw = base64.urlsafe_b64decode(value + "=" * ((-len(value)) % 4))
    if len(raw) != size:
        raise ValueError()
    return raw

# Search for the old privacy heuristic without restarting a greedy search
# at every character of a long non-email token. Each domain run follows one
# @ and stops before the next, so the total work is linear.
_PRIVATE_EMAIL_LOCAL_CHAR = re.compile(r"[\w.+-]")
_PRIVATE_EMAIL_DOMAIN = re.compile(r"[\w.-]+")
_PRIVATE_EMAIL_SUFFIX = re.compile(r"\.[a-z]{2}", re.IGNORECASE)


def contains_legacy_private_email(value: str) -> bool:
    """Preserve the old unanchored email privacy heuristic (not RFC validation)."""
    for match in re.finditer("@", value):
        at = match.start()
        if at == 0 or not _PRIVATE_EMAIL_LOCAL_CHAR.fullmatch(value[at - 1]):
            continue
        start = at + 1
        domain = _PRIVATE_EMAIL_DOMAIN.match(value, start)
        if domain and _PRIVATE_EMAIL_SUFFIX.search(value, start + 1, domain.end()):
            return True
    return False
