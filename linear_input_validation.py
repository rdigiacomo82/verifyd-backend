"""Linear-time compatibility checks for legacy email and Web Push inputs."""
import base64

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
