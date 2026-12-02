"""Isolated security helpers for legacy certification services.

No account, session, provider, or database work happens on import.
"""
import hashlib
import hmac
import secrets

OTP_PREFIX="pbkdf2-sha256-v1"
OTP_ROUNDS=310_000

def generate_otp():
    return f"{secrets.randbelow(1_000_000):06d}"

def encode_otp(code):
    salt=secrets.token_bytes(16)
    digest=hashlib.pbkdf2_hmac("sha256",code.encode("utf-8"),salt,OTP_ROUNDS)
    return f"{OTP_PREFIX}$"+salt.hex()+"$"+digest.hex()

def matches_otp(stored,supplied):
    if not isinstance(stored,str) or not isinstance(supplied,str):return False
    supplied=supplied.strip()
    if len(supplied)!=6 or not supplied.isascii() or not supplied.isdigit():return False
    if stored.startswith(OTP_PREFIX+"$"):
        try:
            _,salt,expected=stored.split("$")
            salt=bytes.fromhex(salt);expected=bytes.fromhex(expected)
            if len(salt)!=16 or len(expected)!=32:return False
            actual=hashlib.pbkdf2_hmac("sha256",supplied.encode("utf-8"),salt,OTP_ROUNDS)
            return hmac.compare_digest(actual,expected)
        except ValueError:return False
    # Only already-issued, short-lived pre-upgrade codes are accepted here.
    return len(stored)==6 and stored.isascii() and stored.isdigit() and hmac.compare_digest(stored,supplied)
