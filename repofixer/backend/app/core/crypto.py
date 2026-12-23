"""Cryptographic helpers for GitHub App JWTs, encrypted token storage, sessions, and webhooks."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


class CryptoConfigError(ValueError):
    """Raised when required cryptographic configuration is missing or invalid."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def derive_aes256_key(raw_secret: str) -> bytes:
    """Derive a 32-byte AES-GCM key from APP_ENCRYPTION_KEY using HKDF-SHA256."""
    secret = raw_secret.strip()
    if not secret:
        raise CryptoConfigError("APP_ENCRYPTION_KEY is required for token encryption")
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=b"repofixer-token-cipher-v1",
        info=b"github-oauth-installation-tokens",
    )
    return hkdf.derive(secret.encode("utf-8"))


class TokenCipher:
    """Authenticated AES-256-GCM encryption for persisted GitHub tokens."""

    def __init__(self, raw_secret: str) -> None:
        self._key = derive_aes256_key(raw_secret)
        self._aesgcm = AESGCM(self._key)

    def encrypt(self, plaintext: str, *, associated_data: str = "") -> str:
        if not plaintext:
            return ""
        nonce = os.urandom(12)
        aad = associated_data.encode("utf-8") if associated_data else None
        ciphertext = self._aesgcm.encrypt(nonce, plaintext.encode("utf-8"), aad)
        return f"v1:{_b64url_encode(nonce)}:{_b64url_encode(ciphertext)}"

    def decrypt(self, token_blob: str, *, associated_data: str = "") -> str:
        if not token_blob:
            return ""
        parts = token_blob.split(":")
        if len(parts) != 3 or parts[0] != "v1":
            raise CryptoConfigError("Unsupported encrypted token format")
        nonce = _b64url_decode(parts[1])
        ciphertext = _b64url_decode(parts[2])
        aad = associated_data.encode("utf-8") if associated_data else None
        plaintext = self._aesgcm.decrypt(nonce, ciphertext, aad)
        return plaintext.decode("utf-8")


def sign_github_app_jwt(
    app_id: str,
    private_key_pem: str,
    *,
    now: int | None = None,
    ttl_seconds: int = 540,
) -> str:
    """Create a short-lived RS256 JWT for GitHub App authentication (<= 10 minutes)."""
    if not app_id.strip():
        raise CryptoConfigError("GITHUB_APP_ID is required")
    if not private_key_pem.strip():
        raise CryptoConfigError("GITHUB_APP_PRIVATE_KEY is required")
    issued_at = (int(time.time()) if now is None else now) - 30
    exp = issued_at + min(max(60, ttl_seconds), 600)
    header = _b64url_encode(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps({"iat": issued_at, "exp": exp, "iss": app_id.strip()}, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    private_key = serialization.load_pem_private_key(
        private_key_pem.replace("\\n", "\n").encode("utf-8"),
        password=None,
    )
    if not isinstance(private_key, rsa.RSAPrivateKey):
        raise CryptoConfigError("GITHUB_APP_PRIVATE_KEY must be an RSA private key")
    signature = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{header}.{payload}.{_b64url_encode(signature)}"


def sign_session_token(payload: dict[str, Any], session_secret: str) -> str:
    """Sign a session payload using HMAC-SHA256."""
    secret = session_secret.strip()
    if not secret:
        raise CryptoConfigError("APP_SESSION_SECRET is required")
    body = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64url_encode(sig)}"


def verify_session_token(token: str, session_secret: str) -> dict[str, Any] | None:
    """Verify an HMAC-SHA256 signed session token and check expiration."""
    secret = session_secret.strip()
    if not secret or not token or "." not in token:
        return None
    body, sig_b64 = token.split(".", 1)
    expected_sig = hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        return None
    if not hmac.compare_digest(expected_sig, actual_sig):
        return None
    try:
        data = json.loads(_b64url_decode(body).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    exp = data.get("exp")
    if not isinstance(exp, (int, float)) or exp <= time.time():
        return None
    return data


def verify_github_webhook_signature(payload_bytes: bytes, signature_header: str | None, webhook_secret: str) -> bool:
    """Verify GitHub X-Hub-Signature-256 header using constant-time comparison."""
    secret = webhook_secret.strip()
    if not secret or not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header.strip())
