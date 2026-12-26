"""Authentication (password hashing, JWT) and role/entitlement guards."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.api.config import ApiSettings
from src.api.db import BackendRepository

_BEARER = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    email: str
    role: str


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=16384, r=8, p=1)
    return f"scrypt${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str | None) -> bool:
    if not stored_hash or not stored_hash.startswith("scrypt$"):
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3:
        return False
    _, salt, expected_hex = parts
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=16384, r=8, p=1)
    return hmac.compare_digest(dk.hex(), expected_hex)


def issue_access_token(user_id: str, email: str, role: str, secret: str, ttl_hours: int = 24) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "aud": "authenticated",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=ttl_hours)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm="HS256")


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    norm = ts.replace("Z", "+00:00")
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_entitlement_active(entitlement: dict | None, now_utc: datetime | None = None) -> bool:
    if not entitlement:
        return False
    if entitlement.get("status") != "active":
        return False
    active_until = _parse_iso_utc(entitlement.get("active_until"))
    if active_until is None:
        return False
    now = now_utc or datetime.now(timezone.utc)
    return active_until > now


def get_settings(request: Request) -> ApiSettings:
    return request.app.state.settings


def get_repo(request: Request) -> BackendRepository:
    return request.app.state.repo


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_BEARER),
    settings: ApiSettings = Depends(get_settings),
    repo: BackendRepository = Depends(get_repo),
) -> AuthenticatedUser:
    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
        )
    try:
        payload = jwt.decode(
            creds.credentials,
            settings.supabase_jwt_secret,
            algorithms=["HS256"],
            options={"verify_aud": False},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {exc}",
        ) from exc

    user_id = str(payload.get("sub") or "").strip()
    email = str(payload.get("email") or "").strip().lower()
    if not user_id or not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing sub or email claim",
        )
    profile = repo.ensure_user(user_id=user_id, email=email)
    return AuthenticatedUser(user_id=user_id, email=email, role=str(profile.get("role") or "user"))


def require_active_entitlement(
    user: AuthenticatedUser = Depends(get_current_user),
    repo: BackendRepository = Depends(get_repo),
) -> AuthenticatedUser:
    if user.role == "admin":
        return user
    ent = repo.get_entitlement(user.user_id)
    if is_entitlement_active(ent):
        return user
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Active subscription required",
    )


def require_admin(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required",
        )
    return user
