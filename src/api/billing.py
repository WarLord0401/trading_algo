"""Razorpay subscription webhook verification and idempotent entitlement updates."""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime, timezone

from src.api.db import BackendRepository


def verify_razorpay_signature(raw_body: bytes, signature: str, secret: str) -> bool:
    if not signature or not secret:
        return False
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature.strip())


def _unix_to_iso(ts: int | float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def process_razorpay_event(repo: BackendRepository, event_id: str, payload: dict) -> dict:
    """Process a verified Razorpay subscription webhook idempotently."""
    event_type = str(payload.get("event") or "")
    inserted = repo.record_webhook_event(event_id=event_id, event_type=event_type, payload=payload)
    if not inserted:
        return {"status": "duplicate_ignored", "event_id": event_id, "event_type": event_type}

    sub_entity = (
        payload.get("payload", {})
        .get("subscription", {})
        .get("entity", {})
    )
    notes = sub_entity.get("notes") or {}
    user_id = str(notes.get("user_id") or "").strip()
    user_email = str(notes.get("email") or f"{user_id}@placeholder.local").strip()
    sub_id = str(sub_entity.get("id") or "").strip()
    plan_id = str(sub_entity.get("plan_id") or "pro_monthly").strip()

    if not user_id or not sub_id:
        return {"status": "ignored_missing_metadata", "event_id": event_id, "event_type": event_type}

    repo.ensure_user(user_id=user_id, email=user_email)

    current_start = _unix_to_iso(sub_entity.get("current_start"))
    current_end = _unix_to_iso(sub_entity.get("current_end") or sub_entity.get("charge_at"))

    if event_type in {"subscription.activated", "subscription.charged", "subscription.resumed"}:
        sub_status = "active"
        ent_status = "active"
        plan_tier = "pro"
    elif event_type in {"subscription.halted", "subscription.paused"}:
        sub_status = "halted"
        ent_status = "inactive"
        plan_tier = "free"
    elif event_type in {"subscription.cancelled", "subscription.completed"}:
        sub_status = "cancelled" if event_type == "subscription.cancelled" else "completed"
        ent_status = "expired"
        plan_tier = "free"
    else:
        sub_status = str(sub_entity.get("status") or "created")
        ent_status = "inactive"
        plan_tier = "free"

    repo.upsert_subscription_and_entitlement(
        user_id=user_id,
        provider_subscription_id=sub_id,
        plan_id=plan_id,
        sub_status=sub_status,
        current_start=current_start,
        current_end=current_end,
        raw_payload=payload,
        entitlement_status=ent_status,
        plan_tier=plan_tier,
        active_until=current_end,
    )
    return {
        "status": "processed",
        "event_id": event_id,
        "event_type": event_type,
        "user_id": user_id,
        "entitlement_status": ent_status,
    }
