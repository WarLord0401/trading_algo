"""Configuration for the subscriber-facing FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ApiSettings:
    database_url: str
    supabase_jwt_secret: str
    razorpay_webhook_secret: str
    publisher_api_key: str
    cors_origins: tuple[str, ...]
    stale_after_hours: int = 36
    default_admin_email: str = "admin@marketintel.local"
    default_admin_password: str = "user*123"

    @classmethod
    def from_env(cls) -> "ApiSettings":
        origins_raw = os.getenv("API_CORS_ORIGINS", "http://127.0.0.1:8765,http://localhost:3000")
        origins = tuple(o.strip() for o in origins_raw.split(",") if o.strip())
        return cls(
            database_url=os.getenv("DATABASE_URL", "sqlite:///data/app_backend_dev.db"),
            supabase_jwt_secret=os.getenv("SUPABASE_JWT_SECRET", "dev-insecure-jwt-secret-change-me"),
            razorpay_webhook_secret=os.getenv("RAZORPAY_WEBHOOK_SECRET", "dev-insecure-webhook-secret"),
            publisher_api_key=os.getenv("PUBLISHER_API_KEY", "dev-insecure-publisher-key"),
            cors_origins=origins,
            stale_after_hours=int(os.getenv("SNAPSHOT_STALE_AFTER_HOURS", "36")),
            default_admin_email=os.getenv("DEFAULT_ADMIN_EMAIL", "admin@marketintel.local"),
            default_admin_password=os.getenv("DEFAULT_ADMIN_PASSWORD", "user*123"),
        )
