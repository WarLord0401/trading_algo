"""Subscriber-facing FastAPI application (auth, entitlements, watchlists, holdings, snapshots)."""

from __future__ import annotations

import hmac
import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.api.auth import (
    AuthenticatedUser,
    get_current_user,
    get_repo,
    get_settings,
    hash_password,
    is_entitlement_active,
    issue_access_token,
    require_active_entitlement,
    require_admin,
    verify_password,
)
from src.api.billing import process_razorpay_event, verify_razorpay_signature
from src.api.config import ApiSettings
from src.api.db import BackendRepository


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=6, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class WatchlistCreate(BaseModel):
    ticker: str = Field(min_length=1, max_length=32)
    notes: str | None = Field(default=None, max_length=500)


class HoldingCreate(BaseModel):
    ticker: str = Field(min_length=1, max_length=32)
    quantity: float = Field(gt=0)
    avg_price: float = Field(ge=0)
    platform: str | None = Field(default=None, max_length=64)


class SnapshotPublishRequest(BaseModel):
    snapshot_key: str = Field(min_length=1, max_length=128)
    market_date: str = Field(min_length=10, max_length=10)
    model_version: str = Field(min_length=1, max_length=64)
    model_hash: str = Field(min_length=8, max_length=128)
    published_at_utc: str
    freshness_status: str = "fresh"
    source_watermarks: dict = Field(default_factory=dict)
    briefing_summary: dict = Field(default_factory=dict)
    items: list[dict] = Field(default_factory=list)


def _compute_freshness(snapshot: dict, stale_after_hours: int) -> dict:
    pub_raw = snapshot.get("published_at_utc", "")
    pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
    if pub_dt.tzinfo is None:
        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
    age = datetime.now(timezone.utc) - pub_dt.astimezone(timezone.utc)
    is_stale = age > timedelta(hours=stale_after_hours)
    return {
        "is_stale": is_stale,
        "age_hours": round(age.total_seconds() / 3600.0, 2),
        "freshness_status": "stale" if is_stale else snapshot.get("freshness_status", "fresh"),
    }


def _seed_default_admin(repo: BackendRepository, cfg: ApiSettings) -> None:
    existing = repo.get_user_by_email(cfg.default_admin_email)
    if existing:
        return
    repo.ensure_user(
        user_id=str(uuid4()),
        email=cfg.default_admin_email,
        full_name="Default Admin",
        password_hash=hash_password(cfg.default_admin_password),
        role="admin",
    )


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    cfg = settings or ApiSettings.from_env()
    repo = BackendRepository(cfg.database_url)
    repo.init_schema()
    _seed_default_admin(repo, cfg)

    app = FastAPI(title="Market Intelligence API", version="0.1.0")
    app.state.settings = cfg
    app.state.repo = repo

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict:
        snap = repo.get_latest_snapshot()
        if not snap:
            return {"status": "ok", "snapshot_available": False}
        fresh = _compute_freshness(snap, cfg.stale_after_hours)
        return {
            "status": "ok",
            "snapshot_available": True,
            "market_date": snap["market_date"],
            "published_at_utc": snap["published_at_utc"],
            **fresh,
        }

    @app.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
    def register(
        body: RegisterRequest,
        r: BackendRepository = Depends(get_repo),
        s: ApiSettings = Depends(get_settings),
    ) -> dict:
        email = body.email.strip().lower()
        if r.get_user_by_email(email):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")
        user_id = str(uuid4())
        user = r.ensure_user(
            user_id=user_id,
            email=email,
            full_name=body.full_name,
            password_hash=hash_password(body.password),
            role="user",
        )
        token = issue_access_token(user_id=user_id, email=email, role="user", secret=s.supabase_jwt_secret)
        return {"access_token": token, "token_type": "bearer", "user": user}

    @app.post("/api/auth/login")
    def login(
        body: LoginRequest,
        r: BackendRepository = Depends(get_repo),
        s: ApiSettings = Depends(get_settings),
    ) -> dict:
        user = r.get_user_by_email(body.email)
        if not user or not verify_password(body.password, user.get("password_hash")):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
        token = issue_access_token(
            user_id=user["user_id"],
            email=user["email"],
            role=user["role"],
            secret=s.supabase_jwt_secret,
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": {
                "user_id": user["user_id"],
                "email": user["email"],
                "full_name": user.get("full_name"),
                "role": user["role"],
            },
        }

    @app.get("/api/admin/users")
    def admin_list_users(
        _admin: AuthenticatedUser = Depends(require_admin),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        return {"items": r.list_users()}

    @app.get("/api/me")
    def me(
        user: AuthenticatedUser = Depends(get_current_user),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        ent = r.get_entitlement(user.user_id)
        return {
            "user_id": user.user_id,
            "email": user.email,
            "role": user.role,
            "entitlement": ent,
            "has_active_access": user.role == "admin" or is_entitlement_active(ent),
        }

    @app.get("/api/watchlists")
    def list_watchlists(
        user: AuthenticatedUser = Depends(get_current_user),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        return {"items": r.list_watchlist(user.user_id)}

    @app.post("/api/watchlists", status_code=status.HTTP_201_CREATED)
    def add_watchlist(
        body: WatchlistCreate,
        user: AuthenticatedUser = Depends(get_current_user),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        return r.add_watchlist(user.user_id, body.ticker, body.notes)

    @app.delete("/api/watchlists/{ticker}")
    def delete_watchlist(
        ticker: str,
        user: AuthenticatedUser = Depends(get_current_user),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        deleted = r.delete_watchlist(user.user_id, ticker)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticker not in watchlist")
        return {"deleted": True, "ticker": ticker.strip().upper()}

    @app.get("/api/holdings")
    def list_holdings(
        user: AuthenticatedUser = Depends(get_current_user),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        return {"items": r.list_holdings(user.user_id)}

    @app.post("/api/holdings", status_code=status.HTTP_201_CREATED)
    def add_holding(
        body: HoldingCreate,
        user: AuthenticatedUser = Depends(get_current_user),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        return r.add_holding(
            user.user_id,
            body.ticker,
            body.quantity,
            body.avg_price,
            body.platform,
        )

    @app.delete("/api/holdings/{holding_id}")
    def delete_holding(
        holding_id: int,
        user: AuthenticatedUser = Depends(get_current_user),
        r: BackendRepository = Depends(get_repo),
    ) -> dict:
        deleted = r.delete_holding(user.user_id, holding_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Holding not found")
        return {"deleted": True, "id": holding_id}

    @app.get("/api/briefing")
    def get_briefing(
        _user: AuthenticatedUser = Depends(require_active_entitlement),
        r: BackendRepository = Depends(get_repo),
        s: ApiSettings = Depends(get_settings),
    ) -> dict:
        snap = r.get_latest_snapshot()
        if not snap:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No published snapshot yet")
        fresh = _compute_freshness(snap, s.stale_after_hours)
        return {**snap, **fresh}

    @app.get("/api/stocks/{ticker}")
    def get_stock_from_snapshot(
        ticker: str,
        _user: AuthenticatedUser = Depends(require_active_entitlement),
        r: BackendRepository = Depends(get_repo),
        s: ApiSettings = Depends(get_settings),
    ) -> dict:
        snap = r.get_latest_snapshot()
        if not snap:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No published snapshot yet")
        target = ticker.strip().upper()
        match = next((it for it in snap["items"] if str(it.get("ticker", "")).upper() == target), None)
        if not match:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"{target} not in latest snapshot")
        fresh = _compute_freshness(snap, s.stale_after_hours)
        return {
            "market_date": snap["market_date"],
            "published_at_utc": snap["published_at_utc"],
            "model_version": snap["model_version"],
            **fresh,
            "stock": match,
        }

    @app.post("/api/internal/snapshots")
    def publish_snapshot(
        body: SnapshotPublishRequest,
        x_publisher_key: str = Header(default=""),
        r: BackendRepository = Depends(get_repo),
        s: ApiSettings = Depends(get_settings),
    ) -> dict:
        if not x_publisher_key or not hmac.compare_digest(x_publisher_key, s.publisher_api_key):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid publisher key")
        return r.publish_snapshot(**body.model_dump())

    @app.post("/api/webhooks/razorpay")
    async def razorpay_webhook(
        request: Request,
        x_razorpay_signature: str = Header(default=""),
        x_razorpay_event_id: str = Header(default=""),
        r: BackendRepository = Depends(get_repo),
        s: ApiSettings = Depends(get_settings),
    ) -> dict:
        raw_body = await request.body()
        if not verify_razorpay_signature(raw_body, x_razorpay_signature, s.razorpay_webhook_secret):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid webhook signature")
        payload = json.loads(raw_body.decode("utf-8"))
        event_id = x_razorpay_event_id or str(payload.get("event_id") or payload.get("created_at") or "")
        if not event_id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing webhook event id")
        return process_razorpay_event(r, event_id=event_id, payload=payload)

    return app


app = create_app()
