import hashlib
import hmac
import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
from fastapi.testclient import TestClient

from src.api.config import ApiSettings
from src.api.main import create_app


class TestApiMvpFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test_backend.db"
        self.settings = ApiSettings(
            database_url=f"sqlite:///{self.db_path.as_posix()}",
            supabase_jwt_secret="test-jwt-secret",
            razorpay_webhook_secret="test-rzp-secret",
            publisher_api_key="test-pub-key",
            cors_origins=("http://localhost:3000",),
            stale_after_hours=24,
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _token(self, user_id: str, email: str) -> dict[str, str]:
        tok = jwt.encode(
            {"sub": user_id, "email": email, "aud": "authenticated"},
            self.settings.supabase_jwt_secret,
            algorithm="HS256",
        )
        return {"Authorization": f"Bearer {tok}"}

    def _sign_webhook(self, body_bytes: bytes) -> str:
        return hmac.new(
            self.settings.razorpay_webhook_secret.encode("utf-8"),
            body_bytes,
            hashlib.sha256,
        ).hexdigest()

    def test_end_to_end_isolation_subscription_unlock_and_expiry(self) -> None:
        user_a = self._token("11111111-1111-1111-1111-111111111111", "a@example.com")
        user_b = self._token("22222222-2222-2222-2222-222222222222", "b@example.com")

        # 1. Unauthenticated blocked
        self.assertEqual(self.client.get("/api/watchlists").status_code, 401)
        self.assertEqual(self.client.get("/api/briefing").status_code, 401)

        # 2. User A saves watchlist & holding; User B cannot see or delete them
        r = self.client.post("/api/watchlists", json={"ticker": "infy", "notes": "watch"}, headers=user_a)
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json()["ticker"], "INFY")

        rh = self.client.post(
            "/api/holdings",
            json={"ticker": "TCS", "quantity": 5, "avg_price": 3800.0, "platform": "Dhan"},
            headers=user_a,
        )
        self.assertEqual(rh.status_code, 201)
        holding_id = rh.json()["id"]

        self.assertEqual(len(self.client.get("/api/watchlists", headers=user_a).json()["items"]), 1)
        self.assertEqual(len(self.client.get("/api/watchlists", headers=user_b).json()["items"]), 0)
        self.assertEqual(len(self.client.get("/api/holdings", headers=user_b).json()["items"]), 0)
        self.assertEqual(self.client.delete("/api/watchlists/INFY", headers=user_b).status_code, 404)
        self.assertEqual(self.client.delete(f"/api/holdings/{holding_id}", headers=user_b).status_code, 404)

        # 3. Free user A blocked from /api/briefing
        self.assertEqual(self.client.get("/api/briefing", headers=user_a).status_code, 403)

        # 4. Publish snapshot (bad key rejected, valid key succeeds)
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        snap_payload = {
            "snapshot_key": "2026-12-10:V0.9-Full",
            "market_date": "2026-12-10",
            "model_version": "V0.9-Full",
            "model_hash": "e5cf744b0f07557a",
            "published_at_utc": now_iso,
            "freshness_status": "fresh",
            "source_watermarks": {"market_daily_max_date": "2026-12-10"},
            "briefing_summary": {"universe_scored": 500},
            "items": [{"ticker": "INFY", "close": 1850.5, "p_rise": 0.62}],
        }
        self.assertEqual(
            self.client.post("/api/internal/snapshots", json=snap_payload, headers={"X-Publisher-Key": "wrong"}).status_code,
            401,
        )
        pub_res = self.client.post(
            "/api/internal/snapshots",
            json=snap_payload,
            headers={"X-Publisher-Key": self.settings.publisher_api_key},
        )
        self.assertEqual(pub_res.status_code, 200)

        # 5. Razorpay webhook: bad signature rejected
        future_ts = int(time.time()) + 86400 * 30
        act_payload = {
            "event": "subscription.activated",
            "payload": {
                "subscription": {
                    "entity": {
                        "id": "sub_test_001",
                        "plan_id": "plan_pro_monthly",
                        "status": "active",
                        "current_start": int(time.time()),
                        "current_end": future_ts,
                        "notes": {"user_id": "11111111-1111-1111-1111-111111111111", "email": "a@example.com"},
                    }
                }
            },
        }
        raw = json.dumps(act_payload).encode("utf-8")
        self.assertEqual(
            self.client.post(
                "/api/webhooks/razorpay",
                content=raw,
                headers={"X-Razorpay-Signature": "bad", "X-Razorpay-Event-Id": "evt_1"},
            ).status_code,
            401,
        )

        # 6. Valid webhook unlocks /api/briefing and /api/stocks/INFY; duplicate replay is idempotent
        sig = self._sign_webhook(raw)
        w1 = self.client.post(
            "/api/webhooks/razorpay",
            content=raw,
            headers={"X-Razorpay-Signature": sig, "X-Razorpay-Event-Id": "evt_1"},
        )
        self.assertEqual(w1.status_code, 200)
        self.assertEqual(w1.json()["status"], "processed")

        w_dup = self.client.post(
            "/api/webhooks/razorpay",
            content=raw,
            headers={"X-Razorpay-Signature": sig, "X-Razorpay-Event-Id": "evt_1"},
        )
        self.assertEqual(w_dup.status_code, 200)
        self.assertEqual(w_dup.json()["status"], "duplicate_ignored")

        brief = self.client.get("/api/briefing", headers=user_a)
        self.assertEqual(brief.status_code, 200)
        self.assertFalse(brief.json()["is_stale"])
        self.assertEqual(brief.json()["items"][0]["ticker"], "INFY")

        stk = self.client.get("/api/stocks/INFY", headers=user_a)
        self.assertEqual(stk.status_code, 200)
        self.assertEqual(stk.json()["stock"]["p_rise"], 0.62)

        # User B is still blocked
        self.assertEqual(self.client.get("/api/briefing", headers=user_b).status_code, 403)

        # 7. Subscription halted/cancelled blocks access again
        halt_payload = {
            "event": "subscription.halted",
            "payload": {
                "subscription": {
                    "entity": {
                        "id": "sub_test_001",
                        "plan_id": "plan_pro_monthly",
                        "status": "halted",
                        "current_end": future_ts,
                        "notes": {"user_id": "11111111-1111-1111-1111-111111111111", "email": "a@example.com"},
                    }
                }
            },
        }
        halt_raw = json.dumps(halt_payload).encode("utf-8")
        self.assertEqual(
            self.client.post(
                "/api/webhooks/razorpay",
                content=halt_raw,
                headers={"X-Razorpay-Signature": self._sign_webhook(halt_raw), "X-Razorpay-Event-Id": "evt_2"},
            ).status_code,
            200,
        )
        self.assertEqual(self.client.get("/api/briefing", headers=user_a).status_code, 403)

    def test_stale_snapshot_warning(self) -> None:
        old_iso = (datetime.now(timezone.utc) - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
        snap_payload = {
            "snapshot_key": "2026-12-08:V0.9-Full",
            "market_date": "2026-12-08",
            "model_version": "V0.9-Full",
            "model_hash": "e5cf744b0f07557a",
            "published_at_utc": old_iso,
            "freshness_status": "fresh",
            "source_watermarks": {},
            "briefing_summary": {},
            "items": [],
        }
        self.client.post(
            "/api/internal/snapshots",
            json=snap_payload,
            headers={"X-Publisher-Key": self.settings.publisher_api_key},
        )
        h = self.client.get("/health").json()
        self.assertTrue(h["snapshot_available"])
        self.assertTrue(h["is_stale"])
        self.assertEqual(h["freshness_status"], "stale")

    def test_default_admin_and_user_register_login_roles(self) -> None:
        # 1. Default admin login with user*123
        bad_admin = self.client.post(
            "/api/auth/login",
            json={"email": "admin@marketintel.local", "password": "wrong"},
        )
        self.assertEqual(bad_admin.status_code, 401)

        adm_res = self.client.post(
            "/api/auth/login",
            json={"email": "admin@marketintel.local", "password": "user*123"},
        )
        self.assertEqual(adm_res.status_code, 200)
        adm_body = adm_res.json()
        self.assertEqual(adm_body["user"]["role"], "admin")
        adm_hdr = {"Authorization": f"Bearer {adm_body['access_token']}"}

        # 2. Register normal user (always role='user')
        reg_res = self.client.post(
            "/api/auth/register",
            json={"email": "newuser@example.com", "password": "secret123", "full_name": "New User"},
        )
        self.assertEqual(reg_res.status_code, 201)
        self.assertEqual(reg_res.json()["user"]["role"], "user")
        usr_hdr = {"Authorization": f"Bearer {reg_res.json()['access_token']}"}

        # Duplicate registration rejected
        dup_res = self.client.post(
            "/api/auth/register",
            json={"email": "newuser@example.com", "password": "secret123"},
        )
        self.assertEqual(dup_res.status_code, 409)

        # Normal user cannot access admin endpoint
        self.assertEqual(self.client.get("/api/admin/users", headers=usr_hdr).status_code, 403)

        # Admin can list users and sees both admin and newuser
        users_res = self.client.get("/api/admin/users", headers=adm_hdr)
        self.assertEqual(users_res.status_code, 200)
        emails = {u["email"]: u["role"] for u in users_res.json()["items"]}
        self.assertEqual(emails["admin@marketintel.local"], "admin")
        self.assertEqual(emails["newuser@example.com"], "user")


if __name__ == "__main__":
    unittest.main()
