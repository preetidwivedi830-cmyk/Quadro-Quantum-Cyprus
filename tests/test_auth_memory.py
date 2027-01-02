import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quadro_quantum_cyprus" / "quadro_quantum_cyprus"))
import auth_memory as auth


class AuthMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        app = FastAPI()
        with patch.dict(os.environ, {"ANJAY_COOKIE_SECURE": "false"}):
            auth.install(app, Path(self.temp.name))
        self.app = app

    def test_guests_are_isolated_and_cannot_clear_without_csrf(self):
        with TestClient(self.app) as a, TestClient(self.app) as b:
            sa = a.get("/auth/session").json()
            sb = b.get("/auth/session").json()
            self.assertNotEqual(sa["csrf"], sb["csrf"])
            with auth.connect() as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)
            auth.remember("guest:first", "hello", "answer")
            self.assertEqual(b.post("/auth/memory/clear").status_code, 403)
            self.assertEqual(a.post("/auth/memory/clear", headers={"X-Anjay-CSRF": sa["csrf"]}).status_code, 200)
            self.assertEqual(auth.count("guest:first"), 2)

    def test_account_storage_is_scoped_and_persistent(self):
        auth.remember("user:one", "my question", "my answer")
        auth.remember("user:two", "other question", "other answer")
        self.assertIn("my question", auth.context("user:one"))
        self.assertNotIn("other question", auth.context("user:one"))
        self.assertEqual(auth.count("user:two"), 2)
        self.assertTrue(auth.DB_PATH.is_file())

    def test_google_unconfigured_and_logout_rotates_guest(self):
        with TestClient(self.app) as client:
            before = client.get("/auth/session").json()
            if not auth.enabled:
                self.assertEqual(client.get("/auth/google").status_code, 503)
            self.assertEqual(client.post("/auth/logout", headers={"X-Anjay-CSRF": before["csrf"]}).status_code, 200)
            after = client.get("/auth/session").json()
            self.assertNotEqual(before["csrf"], after["csrf"])
            self.assertFalse(after["signed_in"])


if __name__ == "__main__":
    unittest.main()
