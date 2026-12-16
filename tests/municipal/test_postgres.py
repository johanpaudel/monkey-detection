"""Optional smoke check for an empty, isolated CI database."""

import os
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.engine import make_url

from backend.app import create_app


@skipUnless(os.environ.get("TEST_POSTGRES_URL"), "No isolated PostgreSQL configured")
class Postgres(TestCase):
    def test_migration_and_seed(self):
        url = os.environ["TEST_POSTGRES_URL"]
        self.assertEqual(make_url(url).database, "municipal_ci")
        with patch.dict(os.environ, MUNICIPAL_MODE="demo"):
            for _ in range(2):
                app = create_app(url, background=False)
                with TestClient(app) as client:
                    self.assertEqual(client.get("/api/v1/health").status_code, 200)
                    indexes = inspect(app.state.factory.kw["bind"]).get_indexes(
                        "grants"
                    )
                    self.assertTrue(
                        any(i["unique"] and i["name"] == "one_grant" for i in indexes)
                    )
