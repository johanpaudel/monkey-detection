import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import create_app

API = "/api/v1"


class Demo(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.url = "sqlite:///" + directory.name + "/test.db"
        self.mode = patch.dict(os.environ, MUNICIPAL_MODE="demo")
        self.mode.start()
        self.addCleanup(self.mode.stop)
        self.start()

    def start(self):
        self.app = create_app(self.url, background=False)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.staff = self.login("municipal")
        self.a = self.login("asha")
        self.b = self.login("bimal")

    def call(self, path, token="", data=None, code=200, method=None):
        res = self.client.request(
            method or ("GET" if data is None else "POST"),
            API + path,
            headers={"Authorization": "Bearer " + token} if token else {},
            json=data,
        )
        self.assertEqual(
            res.status_code, code, (path, res.status_code, res.content[:120])
        )
        if res.headers.get("content-type") == "image/jpeg":
            return res.content
        return res.json()

    def login(self, name, flow="login", factor=True, code=200):
        box = self.call("/auth/challenge", data=dict(name=name, flow=flow))
        return self.call(
            "/auth/verify",
            data=dict(
                challenge=box["challenge"],
                code=box["demo_code"],
                factor=box["demo_factor"] if factor else "",
            ),
            code=code,
        ).get("token")

    def grant(self, name="asha", alias="Lake Walk", **kw):
        return self.call("/grants", self.staff, dict(name=name, alias=alias, **kw))[
            "id"
        ]


class Access(Demo):
    def test_closed_by_default(self):
        for mode in ("", "pilot", "production"):
            with patch.dict(os.environ, MUNICIPAL_MODE=mode):
                with self.assertRaises(RuntimeError):
                    create_app(self.url)
        self.login("municipal", factor=False, code=401)
        self.call("/me", "invalid", code=401)
        self.call("/auth/challenge", data=dict(name="evil", role="admin"), code=422)
        self.assertIn("paths", self.client.get("/openapi.json").json())

    def test_registration_rejection_and_recovery(self):
        token = self.login("new_user", "register")
        self.assertEqual(self.call("/me", token)["role"], "resident")
        self.assertEqual(set(self.call("/directory", token)[0]), {"alias", "ward"})
        self.assertEqual(self.call("/cameras", token), [])
        rid = self.call("/requests", token, dict(alias="Lake Walk"))["id"]
        self.call("/requests", token, dict(alias="Lake Walk"), 409)
        self.call("/requests/" + rid, token, dict(action="approved"), 403)
        self.call("/requests/" + rid, self.b, dict(action="withdrawn"), 404)
        self.call("/requests/" + rid, self.staff, dict(action="rejected"))
        self.assertEqual(self.call("/cameras", token), [])
        self.assertEqual(self.call("/requests", token)[0]["state"], "rejected")
        self.assertEqual(self.call("/requests", self.b), [])
        self.call("/audit", token, code=403)
        fresh = self.login("new_user", "recover")
        self.call("/me", token, code=401)
        self.call("/logout", fresh, {})
        self.call("/me", fresh, code=401)

    def test_competing_decisions_restart_and_suspension(self):
        rid = self.call("/requests", self.a, dict(alias="Lake Walk"))["id"]

        def approve(_):
            return self.client.post(
                API + "/requests/" + rid,
                headers={"Authorization": "Bearer " + self.staff},
                json=dict(action="approved"),
            ).status_code

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sorted(pool.map(approve, range(2))), [200, 409])
        self.start()
        self.assertEqual(len(self.call("/grants", self.staff)), 1)
        old = self.a
        uid = next(
            u["id"] for u in self.call("/users", self.staff) if u["name"] == "asha"
        )
        self.call("/users/" + uid + "/suspend", self.staff, {})
        self.call("/users/" + uid + "/activate", self.staff, {})
        self.call("/me", old, code=401)
        self.assertEqual(self.call("/cameras", self.login("asha")), [])

    def test_no_arbitrary_sources(self):
        site = self.call("/sites", self.staff)[0]["id"]
        data = dict(
            site=site,
            alias="Test",
            mask=[0, 0, 0.1, 0.2],
            zone=[0, 0, 1, 1],
            profile="hill",
        )
        self.call("/cameras", self.staff, {**data, "url": "file:///x"}, 422)
        self.call("/cameras", self.staff, {**data, "mask": [0, 1, 0, 0]}, 422)
        self.call("/cameras", self.a, data, 403)
        self.call("/cameras", self.staff, data)
