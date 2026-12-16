from datetime import datetime
from io import BytesIO
from time import monotonic, time
from unittest.mock import Mock

from PIL import Image
from sqlalchemy import select, update
from test_access import API, Demo

from backend.models import Camera, Grant, Job, Site
from backend.worker import KTM, dispatch, observe, patterns


class Streams(Demo):
    def setUp(self):
        super().setUp()
        self.worker = self.app.state.worker
        self.factory = self.app.state.factory
        self.gid = self.grant()
        self.grant("bimal")
        self.cid = self.call("/cameras", self.a)[0]["id"]
        self.path = "/cameras/" + self.cid
        for token in [self.a, self.b]:
            self.call("/device", token, {"enabled": True}, method="PUT")
        with self.factory.begin() as db:
            db.execute(update(Grant).values(start=time() - 60))

    def visit(self, deliver=True):
        for n in range(3):
            self.worker.tick(time() - 2 + n, 8 + n, deliver)

    def frame(self, user, sid, code=200, cid=None):
        r = self.client.get(
            API + "/cameras/" + (cid or self.cid) + "/frame",
            headers={"Authorization": "Bearer " + user, "X-Playback": sid},
        )
        self.assertEqual(r.status_code, code)
        if code == 200:
            self.assertIn("no-store", r.headers["cache-control"])
            self.assertTrue(r.content.startswith(b"\xff\xd8"))
        return r.content

    def test_cutoff_and_dispatch(self):
        self.visit(False)
        first, second = [
            self.call(self.path + "/sessions", u, {})["id"] for u in [self.a, self.b]
        ]
        self.assertEqual(self.frame(self.a, first), self.frame(self.b, second))
        self.frame(self.b, first, 404)
        other = next(
            c["id"] for c in self.call("/cameras", self.staff) if c["id"] != self.cid
        )
        self.frame(self.a, first, 404, other)
        self.call("/cameras/" + other + "/sessions", self.a, {}, 404)
        eid = self.call("/events", self.a)[0]["id"]
        self.call(
            "/events/" + eid + "/reviews", self.a, dict(decision="confirmed"), 403
        )
        self.call("/events/" + eid + "/reviews", self.a, dict(decision="incorrect"))
        self.assertEqual(self.call("/events/" + eid, self.staff)["feedback"], 1)
        start = monotonic()
        self.call("/grants/" + self.gid, self.staff, method="DELETE")
        self.frame(self.a, first, 404)
        elapsed = monotonic() - start
        print(f"Local revoke through first denied frame: {elapsed:.3f}s")
        self.assertLess(elapsed, 5)
        self.worker.tick(time(), 11)
        self.frame(self.b, second)
        self.assertEqual(self.call("/events", self.a), [])
        self.call("/events/" + eid, self.a, code=404)
        self.assertEqual(self.call("/alerts", self.a), [])
        self.assertEqual(self.call("/alerts", self.b)[0]["id"], eid)
        self.grant()
        self.call("/events/" + eid, self.a, code=404)
        self.frame(self.a, first, 404)
        self.call("/logout", self.b, {})
        self.frame(self.b, second, 401)

    def test_expired_and_muted(self):
        self.visit(False)
        sid = self.call(self.path + "/sessions", self.a, {})["id"]
        self.call(self.path + "/preferences", self.b, dict(muted=True), method="PUT")
        with self.factory.begin() as db:
            db.get(Grant, self.gid).expires = time() - 1
        self.frame(self.a, sid, 404)
        self.worker.tick(time(), 11)
        self.assertEqual(self.call("/metrics", self.staff)["jobs"], {"discarded": 2})
        self.assertEqual(self.call("/events", self.a), [])

    def test_scopes_and_encoded_mask(self):
        with self.factory.begin() as db:
            grant = db.get(Grant, self.gid)
            grant.events = grant.alerts = False
            db.scalar(select(Grant).where(Grant.id != self.gid)).live = False
        self.visit()
        self.assertEqual(self.call("/events", self.a), [])
        self.assertEqual(self.call("/alerts", self.a), [])
        visit = self.call("/events", self.b)[0]
        self.call("/events/" + visit["id"], self.a, code=404)
        self.call(self.path + "/sessions", self.b, {}, 404)
        sid = self.call(self.path + "/sessions", self.a, {})["id"]
        with Image.open(BytesIO(self.frame(self.a, sid))) as image:
            self.assertLess(max(image.getpixel((40, 320))), 5)
            self.assertGreater(max(image.getpixel((400, 320))), 50)

    def test_quiet_and_switched_device(self):
        self.visit(False)
        hour = datetime.now(KTM).hour
        self.call(
            self.path + "/preferences",
            self.a,
            dict(muted=False, quiet_from=hour, quiet_until=(hour + 2) % 24),
            method="PUT",
        )
        self.call("/logout", self.b, {})
        replacement = self.login("bimal")
        self.call("/device", replacement, {"enabled": True}, method="PUT")
        self.worker.tick(time(), 11)
        self.assertEqual(self.call("/metrics", self.staff)["jobs"], {"discarded": 2})
        self.assertEqual(self.call("/alerts", replacement), [])

    def test_independent_camera_fault_and_recovery(self):
        from unittest.mock import patch

        from backend.worker import render

        def fail_one(camera, *args):
            if camera.id == self.cid:
                raise RuntimeError("simulated decoder fault")
            return render(camera, *args)

        self.visit(False)
        with (
            self.assertLogs(level="ERROR"),
            patch("backend.worker.render", side_effect=fail_one),
        ):
            self.worker.tick()
        self.assertEqual(self.call("/cameras", self.a)[0]["state"], "unavailable")
        self.assertEqual(self.call("/events", self.a)[0]["state"], "uncertain")
        self.assertEqual(self.call("/alerts", self.a), [])
        self.assertNotIn(self.cid, self.worker.frames)
        self.assertEqual(len(self.worker.frames), 1)
        self.assertEqual(self.worker.stats["errors"], 1)
        self.worker.tick()
        self.assertEqual(len(self.worker.frames), 2)
        self.assertEqual(self.call("/cameras", self.a)[0]["state"], "live")

    def test_silent_offline_and_mask(self):
        self.visit(False)
        with self.factory.begin() as db:
            db.execute(update(Site).values(viewing=False))
        self.assertEqual(self.call("/cameras", self.a), [])
        self.worker.tick(time(), 11)
        self.assertEqual(self.call("/alerts", self.a), [])
        self.call(self.path + "/state", self.staff, dict(state="offline"))
        self.worker.tick()
        self.call(self.path + "/sessions", self.staff, {}, 503)
        self.assertEqual(
            {c["state"] for c in self.call("/cameras", self.staff)}, {"offline", "live"}
        )
        self.call(self.path + "/state", self.staff, dict(state="live"))
        self.worker.tick()
        sid = self.call(self.path + "/sessions", self.staff, {})["id"]
        with self.factory.begin() as db:
            db.get(Camera, self.cid).mask = []
        self.frame(self.staff, sid, 404)

    def test_transient_retry_then_stale(self):
        self.visit(False)
        sender = Mock(side_effect=TimeoutError())
        with self.factory.begin() as db:
            dispatch(db, time(), sender)
            dispatch(db, time(), sender)
            self.assertEqual(sender.call_count, 2)
            dispatch(db, time() + 40, sender)
            self.assertEqual(sender.call_count, 2)
            self.assertEqual(set(db.scalars(select(Job.state))), {"discarded"})

    def test_noise_troop_restart_and_return(self):
        base = time() - 25
        for n in range(5):
            self.worker.tick(base + n, n)
        self.assertEqual(self.call("/events", self.a), [])
        for n in range(5, 12):
            self.worker.tick(base + n, n)
        from backend.worker import Worker

        restarted = Worker(self.factory)
        restarted.tick(base + 12, 12)
        self.assertEqual(len(self.call("/events", self.a)), 1)
        for n in range(13, 21):
            restarted.tick(base + n, 25)
        self.assertEqual(self.call("/events", self.a)[0]["state"], "ended")
        with self.factory.begin() as db:
            camera = db.get(Camera, self.cid)
            observe(db, camera, patterns(10), base + 21, time(), "pattern-v1")
            self.assertEqual(camera.last_frame, base + 20)
        for n in range(22, 25):
            restarted.tick(base + n, 10)
        self.assertEqual(len(self.call("/events", self.a)), 2)

    def test_seven_cameras(self):
        import tracemalloc

        site = self.call("/sites", self.staff)[0]["id"]
        for n in range(5):
            self.call(
                "/cameras",
                self.staff,
                dict(
                    site=site,
                    alias=f"Test {n}",
                    zone=[0, 0, 1, 1],
                    mask=[0, 0, 0.2, 0.2],
                    profile="hill",
                ),
            )
        tracemalloc.start()
        start = monotonic()
        self.worker.tick()
        elapsed = monotonic() - start
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        for u in [self.a, self.b]:
            self.frame(u, self.call(self.path + "/sessions", u, {})["id"])
        self.assertEqual(self.worker.stats["pulls"], 7)
        self.assertEqual(self.worker.stats["inferences"], 7)
        print(
            f"7 sources, 2 viewers, tick {elapsed:.3f}s, Python peak {peak} bytes, {dict(self.worker.stats)}"
        )
