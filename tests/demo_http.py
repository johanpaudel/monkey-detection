"""Run the local demo against an ephemeral Uvicorn server and an isolated database."""

import os
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

import httpx
import uvicorn

from backend.app import create_app


def check(root):
    with httpx.Client(base_url=root, trust_env=False, timeout=5) as client:

        def request(
            path, token=None, data=None, method=None, expected=200, headers=None
        ):
            headers = dict(headers or {})
            if token:
                headers["Authorization"] = "Bearer " + token
            r = client.request(
                method or ("POST" if data is not None else "GET"),
                "/api/v1/" + path,
                headers=headers,
                json=data,
            )
            assert r.status_code == expected, (path, r.status_code)
            if expected == 200 and r.headers.get("content-type") == "image/jpeg":
                return r.content
            return r.json()

        def login(name, flow="login"):
            c = request("auth/challenge", data=dict(name=name, flow=flow))
            return request(
                "auth/verify",
                data=dict(
                    challenge=c["challenge"],
                    code=c["demo_code"],
                    factor=c["demo_factor"],
                ),
            )["token"]

        if client.get("/").status_code == 200:
            assert "flutter_bootstrap.js" in client.get("/").text
            assert client.get("/main.dart.js").status_code == 200
            print("Flutter web bundle served")
        staff = login("municipal")
        viewer = login("first_demo", "register")
        second = login("bimal")
        rid = request("requests", viewer, {"alias": "Lake Walk"})["id"]
        assert request("cameras", viewer) == []
        gid = request("requests/" + rid, staff, {"action": "approved"})["id"]
        request("grants", staff, dict(name="bimal", alias="Lake Walk"))
        request("device", viewer, dict(enabled=True), "PUT")
        end = monotonic() + 40
        while not (alerts := request("alerts", viewer)) and monotonic() < end:
            sleep(0.5)
        assert alerts, "No simulated delivery"
        eid = alerts[0]["id"]
        assert request("events/" + eid, viewer)["simulated"]
        print("Recorded one synthetic visit before any live session")
        cid = request("cameras", viewer)[0]["id"]
        base = "cameras/" + cid
        sessions = {
            who: {"X-Playback": request(base + "/sessions", who, {})["id"]}
            for who in [viewer, second]
        }

        def frame(who, code=200):
            return request(base + "/frame", who, headers=sessions[who], expected=code)

        assert frame(viewer).startswith(b"\xff\xd8")
        before = frame(second)
        start = monotonic()
        request("grants/" + gid, staff, method="DELETE")
        frame(viewer, 404)
        elapsed = monotonic() - start
        assert elapsed < 5
        request("events/" + eid, viewer, expected=404)
        assert not request("alerts", viewer)
        sleep(1.2)
        assert before != frame(second)
        request("logout", viewer, {})
        request("me", viewer, expected=401)
        print(
            f"First denied frame in {elapsed:.3f}s. Second feed advanced. History, alerts and logout verified."
        )


if __name__ == "__main__":
    os.environ["MUNICIPAL_MODE"] = "demo"
    with TemporaryDirectory() as temp, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        app = create_app("sqlite:///" + temp + "/demo.db")
        server = uvicorn.Server(
            uvicorn.Config(
                app, access_log=False, proxy_headers=False, log_level="warning"
            )
        )
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            check(f"http://127.0.0.1:{sock.getsockname()[1]}")
        finally:
            server.should_exit = True
            thread.join()
