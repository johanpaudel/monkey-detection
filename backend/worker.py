"""One simulated source per camera. A single in-memory masked frame replaces the previous one."""

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from threading import Event, Thread
from time import monotonic, time
from zoneinfo import ZoneInfo

from PIL import Image, ImageDraw, ImageFont
from sqlalchemy import delete, select, update

from .models import Camera, Device, Incident, Job, Login, Playback, Preference, User
from .policy import permission, status, valid_rect

KTM = ZoneInfo("Asia/Kathmandu")


@dataclass(frozen=True)
class Rules:
    confidence: float = 0.55
    hits: int = 3
    window: int = 5
    span: float = 6
    quiet: float = 6
    stale: float = 3


def observe(db, camera, boxes, stamp, now, model, settings=Rules()):
    if not 0 <= now - stamp <= settings.stale or (
        camera.last_frame and stamp <= camera.last_frame
    ):
        return
    x, y, r, b = camera.zone
    detected = [
        box
        for box in boxes
        if len(box) == 5
        and valid_rect(box[:4])
        and settings.confidence <= box[4] <= 1
        and x < box[2]
        and y < box[3]
        and r > box[0]
        and b > box[1]
    ]
    gap = stamp - (camera.last_frame or stamp)
    camera.last_frame = stamp
    history = (
        []
        if gap > settings.stale
        else [
            v
            for v in camera.samples
            if 0 <= stamp - v[0] <= max(settings.span, settings.quiet + settings.stale)
        ]
    )
    camera.samples = (history + [[stamp, bool(detected)]])[-64:]
    hits = [
        t
        for t, positive in camera.samples[-settings.window :]
        if positive and stamp - t <= settings.span
    ]
    visit = db.scalar(
        select(Incident).filter(Incident.camera == camera.id, Incident.state != "ended")
    )
    if visit and gap > settings.stale:
        visit.state = "uncertain"
    if visit and not detected:
        # After an outage require a new, continuous quiet interval.
        if visit.state == "uncertain":
            if (
                history
                and not any(positive for _, positive in history)
                and stamp - history[0][0] >= settings.quiet
            ):
                visit.state = "ended"
        elif stamp - visit.last >= settings.quiet:
            visit.state = "ended"
        return
    if not detected:
        return
    confidence = max(box[4] for box in detected)
    if visit:
        visit.last = stamp
        visit.state = "active"
        if confidence >= visit.confidence:
            visit.confidence, visit.boxes = confidence, detected
    elif len(hits) >= settings.hits:
        visit = Incident(
            camera=camera.id,
            site=camera.site,
            version=camera.version,
            model=model,
            first=hits[0],
            last=stamp,
            created=now,
            confidence=confidence,
            boxes=detected,
            zone=camera.zone,
        )
        db.add(visit)
        db.flush()
        for device, login in db.execute(
            select(Device, Login)
            .join(Login, Device.login == Login.id)
            .where(Device.enabled, Login.expires > now)
        ):
            user = db.get(User, login.user)
            if permission(db, user, camera, "alerts", visit.first, now):
                db.add(Job(incident=visit.id, device=device.id, user=user.id, due=now))


def quiet(pref, now):
    if not pref:
        return False
    if pref.muted or pref.quiet_from is None:
        return pref.muted
    hour = datetime.fromtimestamp(now, KTM).hour
    start, end = pref.quiet_from, pref.quiet_until
    return start <= hour < end if start < end else hour >= start or hour < end


def dispatch(db, now, send=None, *, failed=()):
    jobs = (
        select(Job)
        .where(Job.state == "pending", Job.due <= now)
        .limit(100)
        .with_for_update(skip_locked=True)
    )
    for job in db.scalars(jobs):
        event = db.get(Incident, job.incident)
        camera = db.get(Camera, event.camera)
        device = db.get(Device, job.device)
        login = db.get(Login, device.login)
        user = db.get(User, job.user)
        pref = db.scalar(select(Preference).filter_by(user=user.id, camera=camera.id))
        if (
            camera.id in failed
            or not device.enabled
            or login.user != user.id
            or login.expires <= now
            or not permission(db, user, camera, "alerts", event.first, now)
            or quiet(pref, now)
            or status(camera, now) != "live"
            or event.state != "active"
            or not 0 <= now - event.last <= 3
            or now - event.created > 30
        ):
            job.state = "discarded"
            continue
        job.attempts += 1
        try:
            if send:
                send(device.id, job.id, "A new wildlife alert is available.")
            job.state = "recorded"
            job.delivered = now
        except TimeoutError:
            job.due = now + 2**job.attempts
            if job.attempts >= 3:
                job.state = "failed"
        except LookupError:
            device.enabled = False
            job.state = "failed"


def patterns(tick):
    n = tick % 30
    if n == 2 or (8 <= n < 19 and n != 13):
        x = 0.16 + n * 0.02
        return [[x, 0.43, x + 0.1, 0.66, 0.91], [x + 0.11, 0.51, x + 0.18, 0.68, 0.81]]
    return []


def render(camera, stamp, tick, boxes):
    hill = camera.profile == "hill"
    image = Image.new("RGB", (640, 360), "#ffda95" if hill else "#9ee1ee")
    draw = ImageDraw.Draw(image)
    draw.ellipse((460, 45, 540, 125), fill="#fff6ce")
    for i in range(-1, 5):
        draw.polygon(
            [(i * 180, 245), (i * 180 + 110, 70 + i % 2 * 50), (i * 180 + 255, 245)],
            fill="#496c55" if hill else "#467890",
        )
    draw.rectangle((0, 230, 640, 360), fill="#97b356" if hill else "#1f7583")
    for i in range(11):
        x = (i * 71 + tick * 9) % 720 - 80
        y = 244 + i % 5 * 22
        draw.line((x, y, x + 65, y), fill="#fff2bc", width=3)
    draw.rectangle((0, 0, 640, 36), fill="#0b2938")
    clock = datetime.fromtimestamp(stamp, timezone.utc).strftime("%H:%M:%S UTC")
    draw.text((12, 8), f"SIM  /  {camera.alias}", font=ImageFont.load_default(size=17))
    draw.text((506, 8), clock, font=ImageFont.load_default(size=17))

    def rect(bounds):
        return tuple(round(v * size) for v, size in zip(bounds, (640, 360, 640, 360)))

    for box in boxes:
        draw.rectangle(rect(box), outline="#ffcc36", width=4)
    draw.rectangle(rect(camera.mask), fill="black")
    out = BytesIO()
    image.save(out, "JPEG", quality=82)
    return out.getvalue()


class Worker:
    def __init__(self, factory):
        self.factory = factory
        self.frames = {}
        self.failed = set()
        self.stats = Counter()
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True)

    def tick(self, stamp=None, number=None, deliver=True):
        realtime = stamp is None
        stamp = time() if stamp is None else stamp
        number = int(stamp) if number is None else number
        with self.factory() as db:
            cameras = list(db.scalars(select(Camera.id)))
        for cid in cameras:
            try:
                with self.factory.begin() as db:
                    camera = db.get(Camera, cid, with_for_update=True)
                    if (
                        camera.state != "live"
                        or not valid_rect(camera.zone)
                        or not valid_rect(camera.mask)
                    ):
                        self.frames.pop(cid, None)
                        self.failed.discard(cid)
                        for visit in db.scalars(
                            select(Incident).filter_by(camera=cid, state="active")
                        ):
                            visit.state = "uncertain"
                        continue
                    self.stats["pulls"] += 1
                    boxes = patterns(number)
                    self.stats["inferences"] += 1
                    jpeg = render(camera, stamp, number, boxes)
                    observe(
                        db,
                        camera,
                        boxes,
                        stamp,
                        time() if realtime else stamp,
                        "pattern-v1",
                    )
                    frame = (camera.version, stamp, jpeg)
                self.frames[cid] = frame
                self.failed.discard(cid)
            except Exception:
                self.stats["errors"] += 1
                self.frames.pop(cid, None)
                self.failed.add(cid)
                logging.error("Simulation camera cycle failed")
        with self.factory.begin() as db:
            if self.failed:
                db.execute(
                    update(Incident)
                    .where(Incident.camera.in_(self.failed), Incident.state == "active")
                    .values(state="uncertain")
                )
            db.execute(delete(Playback).where(Playback.expires <= stamp))
            if deliver:
                dispatch(db, time() if realtime else stamp, failed=self.failed)

    def run(self):
        while not self.stop.is_set():
            start = monotonic()
            try:
                self.tick()
            except Exception:
                self.stats["errors"] += 1
                logging.error("Simulation database unavailable")
            duration = monotonic() - start
            self.stats["dropped"] += int(duration)
            self.stop.wait(max(0.05, 1 - duration))
