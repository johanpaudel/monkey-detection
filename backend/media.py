from time import time
from typing import Literal

from fastapi import Depends, Query, Request, Response
from pydantic import Field, model_validator
from sqlalchemy import func, or_, select

from .identity import Input
from .models import (
    Camera,
    Device,
    Grant,
    Incident,
    Job,
    Playback,
    Preference,
    Release,
    Review,
    Site,
)
from .policy import audit, permission, require, status


class Subscription(Input):
    enabled: bool


class Settings(Input):
    muted: bool
    quiet_from: int | None = Field(default=None, ge=0, le=23)
    quiet_until: int | None = Field(default=None, ge=0, le=23)

    @model_validator(mode="after")
    def hours(self):
        if (self.quiet_from is None) != (self.quiet_until is None):
            raise ValueError("Supply both hours")
        return self


class Feedback(Input):
    decision: Literal[
        "incorrect", "confirmed", "rejected", "uncertain", "acknowledged", "closed"
    ]


def visible(db, user, event):
    return event and permission(
        db, user, db.get(Camera, event.camera), "events", event.first
    )


def summary(db, event, staff):
    reviews = list(
        db.scalars(
            select(Review).filter_by(incident=event.id).order_by(Review.created.desc())
        )
    )
    row = dict(
        id=event.id,
        camera=event.camera,
        alias=db.get(Camera, event.camera).alias,
        first=event.first,
        last=event.last,
        state=event.state,
        simulated=db.get(Release, event.model).simulated,
        review=next((r.decision for r in reviews if r.decision != "incorrect"), None),
    )
    if staff:
        row.update(
            confidence=event.confidence,
            boxes=event.boxes,
            model=event.model,
            version=event.version,
            feedback=sum(r.decision == "incorrect" for r in reviews),
        )
    return row


def media(api, session, current, admin, worker):
    @api.post("/cameras/{cid}/sessions")
    def start(cid: str, user=Depends(current), db=Depends(session)):
        login = db.info["login"]
        camera = db.get(Camera, cid)
        grant = require(permission(db, user, camera, "live"))
        require(cid not in worker.failed and status(camera, time()) == "live", 503)
        count = db.scalar(
            select(func.count())
            .select_from(Playback)
            .where(Playback.login == login.id, Playback.expires > time())
        )
        require(count < 8, 429)
        item = Playback(
            camera=cid,
            login=login.id,
            permission=None if user.admin else grant,
            expires=time() + 45,
        )
        db.add(item)
        db.flush()
        audit(db, user, "playback", cid)
        return {"id": item.id, "expires": item.expires}

    @api.get("/cameras/{cid}/frame", response_class=Response)
    def frame(cid: str, request: Request, user=Depends(current), db=Depends(session)):
        sid = require(request.headers.get("X-Playback"))
        item = require(db.get(Playback, sid))
        require(
            item.login == db.info["login"].id
            and item.camera == cid
            and item.expires > time()
        )
        camera = db.get(Camera, cid)
        grant = require(permission(db, user, camera, "live"))
        require(grant == (item.permission or "staff"))
        version, stamp, jpeg = require(worker.frames.get(cid), 503)
        require(
            camera.version == version
            and status(camera, time()) == "live"
            and 0 <= time() - stamp <= 3,
            503,
        )
        worker.stats["egress"] += len(jpeg)
        return Response(
            jpeg, media_type="image/jpeg", headers={"X-Captured": str(stamp)}
        )

    @api.get("/events")
    def timeline(
        camera: str | None = None,
        state: Literal["active", "ended", "uncertain"] | None = None,
        since: float = 0,
        until: float | None = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(40, ge=1, le=100),
        user=Depends(current),
        db=Depends(session),
    ):
        now = time()
        q = select(Incident).where(
            Incident.first >= since,
            Incident.first <= (now if until is None else min(until, now)),
        )
        if camera:
            q = q.filter_by(camera=camera)
        if state:
            q = q.filter_by(state=state)
        if not user.admin:
            q = (
                q.join(Grant, Grant.camera == Incident.camera)
                .join(Camera, Camera.id == Incident.camera)
                .join(Site, Site.id == Camera.site)
                .where(
                    Grant.user == user.id,
                    Grant.events,
                    Grant.revoked.is_(None),
                    Grant.start <= Incident.first,
                    or_(Grant.expires.is_(None), Grant.expires > now),
                    Site.viewing,
                    Camera.state.notin_(["disabled", "retired"]),
                )
            )
        page = (
            q.order_by(Incident.first.desc(), Incident.id).offset(offset).limit(limit)
        )
        return [
            summary(db, event, user.admin)
            for event in db.scalars(page)
            if visible(db, user, event)
        ]

    @api.get("/events/{eid}")
    def event(eid: str, user=Depends(current), db=Depends(session)):
        item = db.get(Incident, eid)
        require(visible(db, user, item))
        return summary(db, item, user.admin)

    @api.post("/events/{eid}/reviews")
    def review(eid: str, data: Feedback, user=Depends(current), db=Depends(session)):
        item = db.get(Incident, eid)
        require(visible(db, user, item))
        require(user.admin or data.decision == "incorrect", 403)
        db.add(Review(incident=eid, user=user.id, decision=data.decision))
        audit(db, user, data.decision, eid)
        return {"ok": True}

    @api.put("/device")
    def device(data: Subscription, user=Depends(current), db=Depends(session)):
        login = db.info["login"].id
        entry = db.scalar(select(Device).filter_by(login=login)) or Device(login=login)
        entry.enabled = data.enabled
        db.add(entry)
        return {"enabled": entry.enabled}

    @api.get("/preferences")
    def preferences(user=Depends(current), db=Depends(session)):
        device = db.scalar(select(Device).filter_by(login=db.info["login"].id))
        return dict(
            enabled=bool(device and device.enabled),
            cameras=[
                dict(
                    camera=p.camera,
                    muted=p.muted,
                    quiet_from=p.quiet_from,
                    quiet_until=p.quiet_until,
                )
                for p in db.scalars(select(Preference).filter_by(user=user.id))
                if permission(db, user, db.get(Camera, p.camera), "events")
            ],
        )

    @api.put("/cameras/{cid}/preferences")
    def preference(
        cid: str, data: Settings, user=Depends(current), db=Depends(session)
    ):
        require(permission(db, user, db.get(Camera, cid), "events"))
        entry = db.scalar(
            select(Preference).filter_by(user=user.id, camera=cid)
        ) or Preference(user=user.id, camera=cid)
        for name, value in data.model_dump().items():
            setattr(entry, name, value)
        db.add(entry)
        return {"ok": True}

    @api.get("/alerts")
    def alerts(user=Depends(current), db=Depends(session)):
        device = db.scalar(
            select(Device).filter_by(login=db.info["login"].id, enabled=True)
        )
        if not device:
            return []
        result = []
        for job in db.scalars(
            select(Job)
            .filter_by(user=user.id, device=device.id, state="recorded")
            .order_by(Job.delivered.desc())
            .limit(50)
        ):
            item = db.get(Incident, job.incident)
            if permission(db, user, db.get(Camera, item.camera), "alerts", item.first):
                result.append(dict(id=item.id, delivered=job.delivered, simulated=True))
        return result

    @api.get("/metrics")
    def metrics(user=Depends(admin), db=Depends(session)):
        return dict(
            worker=dict(worker.stats),
            jobs=dict(
                db.execute(select(Job.state, func.count()).group_by(Job.state)).all()
            ),
        )
