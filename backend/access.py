from time import time
from typing import Literal

from fastapi import Depends, Query
from pydantic import Field, model_validator
from sqlalchemy import delete, select

from .identity import Input
from .models import AccessRequest, Audit, Camera, Grant, Login, Playback, Site, User
from .policy import audit, logout, permission, require, revoke, status, valid_rect


class Alias(Input):
    alias: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9 -]{1,39}$")


class Decision(Input):
    action: Literal["approved", "rejected", "withdrawn"]
    seconds: int | None = Field(default=None, ge=5, le=31536000)
    live: bool = True
    events: bool = True
    alerts: bool = True

    @model_validator(mode="after")
    def scopes(self):
        if (self.alerts and not self.events) or not (self.live or self.events):
            raise ValueError("Invalid scopes")
        return self


class Manual(Decision, Alias):
    name: str = Field(max_length=32)
    action: Literal["approved"] = "approved"


class SiteInput(Input):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9 -]{1,39}$")
    ward: int = Field(ge=1, le=33)


class CameraInput(Alias):
    site: str = Field(max_length=64)
    profile: Literal["hill", "lake"]
    mask: list[float] = Field(min_length=4, max_length=4)
    zone: list[float] = Field(min_length=4, max_length=4)


class Change(Input):
    state: Literal["live", "offline", "paused", "unavailable", "disabled", "retired"]


def open_grant(db, uid, cid, actor):
    existing = db.scalar(
        select(Grant).filter_by(user=uid, camera=cid, revoked=None).with_for_update()
    )
    if existing and existing.expires is not None and existing.expires <= time():
        revoke(db, existing, actor)
        db.flush()
        return None
    return existing


def grant_access(db, resident, camera, actor, data):
    require(
        resident
        and resident.active
        and not resident.admin
        and camera
        and camera.state not in ("disabled", "retired")
    )
    require(not open_grant(db, resident.id, camera.id, actor), 409)
    now = time()
    grant = Grant(
        user=resident.id,
        camera=camera.id,
        issuer=actor.id,
        start=now,
        expires=now + data.seconds if data.seconds else None,
        live=data.live,
        events=data.events,
        alerts=data.alerts,
    )
    db.add(grant)
    db.flush()
    audit(db, actor, "granted", grant.id)
    return {"id": grant.id}


def access(api, session, current, admin, worker):
    @api.get("/directory")
    def directory(user=Depends(current), db=Depends(session)):
        return [
            dict(alias=c.alias, ward=db.get(Site, c.site).ward)
            for c in db.scalars(
                select(Camera)
                .where(Camera.state.notin_(["disabled", "retired"]))
                .order_by(Camera.alias)
            )
            if db.get(Site, c.site).viewing
        ]

    @api.post("/requests")
    def request(data: Alias, user=Depends(current), db=Depends(session)):
        require(not user.admin, 403)
        camera = require(db.scalar(select(Camera).filter_by(alias=data.alias)))
        require(
            camera.state not in ("disabled", "retired")
            and db.get(Site, camera.site).viewing
        )
        require(not open_grant(db, user.id, camera.id, user), 409)
        item = AccessRequest(user=user.id, camera=camera.id)
        db.add(item)
        db.flush()
        audit(db, user, "requested", item.id)
        return {"id": item.id}

    @api.get("/requests")
    def requests(
        user=Depends(current), db=Depends(session), offset: int = Query(0, ge=0)
    ):
        q = select(AccessRequest)
        if not user.admin:
            q = q.filter_by(user=user.id)
        return [
            dict(
                id=r.id,
                name=db.get(User, r.user).name,
                alias=db.get(Camera, r.camera).alias,
                state=r.state,
                created=r.created,
            )
            for r in db.scalars(
                q.order_by(AccessRequest.created.desc()).offset(offset).limit(100)
            )
        ]

    @api.post("/requests/{rid}")
    def decide(rid: str, data: Decision, user=Depends(current), db=Depends(session)):
        if data.action != "withdrawn":
            require(user.admin, 403)
            require(time() - db.info["login"].issued < 900, 401)
        item = require(db.get(AccessRequest, rid, with_for_update=True))
        require(data.action != "withdrawn" or item.user == user.id)
        require(item.state == "pending", 409)
        item.state = data.action
        audit(db, user, data.action, rid)
        if data.action == "approved":
            return grant_access(
                db,
                db.get(User, item.user, with_for_update=True),
                db.get(Camera, item.camera, with_for_update=True),
                user,
                data,
            )
        return {"id": rid}

    @api.get("/grants")
    def grants(user=Depends(admin), db=Depends(session)):
        return [
            dict(
                id=g.id,
                name=db.get(User, g.user).name,
                alias=db.get(Camera, g.camera).alias,
                expires=g.expires,
                live=g.live,
                events=g.events,
                alerts=g.alerts,
            )
            for g in db.scalars(select(Grant).filter_by(revoked=None))
            if g.expires is None or g.expires > time()
        ]

    @api.post("/grants")
    def manual(data: Manual, user=Depends(admin), db=Depends(session)):
        person = db.scalar(select(User).filter_by(name=data.name).with_for_update())
        camera = db.scalar(select(Camera).filter_by(alias=data.alias).with_for_update())
        return grant_access(db, person, camera, user, data)

    @api.delete("/grants/{gid}")
    def remove(gid: str, user=Depends(admin), db=Depends(session)):
        grant = require(db.get(Grant, gid, with_for_update=True))
        if grant.revoked is None:
            revoke(db, grant, user)
        return {"ok": True}

    @api.get("/cameras")
    def cameras(user=Depends(current), db=Depends(session)):
        result = []
        for c in db.scalars(select(Camera).order_by(Camera.alias)):
            live = bool(permission(db, user, c, "live"))
            events = bool(permission(db, user, c, "events"))
            if live or events:
                row = dict(
                    id=c.id,
                    alias=c.alias,
                    ward=db.get(Site, c.site).ward,
                    state="unavailable" if c.id in worker.failed else status(c, time()),
                    last=c.last_frame,
                    live=live,
                    events=events,
                )
                if user.admin:
                    row.update(site=c.site, mask=c.mask, zone=c.zone, profile=c.profile)
                result.append(row)
        return result

    @api.get("/sites")
    def sites(user=Depends(admin), db=Depends(session)):
        return [
            dict(id=s.id, name=s.name, ward=s.ward) for s in db.scalars(select(Site))
        ]

    @api.post("/sites")
    def add_site(data: SiteInput, user=Depends(admin), db=Depends(session)):
        site = Site(**data.model_dump(), viewing=True, alerts=True)
        db.add(site)
        db.flush()
        audit(db, user, "site-created", site.id)
        return {"id": site.id}

    @api.post("/cameras")
    def add_camera(data: CameraInput, user=Depends(admin), db=Depends(session)):
        require(db.get(Site, data.site))
        require(valid_rect(data.mask) and valid_rect(data.zone), 422)
        camera = Camera(**data.model_dump())
        db.add(camera)
        db.flush()
        audit(db, user, "camera-created", camera.id)
        return {"id": camera.id}

    @api.put("/cameras/{cid}")
    def edit(cid: str, data: CameraInput, user=Depends(admin), db=Depends(session)):
        camera = require(db.get(Camera, cid, with_for_update=True))
        require(camera.site == data.site and camera.state != "retired", 409)
        require(valid_rect(data.mask) and valid_rect(data.zone), 422)
        for name, value in data.model_dump().items():
            setattr(camera, name, value)
        camera.version += 1
        camera.samples = []
        camera.last_frame = None
        db.execute(delete(Playback).where(Playback.camera == cid))
        audit(db, user, "edited", cid)
        return {"id": cid}

    @api.post("/cameras/{cid}/state")
    def change(cid: str, data: Change, user=Depends(admin), db=Depends(session)):
        camera = require(db.get(Camera, cid, with_for_update=True))
        require(camera.state != "retired", 409)
        camera.state = data.state
        camera.version += 1
        camera.samples = []
        db.execute(delete(Playback).where(Playback.camera == cid))
        if data.state in ("disabled", "retired"):
            for g in db.scalars(select(Grant).filter_by(camera=cid, revoked=None)):
                revoke(db, g, user)
        audit(db, user, data.state, cid)
        return {"state": data.state}

    @api.get("/users")
    def users(user=Depends(admin), db=Depends(session)):
        return [
            dict(id=u.id, name=u.name, active=u.active)
            for u in db.scalars(select(User).filter_by(admin=False))
        ]

    @api.post("/users/{uid}/{action}")
    def manage(
        uid: str,
        action: Literal["suspend", "activate"],
        user=Depends(admin),
        db=Depends(session),
    ):
        resident = require(db.get(User, uid, with_for_update=True))
        require(not resident.admin, 403)
        resident.active = action == "activate"
        if not resident.active:
            for login in db.scalars(select(Login).filter_by(user=uid)):
                logout(db, login)
            for g in db.scalars(select(Grant).filter_by(user=uid, revoked=None)):
                revoke(db, g, user)
        audit(db, user, action, uid)
        return {"ok": True}

    @api.get("/audit")
    def history(user=Depends(admin), db=Depends(session), offset: int = Query(0, ge=0)):
        return [
            dict(
                action=a.action,
                actor=db.get(User, a.actor).name,
                target=a.target,
                created=a.created,
            )
            for a in db.scalars(
                select(Audit).order_by(Audit.created.desc()).offset(offset).limit(100)
            )
        ]
