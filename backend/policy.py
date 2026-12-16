"""Shared checks for directory, live media, history and delivery."""

from time import time

from fastapi import HTTPException
from sqlalchemy import delete, select, update

from .models import Audit, Device, Grant, Incident, Job, Playback, Site


def require(value, code=404):
    if not value:
        raise HTTPException(
            code,
            {
                401: "Sign in again",
                403: "Restricted",
                404: "Unavailable",
                409: "Already changed",
                503: "Camera unavailable",
            }.get(code, "Invalid request"),
        )
    return value


def audit(db, user, action, target):
    db.add(Audit(actor=user.id, action=action, target=target))


def valid_rect(rect):
    return (
        isinstance(rect, list)
        and len(rect) == 4
        and all(type(n) in (int, float) and 0 <= n <= 1 for n in rect)
        and rect[0] < rect[2]
        and rect[1] < rect[3]
    )


def permission(db, user, camera, scope, at=None, now=None):
    """Return current grant ID, 'staff' or None. History starts at current grant."""
    now = time() if now is None else now
    if (
        not user
        or not user.active
        or not camera
        or scope not in ("live", "events", "alerts")
    ):
        return None
    if scope == "live" and (
        camera.state in ("disabled", "retired") or not valid_rect(camera.mask)
    ):
        return None
    if user.admin:
        return "staff"
    site = db.get(Site, camera.site)
    if (
        not site.viewing
        or camera.state in ("disabled", "retired")
        or (scope == "alerts" and not site.alerts)
    ):
        return None
    grant = db.scalar(
        select(Grant).filter_by(user=user.id, camera=camera.id, revoked=None)
    )
    if (
        not grant
        or not getattr(grant, scope)
        or grant.start > now
        or (grant.expires is not None and grant.expires <= now)
    ):
        return None
    if at is not None and not grant.start <= at <= now:
        return None
    return grant.id


def revoke(db, grant, actor):
    grant.revoked = time()
    grant.revoked_by = actor.id
    db.execute(delete(Playback).where(Playback.permission == grant.id))
    db.execute(
        update(Job)
        .where(
            Job.user == grant.user,
            Job.state == "pending",
            Job.incident.in_(
                select(Incident.id).where(Incident.camera == grant.camera)
            ),
        )
        .values(state="discarded")
    )
    audit(db, actor, "revoked", grant.id)


def logout(db, login):
    login.expires = time()
    db.execute(delete(Playback).where(Playback.login == login.id))
    db.execute(update(Device).where(Device.login == login.id).values(enabled=False))


def status(camera, now):
    if camera.state != "live":
        return camera.state
    if not valid_rect(camera.mask) or not valid_rect(camera.zone):
        return "paused"
    if not camera.last_frame:
        return "reconnecting"
    return "live" if 0 <= now - camera.last_frame <= 3 else "delayed"
