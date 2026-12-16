"""In-process simulated inbox. Never available outside the local demo."""

import hashlib
import secrets
from threading import Lock
from time import time
from typing import Literal

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from .models import Login, User
from .policy import audit, logout, require


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Challenge(Input):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{2,31}$")
    flow: Literal["register", "login", "recover"] = "login"


class Verify(Input):
    challenge: str = Field(max_length=64)
    code: str = Field(pattern=r"^[0-9]{6}$")
    factor: str = Field(default="", max_length=6)


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def identity(api, session):
    inbox = {}
    lock = Lock()

    def current(
        auth: HTTPAuthorizationCredentials = Depends(HTTPBearer(auto_error=False)),
        db=Depends(session),
    ):
        require(auth, 401)
        login = db.get(Login, digest(auth.credentials))
        require(login and login.expires > time(), 401)
        user = db.get(User, login.user)
        require(user.active and (not user.admin or login.mfa), 401)
        db.info["login"] = login
        return user

    def admin(user=Depends(current), db=Depends(session)):
        require(user.admin, 403)
        require(time() - db.info["login"].issued < 900, 401)
        return user

    @api.post("/auth/challenge")
    def challenge(data: Challenge) -> dict[str, str]:
        key = secrets.token_urlsafe()
        code, factor = (f"{secrets.randbelow(1000000):06}" for _ in range(2))
        with lock:
            while inbox and (
                len(inbox) >= 256 or next(iter(inbox.values()))[0] < time()
            ):
                inbox.pop(next(iter(inbox)))
            inbox[key] = (time() + 120, data, code, factor)
        return {"challenge": key, "demo_code": code, "demo_factor": factor}

    @api.post("/auth/verify")
    def verify(data: Verify, db=Depends(session)) -> dict[str, str]:
        with lock:
            record = inbox.pop(data.challenge, None)
        require(record, 401)
        expiry, request, code, factor = record
        require(time() < expiry and secrets.compare_digest(code, data.code), 401)
        user = db.scalar(select(User).filter_by(name=request.name))
        if request.flow == "register":
            require(not user, 401)
            user = User(name=request.name)
            db.add(user)
            db.flush()
        require(user and user.active, 401)
        mfa = secrets.compare_digest(factor, data.factor)
        require(not user.admin or mfa, 401)
        if request.flow == "recover":
            for old in db.scalars(select(Login).filter_by(user=user.id)):
                logout(db, old)
        token = secrets.token_urlsafe(32)
        db.add(Login(id=digest(token), user=user.id, mfa=mfa, expires=time() + 3600))
        audit(db, user, request.flow, user.id)
        return {"token": token}

    @api.get("/me")
    def me(user=Depends(current)) -> dict[str, str]:
        return {
            "name": user.name,
            "role": "admin" if user.admin else "resident",
            "mode": "demo",
        }

    @api.post("/logout")
    def sign_out(user=Depends(current), db=Depends(session)):
        logout(db, db.info["login"])
        audit(db, user, "logout", user.id)
        return {"ok": True}

    return current, admin
