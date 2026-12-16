"""UTC epoch seconds in double precision, including on SQLite."""

from time import time
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    Double,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase


def key():
    return uuid4().hex


class Base(DeclarativeBase):
    __abstract__ = True
    id = Column(String(64), primary_key=True, default=key)


def ref(table, **kwargs):
    return Column(String(64), ForeignKey(table + ".id"), **kwargs)


class User(Base):
    __tablename__ = "users"
    name = Column(String(32), unique=True, nullable=False)
    admin = Column(Boolean, default=False, nullable=False)
    active = Column(Boolean, default=True, nullable=False)


class Login(Base):
    __tablename__ = "logins"
    user = ref("users", nullable=False)
    issued = Column(Double, default=time, nullable=False)
    expires = Column(Double, nullable=False)
    mfa = Column(Boolean, nullable=False)


class Site(Base):
    __tablename__ = "sites"
    ward = Column(Integer, nullable=False)
    name = Column(String(64), unique=True, nullable=False)
    viewing = Column(Boolean, default=False, nullable=False)
    alerts = Column(Boolean, default=False, nullable=False)


class Camera(Base):
    __tablename__ = "cameras"
    site = ref("sites", nullable=False)
    alias = Column(String(40), unique=True, nullable=False)
    state = Column(String(32), default="live", nullable=False)
    mask = Column(JSON, nullable=False)
    zone = Column(JSON, nullable=False)
    version = Column(Integer, default=1, nullable=False)
    profile = Column(String(16), default="lake", nullable=False)
    secret_ref = Column(String(128))
    samples = Column(JSON, default=list, nullable=False)
    last_frame = Column(Double)


def unique_open(name, expression):
    return Index(
        name,
        "user",
        "camera",
        unique=True,
        sqlite_where=text(expression),
        postgresql_where=text(expression),
    )


class AccessRequest(Base):
    __tablename__ = "requests"
    user = ref("users", nullable=False)
    camera = ref("cameras", nullable=False)
    state = Column(String(16), default="pending", nullable=False)
    created = Column(Double, default=time, nullable=False)
    __table_args__ = (unique_open("one_pending", "state = 'pending'"),)


class Grant(Base):
    __tablename__ = "grants"
    user = ref("users", nullable=False)
    camera = ref("cameras", nullable=False)
    issuer = ref("users", nullable=False)
    start = Column(Double, default=time, nullable=False)
    expires = Column(Double)
    revoked = Column(Double)
    revoked_by = ref("users")
    live = Column(Boolean, nullable=False)
    events = Column(Boolean, nullable=False)
    alerts = Column(Boolean, nullable=False)
    __table_args__ = (
        unique_open("one_grant", "revoked IS NULL"),
        CheckConstraint("NOT alerts OR events"),
        CheckConstraint("live OR events"),
    )


class Playback(Base):
    __tablename__ = "playback"
    login = ref("logins", nullable=False)
    camera = ref("cameras", nullable=False)
    permission = ref("grants")
    expires = Column(Double, nullable=False)


class Device(Base):
    __tablename__ = "devices"
    login = ref("logins", nullable=False, unique=True)
    enabled = Column(Boolean, default=True, nullable=False)


class Preference(Base):
    __tablename__ = "preferences"
    user = ref("users", nullable=False)
    camera = ref("cameras", nullable=False)
    muted = Column(Boolean, nullable=False)
    quiet_from = Column(Integer)
    quiet_until = Column(Integer)
    __table_args__ = (UniqueConstraint("user", "camera"),)


class Release(Base):
    __tablename__ = "releases"
    simulated = Column(Boolean, nullable=False)
    checksum = Column(String(64))


class Incident(Base):
    __tablename__ = "incidents"
    camera = ref("cameras", nullable=False)
    site = ref("sites", nullable=False)
    model = ref("releases", nullable=False)
    version = Column(Integer, nullable=False)
    zone = Column(JSON, nullable=False)
    first = Column(Double, nullable=False)
    last = Column(Double, nullable=False)
    created = Column(Double, default=time, nullable=False)
    state = Column(String(16), nullable=False, default="active")
    confidence = Column(Double, nullable=False)
    boxes = Column(JSON, nullable=False)
    media_ref = Column(String(128))
    __table_args__ = (Index("camera_time", "camera", "first"),)


class Review(Base):
    __tablename__ = "reviews"
    incident = ref("incidents", nullable=False)
    user = ref("users", nullable=False)
    decision = Column(String(24), nullable=False)
    created = Column(Double, default=time, nullable=False)


class Audit(Base):
    __tablename__ = "audit"
    actor = ref("users", nullable=False)
    action = Column(String(40), nullable=False)
    target = Column(String(64), nullable=False)
    created = Column(Double, default=time, nullable=False)


class Job(Base):
    __tablename__ = "jobs"
    incident = ref("incidents", nullable=False)
    user = ref("users", nullable=False)
    device = ref("devices", nullable=False)
    state = Column(String(16), default="pending", nullable=False)
    due = Column(Double, default=time, nullable=False)
    attempts = Column(Integer, default=0, nullable=False)
    delivered = Column(Double)
    __table_args__ = (
        UniqueConstraint("incident", "user", "device"),
        Index("dispatch", "state", "due"),
    )
