import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from .models import Camera, Release, Site, User


def demo_url():
    if os.getenv("MUNICIPAL_MODE") != "demo":
        raise RuntimeError(
            "Silent pilot blocked: verified identity, private ingest and TLS not configured. Only explicit demo mode is supported."
        )
    return os.getenv("DEMO_DATABASE_URL", "sqlite:///municipal-demo.sqlite")


def database(url):
    engine = create_engine(url, hide_parameters=True)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def configure(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.isolation_level = None

        @event.listens_for(engine, "begin")
        def serialize(connection):
            connection.exec_driver_sql("BEGIN IMMEDIATE")

    config = Config()
    config.set_main_option(
        "script_location", str(Path(__file__).with_name("migrations"))
    )
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    factory = sessionmaker(engine, expire_on_commit=False)
    with factory.begin() as db:
        if not db.scalar(select(User.id).limit(1)):
            db.add_all(
                [
                    User(name="municipal", admin=True),
                    User(name="asha"),
                    User(name="bimal"),
                    Release(id="pattern-v1", simulated=True),
                ]
            )
            for name, ward, alias, profile in [
                ("Lakeside", 6, "Lake Walk", "lake"),
                ("Hill farms", 18, "Hill Orchard", "hill"),
            ]:
                site = Site(name=name, ward=ward, viewing=True, alerts=True)
                db.add(site)
                db.flush()
                db.add(
                    Camera(
                        site=site.id,
                        alias=alias,
                        profile=profile,
                        mask=[0, 0.8, 0.15, 1],
                        zone=[0.1, 0.2, 0.95, 0.9],
                    )
                )
    return factory
