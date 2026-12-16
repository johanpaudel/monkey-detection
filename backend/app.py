import logging
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic

from fastapi import APIRouter, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .access import access
from .db import database, demo_url
from .identity import identity
from .media import media
from .worker import Worker


def create_app(url=None, *, background=True):
    configured = demo_url()
    factory = database(url or configured)
    worker = Worker(factory)

    @asynccontextmanager
    async def lifespan(app):
        logging.warning(
            "LOCAL DEMO: simulated identity, MFA, cameras, detector and delivery"
        )
        if background:
            worker.thread.start()
        try:
            yield
        finally:
            if background:
                worker.stop.set()
                worker.thread.join(timeout=6)
            factory.kw["bind"].dispose()

    app = FastAPI(title="Pokhara | Local simulation", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "10.0.2.2", "testserver"],
    )
    app.state.factory = factory
    app.state.worker = worker
    api = APIRouter(prefix="/api/v1")
    buckets = defaultdict(deque)

    @app.middleware("http")
    async def limits(request: Request, call_next):
        if (
            request.headers.get("transfer-encoding")
            or int(request.headers.get("content-length", "0")) > 8192
        ):
            return JSONResponse({}, status_code=413)
        category = "auth" if "/auth/" in request.url.path else request.method
        bucket = buckets[(request.client.host, category)]
        now = monotonic()
        while bucket and bucket[0] <= now - 60:
            bucket.popleft()
        if len(bucket) >= {"auth": 60, "GET": 1200}.get(category, 180):
            return JSONResponse({}, status_code=429)
        bucket.append(now)
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Invalid input"}, status_code=422)

    @app.exception_handler(SQLAlchemyError)
    async def failed(request, exc):
        code = 409 if isinstance(exc, IntegrityError) else 503
        return JSONResponse(
            {"detail": "Conflict" if code == 409 else "Service unavailable"},
            status_code=code,
        )

    def session():
        with factory.begin() as db:
            yield db

    @api.get("/health")
    def health():
        with factory() as db:
            db.execute(text("SELECT 1"))
        return {
            "mode": "demo",
            "database": "ready",
            "inference": "simulated",
            "delivery": "recorder",
        }

    current, admin = identity(api, session)
    access(api, session, current, admin, worker)
    media(api, session, current, admin, worker)
    app.include_router(api)
    web = Path(__file__).resolve().parents[1] / "mobile/build/web"
    if (web / "index.html").is_file():
        app.mount("/", StaticFiles(directory=web, html=True), name="demo")
    return app
