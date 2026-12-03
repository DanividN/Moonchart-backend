import asyncio
from contextlib import asynccontextmanager
import shutil
import time
import traceback
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.requests import Request
from fastapi.responses import JSONResponse
from redis.asyncio import from_url as redis_from_url
from sqlalchemy import text
import structlog

from app.api.v1 import audio, projects, users
from app.core.config import settings
from app.core.database import engine
from app.core.logging import setup_logging
from app.modules.audio_processor.processor import AudioProcessor
from app.worker.celery_app import celery_app

setup_logging()
logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await logger.ainfo("Starting up Music Charts API...")
    yield
    await logger.ainfo("Shutting down Music Charts API...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled exception", path=request.url.path, error_type=type(exc).__name__)
    with open("error.log", "a", encoding="utf-8") as f:
        f.write(f"Exception on {request.url.path}:\n")
        traceback.print_exc(file=f)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """Binds a correlation request_id to structlog and emits RED-style request logs."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    start = time.perf_counter()
    status_code = 500
    try:
        try:
            response = await call_next(request)
        except Exception as exc:
            # Return the error through CORSMiddleware so the editor can read the response.
            response = await global_exception_handler(request, exc)
        status_code = response.status_code
        if request.url.path.startswith(settings.API_V1_STR):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=status_code,
            duration_ms=duration_ms,
        )
        structlog.contextvars.clear_contextvars()


# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Mooncharts-Client", "X-Mooncharts-Account"],
    expose_headers=["X-Request-ID"],
)


def _ping_celery() -> bool:
    try:
        replies = celery_app.control.inspect(timeout=0.5).ping()
        return bool(replies)
    except Exception:
        return False


@app.get("/health", tags=["Health"])
@app.get(f"{settings.API_V1_STR}/health", tags=["Health"])
async def health_check():
    db_ok = False
    redis_ok = False

    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            db_ok = True
    except Exception:
        db_ok = False

    try:
        client = redis_from_url(settings.REDIS_URL, socket_connect_timeout=0.5)
        await client.ping()
        await client.aclose()
        redis_ok = True
    except Exception:
        redis_ok = False

    celery_ready = await asyncio.to_thread(_ping_celery) if redis_ok else False
    demucs_available = AudioProcessor.find_demucs_executable() is not None
    ffmpeg_available = shutil.which("ffmpeg") is not None
    ogg_encoding_available = True
    pipeline_ready = db_ok and redis_ok and celery_ready

    return {
        "status": "ok" if (db_ok and redis_ok) else "degraded",
        "database": db_ok,
        "redis": redis_ok,
        "celery_ready": celery_ready,
        "pipeline_ready": pipeline_ready,
        "demucs_available": demucs_available,
        "ffmpeg_available": ffmpeg_available,
        "ogg_encoding_available": ogg_encoding_available,
    }


app.include_router(users.router, prefix=f"{settings.API_V1_STR}/users", tags=["Users"])
app.include_router(projects.router, prefix=f"{settings.API_V1_STR}/projects", tags=["Projects"])
app.include_router(audio.router, prefix=f"{settings.API_V1_STR}/audio", tags=["Audio"])
