"""Opaque session and email tokens. Only their digests are persisted."""
import hashlib
import logging
import secrets
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from fastapi import HTTPException, Request
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.config import settings
from app.modules.users.models import User

SESSION_COOKIE = "mooncharts_session"
logger = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_link(user: User, purpose: str) -> str:
    token = secrets.token_urlsafe(32)
    expires = now() + (timedelta(minutes=30) if purpose == "reset" else timedelta(hours=24))
    if purpose == "reset":
        user.recovery_hash, user.recovery_expires = digest(token), expires
    else:
        user.verification_hash, user.verification_expires = digest(token), expires
    return f"{settings.PUBLIC_APP_URL.rstrip('/')}/#{purpose}={token}"


def send_mail(recipient: str, subject: str, body: str):
    message = EmailMessage()
    message["From"], message["To"], message["Subject"] = settings.MAIL_FROM, recipient, subject
    message.set_content(body)
    try:
        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=10) as smtp:
            if settings.SMTP_STARTTLS:
                smtp.starttls(context=ssl.create_default_context())
            if settings.SMTP_USERNAME:
                smtp.login(settings.SMTP_USERNAME, settings.SMTP_PASSWORD or "")
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException):
        logger.error("No se pudo entregar el correo de cuenta por SMTP")


async def throttle(request: Request, action: str, identity: str):
    ip = request.client.host if request.client else "unknown"
    script = """local n=redis.call('INCR',KEYS[1])
    if n==1 then redis.call('EXPIRE',KEYS[1],900) end
    return n"""
    try:
        async with Redis.from_url(settings.REDIS_URL, socket_connect_timeout=2, socket_timeout=2) as redis:
            for scope, value, limit in (("ip", ip, 60), ("account", identity.casefold(), 10)):
                key = f"mooncharts:auth:{action}:{scope}:{digest(value)}"
                if await redis.eval(script, 1, key) > limit:
                    raise HTTPException(429, "Demasiados intentos. Inténtalo en 15 minutos.")
    except RedisError:
        raise HTTPException(503, "Servicio de cuentas temporalmente no disponible.")
