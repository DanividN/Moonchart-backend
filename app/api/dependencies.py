from typing import Annotated
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.modules.users.account import SESSION_COOKIE, digest, now
from app.modules.users.models import LoginSession, User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{settings.API_V1_STR}/users/login", auto_error=False)


def check_browser_request(request: Request):
    if (request.headers.get("X-Mooncharts-Client") != "editor"
            or request.headers.get("Origin") not in settings.ALLOWED_ORIGINS):
        raise HTTPException(403, "Origen de solicitud no permitido.")


async def get_current_user(request: Request, token: Annotated[str | None, Depends(oauth2_scheme)],
                           db: Annotated[AsyncSession, Depends(get_db)]) -> User:
    if not token:
        token = request.cookies.get(SESSION_COOKIE)
        if token and request.method not in ("GET", "HEAD"):
            check_browser_request(request)
    if token and len(token) <= 128:
        request.state.session_hash = digest(token)
        user = await db.scalar(select(User).join(LoginSession).where(
            LoginSession.token_hash == request.state.session_hash,
            LoginSession.expires_at > now(), User.is_active.is_(True)))
        if user:
            expected = request.headers.get("X-Mooncharts-Account")
            if expected and expected != str(user.id):
                raise HTTPException(409, "La cuenta activa ha cambiado.")
            return user
    raise HTTPException(401, "Inicia sesión para continuar.", headers={"WWW-Authenticate": "Bearer"})


async def get_verified_user(user: Annotated[User, Depends(get_current_user)]) -> User:
    if not user.email_verified:
        raise HTTPException(403, "Verifica tu correo desde Cuenta antes de procesar audio.")
    return user
