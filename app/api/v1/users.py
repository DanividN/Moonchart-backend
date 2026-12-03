from datetime import timedelta
import secrets
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import check_browser_request, get_current_user
from app.core.config import settings
from app.core.database import get_db
from app.core.security import get_password_hash, verify_password
from app.modules.users import account, schemas
from app.modules.users.models import LoginSession, User

router = APIRouter()
DB = Annotated[AsyncSession, Depends(get_db)]
Current = Annotated[User, Depends(get_current_user)]
Form = Annotated[OAuth2PasswordRequestForm, Depends()]
DUMMY_HASH = get_password_hash(secrets.token_urlsafe(32))


def enqueue_link(tasks, user, purpose):
    link = account.issue_link(user, purpose)
    title = "Recupera tu contraseña" if purpose == "reset" else "Verifica tu correo"
    tasks.add_task(account.send_mail, user.email, f"Mooncharts · {title}",
                   f"{title} en Mooncharts abriendo este enlace:\n\n{link}\n\nSi no lo solicitaste, ignora este mensaje.")


@router.post("/register", response_model=schemas.UserResponse)
async def register_user(user_in: schemas.UserCreate, request: Request, tasks: BackgroundTasks, db: DB):
    await account.throttle(request, "register", user_in.email)
    user = User(email=user_in.email, hashed_password=await run_in_threadpool(get_password_hash, user_in.password))
    db.add(user)
    enqueue_link(tasks, user, "verify")
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(400, "El correo ya está registrado.")
    return user


async def start_session(request, form, db, lifetime, previous_cookie=None):
    await account.throttle(request, "login", form.username)
    if len(form.password) > 128 or len(form.username) > 320:
        raise HTTPException(401, "Correo o contraseña incorrectos.")
    user = await db.scalar(select(User).where(User.email == form.username.strip()).with_for_update())
    valid = await run_in_threadpool(verify_password, form.password, user.hashed_password if user else DUMMY_HASH)
    if not user or not valid or not user.is_active:
        raise HTTPException(401, "Correo o contraseña incorrectos.")
    if user.hashed_password.startswith("$2") and len(form.password.encode()) < 72:
        user.hashed_password = await run_in_threadpool(get_password_hash, form.password)
    await db.execute(delete(LoginSession).where(LoginSession.expires_at <= account.now()))
    if previous_cookie:
        await db.execute(delete(LoginSession).where(LoginSession.token_hash == account.digest(previous_cookie)))
    token = secrets.token_urlsafe(32)
    db.add(LoginSession(user_id=user.id, token_hash=account.digest(token),
                        expires_at=account.now() + lifetime))
    await db.commit()
    return user, token


@router.post("/login", response_model=schemas.Token)
async def login_access_token(request: Request, form: Form, db: DB):
    _, token = await start_session(request, form, db, timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    return {"access_token": token, "token_type": "bearer"}


@router.post("/session", response_model=schemas.UserResponse)
async def login_browser(request: Request, response: Response, form: Form, db: DB):
    check_browser_request(request)
    user, token = await start_session(request, form, db, timedelta(days=settings.SESSION_DAYS),
                                      request.cookies.get(account.SESSION_COOKIE))
    response.set_cookie(account.SESSION_COOKIE, token, httponly=True, samesite="lax",
                        secure=settings.PUBLIC_APP_URL.startswith("https://"), path=settings.API_V1_STR,
                        max_age=settings.SESSION_DAYS * 86400)
    response.headers["Cache-Control"] = "no-store"
    return user


@router.get("/me", response_model=schemas.UserResponse)
async def read_users_me(current_user: Current):
    return current_user


def clear_cookie(response: Response):
    response.delete_cookie(account.SESSION_COOKIE, path=settings.API_V1_STR, httponly=True, samesite="lax",
                           secure=settings.PUBLIC_APP_URL.startswith("https://"))


@router.post("/logout", status_code=204)
async def logout(request: Request, response: Response, user: Current, db: DB):
    await db.execute(delete(LoginSession).where(LoginSession.token_hash == request.state.session_hash))
    await db.commit()
    clear_cookie(response)


@router.post("/logout-all", status_code=204)
async def logout_all(response: Response, user: Current, db: DB):
    await db.scalar(select(User.id).where(User.id == user.id).with_for_update())
    await db.execute(delete(LoginSession).where(LoginSession.user_id == user.id))
    await db.commit()
    clear_cookie(response)


@router.post("/forgot-password", status_code=202)
async def forgot_password(payload: schemas.EmailRequest, request: Request, tasks: BackgroundTasks, db: DB):
    await account.throttle(request, "forgot", payload.email)
    user = await db.scalar(select(User).where(User.email == payload.email, User.is_active.is_(True)).with_for_update())
    if user:
        enqueue_link(tasks, user, "reset")
        await db.commit()
    return {"message": "Si existe una cuenta, recibirás un enlace para recuperar el acceso."}


@router.post("/resend-verification", status_code=202)
async def resend_verification(request: Request, tasks: BackgroundTasks, user: Current, db: DB):
    await account.throttle(request, "resend", user.email)
    await db.refresh(user, with_for_update=True)
    if not user.email_verified:
        enqueue_link(tasks, user, "verify")
        await db.commit()
    return {"message": "Revisa tu bandeja de entrada."}


@router.post("/verify-email", status_code=204)
async def verify_email(payload: schemas.LinkToken, db: DB):
    user = await db.scalar(select(User).where(User.verification_hash == account.digest(payload.token),
                           User.verification_expires > account.now(), User.is_active.is_(True)).with_for_update())
    if not user:
        raise HTTPException(400, "El enlace es inválido o ha caducado.")
    user.email_verified = True
    user.verification_hash = user.verification_expires = None
    await db.commit()


async def replace_password(db, user, password, tasks):
    user.hashed_password = await run_in_threadpool(get_password_hash, password)
    user.recovery_hash = user.recovery_expires = None
    await db.execute(delete(LoginSession).where(LoginSession.user_id == user.id))
    await db.commit()
    tasks.add_task(account.send_mail, user.email, "Mooncharts · Contraseña actualizada",
                   "Tu contraseña ha cambiado y se han cerrado todas las sesiones de tu cuenta.")


@router.post("/reset-password", status_code=204)
async def reset_password(payload: schemas.ResetPassword, db: DB, tasks: BackgroundTasks):
    user = await db.scalar(select(User).where(User.recovery_hash == account.digest(payload.token),
                           User.recovery_expires > account.now(), User.is_active.is_(True)).with_for_update())
    if not user:
        raise HTTPException(400, "El enlace es inválido o ha caducado.")
    await replace_password(db, user, payload.password, tasks)


@router.post("/change-password", status_code=204)
async def change_password(payload: schemas.ChangePassword, request: Request, response: Response,
                          user: Current, db: DB, tasks: BackgroundTasks):
    await account.throttle(request, "change", user.email)
    await db.refresh(user, with_for_update=True)
    if not await run_in_threadpool(verify_password, payload.current_password, user.hashed_password):
        raise HTTPException(400, "La contraseña actual es incorrecta.")
    await replace_password(db, user, payload.password, tasks)
    clear_cookie(response)
