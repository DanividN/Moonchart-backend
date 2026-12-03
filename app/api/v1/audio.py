import asyncio
import base64
import os
import shutil
import uuid
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user, get_verified_user
from app.core.config import settings
from app.core.database import get_db
from app.modules.audio_processor import schemas
from app.modules.audio_processor.con_importer import (
    STFS_MAGICS,
    extract_con_song_package,
    materialize_con_audio_stems,
)
from app.modules.audio_processor.models import AudioAsset, ProcessingJob
from app.modules.audio_processor.tasks import process_audio_asset
from app.modules.projects.models import Project
from app.modules.users.models import User

router = APIRouter()

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
CHUNK_SIZE = 1024 * 1024  # 1 MB


def validate_audio_magic_bytes(header: bytes) -> bool:
    """Validates common audio container magic bytes (WAV, MP3, OGG, FLAC, M4A)."""
    if len(header) < 4:
        return False
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WAVE":
        return True
    if header.startswith(b"ID3"):
        return True
    if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return True
    if header.startswith(b"OggS") or header.startswith(b"fLaC"):
        return True
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return True
    return False


async def _verify_project_ownership(
    db: AsyncSession, project_id: UUID | None, current_user: User
) -> None:
    if project_id is None:
        return
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Proyecto no encontrado")
    if project.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No tienes permisos sobre este proyecto",
        )


def _assert_job_ownership(job: ProcessingJob | None, current_user: User) -> ProcessingJob:
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job no encontrado")
    if job.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="No tienes permisos para acceder a este job",
        )
    return job


async def _save_uploaded_audio(
    db: AsyncSession,
    current_user: User,
    project_id: UUID | None,
    file: UploadFile,
    asset_type: str,
) -> AudioAsset:
    """Validates size/magic bytes and persists an uploaded audio file scoped to current_user."""
    await _verify_project_ownership(db, project_id, current_user)

    _, raw_ext = os.path.splitext(file.filename or "")
    ext = raw_ext.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Formato no permitido. Usa: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}",
        )

    local_dir = os.path.join("storage", "input")
    os.makedirs(local_dir, exist_ok=True)

    asset_id = uuid.uuid4()
    local_path = os.path.join(local_dir, f"{asset_id}{ext}")
    max_bytes = settings.MAX_AUDIO_UPLOAD_MB * 1024 * 1024
    total_bytes = 0
    header_checked = False

    try:
        with open(local_path, "wb") as buffer:
            while True:
                chunk = await file.read(CHUNK_SIZE)
                if not chunk:
                    break
                if not header_checked:
                    if not validate_audio_magic_bytes(chunk[:16]):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="El archivo no corresponde a una cabecera de audio válida.",
                        )
                    header_checked = True
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"El archivo excede el límite máximo de {settings.MAX_AUDIO_UPLOAD_MB} MB.",
                    )
                buffer.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="El archivo de audio está vacío.",
            )
    except HTTPException:
        if os.path.exists(local_path):
            os.remove(local_path)
        raise

    db_asset = AudioAsset(
        id=asset_id,
        owner_id=current_user.id,
        project_id=project_id,
        s3_key=local_path,
        asset_type=asset_type,
        status="ready",
    )
    db.add(db_asset)
    await db.commit()
    await db.refresh(db_asset)
    return db_asset


def validate_storage_path(s3_key: str) -> str:
    """Ensures a local storage key resolves strictly inside the server storage directory."""
    if not s3_key or not isinstance(s3_key, str):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Ruta de archivo inválida.")

    storage_root = os.path.realpath("storage")
    resolved = os.path.realpath(s3_key)
    try:
        common = os.path.commonpath([storage_root, resolved])
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Ruta de almacenamiento inválida.") from err

    if common != storage_root or resolved == storage_root:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="La ruta del archivo está fuera del almacenamiento permitido.",
        )
    return resolved


async def _resolve_asset_path(
    db: AsyncSession,
    current_user: User,
    asset_id: UUID | None,
    asset_type: str,
    project_id: UUID | None = None,
) -> str | None:
    """Resolve an audio file path strictly owned by current_user without cross-project fallback."""
    if asset_id is not None:
        asset = await db.get(AudioAsset, asset_id)
        if not asset:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Asset {asset_id} no encontrado")
        if asset.owner_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="No tienes permisos para usar este archivo de audio",
            )
        if asset.asset_type != asset_type:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"El asset {asset_id} no corresponde al tipo requerido ({asset_type}).",
            )
        if project_id is not None and asset.project_id is not None and asset.project_id != project_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="El asset solicitado pertenece a otro proyecto.",
            )
        safe_path = validate_storage_path(asset.s3_key)
        if not os.path.exists(safe_path):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"El archivo físico para el asset {asset_id} no existe en el servidor; súbelo nuevamente.",
            )
        return safe_path

    if project_id is None:
        return None

    stmt = (
        select(AudioAsset)
        .where(
            AudioAsset.asset_type == asset_type,
            AudioAsset.owner_id == current_user.id,
            AudioAsset.project_id == project_id,
        )
        .order_by(desc(AudioAsset.created_at))
        .limit(1)
    )
    latest = (await db.execute(stmt)).scalar_one_or_none()
    if latest:
        safe_path = validate_storage_path(latest.s3_key)
        if os.path.exists(safe_path):
            return safe_path

    return None


@router.post("/process", response_model=schemas.ProcessingJobResponse)
async def trigger_processing(
    job_in: schemas.ProcessingJobCreate,
    current_user: Annotated[User, Depends(get_verified_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    await _verify_project_ownership(db, job_in.project_id, current_user)
    master_path = await _resolve_asset_path(
        db, current_user, job_in.master_asset_id, "master_track", project_id=job_in.project_id
    )
    stem_path = await _resolve_asset_path(
        db, current_user, job_in.stem_asset_id, "stem_track", project_id=job_in.project_id
    )

    if not master_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Debes subir primero el archivo de audio maestro.",
        )

    opts = job_in.options or {}
    if opts.get("is_isolated_stem") and job_in.job_type != "midi_generation:vocals" and not stem_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Debes seleccionar o subir el archivo stem aislado para este proyecto.",
        )

    db_job = ProcessingJob(
        owner_id=current_user.id,
        project_id=job_in.project_id,
        job_type=job_in.job_type,
        status="processing",
    )
    db.add(db_job)
    await db.commit()
    await db.refresh(db_job)

    task_options = {
        **(job_in.options or {}),
        "master_path": master_path,
        "stem_path": stem_path,
        "owner_id": str(current_user.id),
    }
    task = process_audio_asset.delay(
        str(db_job.id),
        str(job_in.project_id) if job_in.project_id else None,
        master_path,
        job_in.job_type,
        task_options,
    )

    db_job.task_id_uuid = UUID(task.id) if task.id else None
    await db.commit()
    await db.refresh(db_job)
    return db_job


@router.get("/download/midi/{job_id}")
async def download_midi(
    job_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Permite la descarga directa del archivo MIDI cuantizado generado."""
    job = _assert_job_ownership(await db.get(ProcessingJob, job_id), current_user)
    if job.project_id:
        await _verify_project_ownership(db, job.project_id, current_user)

    midi_filename = f"chart_{job_id}.mid"
    local_path = os.path.join("storage", "output", str(job_id), midi_filename)
    if not os.path.exists(local_path):
        raise HTTPException(status_code=404, detail="El archivo MIDI aún no ha sido generado o no existe localmente")

    return FileResponse(path=local_path, filename=midi_filename, media_type="audio/midi")


@router.get("/download/stem/{job_id}/{stem_name}")
async def download_stem(
    job_id: UUID,
    stem_name: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Permite la descarga interactiva de cada pista o stem (vocals, drums, bass, guitar, backing, song)."""
    if stem_name not in ["vocals", "drums", "bass", "guitar", "backing", "song"]:
        raise HTTPException(status_code=400, detail="Nombre de stem no válido. Use: vocals, drums, bass, guitar, backing o song")

    job = _assert_job_ownership(await db.get(ProcessingJob, job_id), current_user)
    if job.project_id:
        await _verify_project_ownership(db, job.project_id, current_user)

    ext = "ogg" if stem_name == "song" else "wav"
    media_type = "audio/ogg" if stem_name == "song" else "audio/wav"
    local_path = os.path.join("storage", "output", str(job_id), f"{stem_name}.{ext}")

    if not os.path.exists(local_path):
        raise HTTPException(status_code=404, detail=f"El recurso '{stem_name}' no existe o no ha sido procesado aún")

    return FileResponse(path=local_path, filename=f"{stem_name}_{job_id}.{ext}", media_type=media_type)


@router.post("/upload", response_model=schemas.AudioAssetResponse)
async def upload_audio_file(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    project_id: UUID | None = None,
    file: UploadFile = File(...),
):
    """Permite al frontend subir el archivo de audio maestro validado."""
    return await _save_uploaded_audio(db, current_user, project_id, file, "master_track")


@router.post("/upload-stem", response_model=schemas.AudioAssetResponse)
async def upload_stem_file(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    project_id: UUID | None = None,
    file: UploadFile = File(...),
):
    """Permite al frontend subir un stem individual validado para procesamiento de IA."""
    return await _save_uploaded_audio(db, current_user, project_id, file, "stem_track")


@router.get("/jobs/{job_id}", response_model=schemas.ProcessingJobResponse)
async def get_job_status(
    job_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    """Permite al frontend consultar el progreso del análisis de forma interactiva (polling)."""
    job = _assert_job_ownership(await db.get(ProcessingJob, job_id), current_user)
    if job.project_id:
        await _verify_project_ownership(db, job.project_id, current_user)
    return job


@router.post("/import-con")
async def import_con_package(
    current_user: Annotated[User, Depends(get_verified_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    project_id: UUID | None = None,
    file: UploadFile = File(...),
):
    """
    Desempaqueta un archivo Xbox 360 CON/STFS (Rock Band 3 / C3), extrae `songs.dta`,
    el `.mid` y los canales `.mogg` a `song.ogg` + stems `.wav`.
    """
    await _verify_project_ownership(db, project_id, current_user)

    max_con_mb = max(settings.MAX_AUDIO_UPLOAD_MB, 150)
    max_con_bytes = max_con_mb * 1024 * 1024
    chunks: list[bytes] = []
    total_size = 0
    while True:
        chunk = await file.read(CHUNK_SIZE)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_con_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"El paquete CON supera el límite máximo permitido ({max_con_mb} MB).",
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if len(raw_bytes) < 0xB000 or raw_bytes[:4] not in STFS_MAGICS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El archivo no tiene una cabecera válida de paquete Xbox 360 CON/LIVE/PIRS.",
        )

    try:
        extracted = await asyncio.to_thread(extract_con_song_package, raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    job_uuid = uuid.uuid4()
    asset_uuid = uuid.uuid4()
    output_dir = os.path.join("storage", "output", str(job_uuid))
    master_path = os.path.join("storage", "input", f"{asset_uuid}.ogg")
    meta = extracted["metadata"] or {}

    try:
        written_stems = await asyncio.to_thread(
            materialize_con_audio_stems,
            extracted["audio_bytes"],
            meta.get("tracks") or {},
            meta.get("pans"),
            output_dir,
            master_path,
        )

        db_asset = AudioAsset(
            id=asset_uuid,
            owner_id=current_user.id,
            project_id=project_id,
            s3_key=master_path,
            asset_type="master_track",
            status="ready",
        )
        db.add(db_asset)

        db_job = ProcessingJob(
            id=job_uuid,
            owner_id=current_user.id,
            project_id=project_id,
            job_type="con_import",
            status="completed",
            result_data={
                "source": "xbox360_con",
                "stems": written_stems,
                "metadata": meta,
            },
        )
        db.add(db_job)
        await db.commit()
    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        if os.path.exists(master_path):
            try:
                os.remove(master_path)
            except OSError:
                pass
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"No se pudo decodificar el audio del paquete CON: {exc}",
        ) from exc

    midi_bytes = extracted.get("midi_bytes")
    chart_bytes = extracted.get("chart_bytes")
    return {
        "job_id": str(job_uuid),
        "master_asset_id": str(asset_uuid),
        "filename": extracted.get("midi_filename") or "notes.mid",
        "midi_base64": base64.b64encode(midi_bytes).decode("ascii") if midi_bytes else None,
        "chart_text": chart_bytes.decode("utf-8", errors="replace") if chart_bytes else None,
        "metadata": meta,
        "stems": written_stems,
    }
