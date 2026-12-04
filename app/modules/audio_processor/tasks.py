import asyncio
import os
import shutil
from uuid import UUID

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.modules.audio_processor.forced_lyrics import UnsupportedLyrics, force_align_lyrics
from app.modules.audio_processor.models import AudioAsset, ProcessingJob
from app.modules.audio_processor.neural_models import (
    prepare_vocal_audio_16k,
    extend_sustained_vocal_durations,
    parse_guide_lyrics,
    transcribe_melodic_with_basic_pitch,
    transcribe_vocals_with_whisper,
)
from app.modules.audio_processor.processor import AudioProcessor
from app.modules.audio_processor.vocal_melody import align_vocal_pitches, detect_vocal_pitches, write_vocal_midi
from app.modules.projects.models import Project  # noqa: F401 - register FK table in SQLAlchemy metadata
from app.modules.users.models import User  # noqa: F401 - register FK table in SQLAlchemy metadata
from app.worker.celery_app import celery_app

logger = structlog.get_logger()

# Use NullPool for Celery to avoid asyncpg 'attached to different loop' errors across multiple asyncio.run() calls
celery_engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
CelerySessionLocal = async_sessionmaker(bind=celery_engine, class_=AsyncSession, expire_on_commit=False)


async def update_job_status(
    job_id: str,
    status: str,
    error_details: str | None = None,
    result_data: dict | None = None,
):
    async with CelerySessionLocal() as db:
        job = await db.get(ProcessingJob, UUID(job_id))
        if job:
            job.status = status
            if error_details:
                job.error_details = error_details
            if result_data is not None:
                job.result_data = result_data
            await db.commit()
            logger.info("Updated job status in DB", job_id=job_id, status=status)


async def save_midi_asset(project_id: str | None, s3_key: str, owner_id: str | None = None):
    if not project_id or project_id == "None":
        return
    async with CelerySessionLocal() as db:
        asset = AudioAsset(
            project_id=UUID(project_id),
            owner_id=UUID(owner_id) if owner_id and owner_id != "None" else None,
            s3_key=s3_key,
            asset_type="midi_export",
            status="ready",
        )
        db.add(asset)
        await db.commit()
        logger.info("Saved MIDI asset metadata in DB", project_id=project_id, s3_key=s3_key)


@celery_app.task(bind=True, name="process_audio_asset")
def process_audio_asset(
    self,
    job_id: str,
    project_id: str | None,
    s3_key: str,
    job_type: str,
    options: dict | None = None,
):
    options = options or {}
    logger.info("Starting audio processing task", job_id=job_id, project_id=project_id, job_type=job_type, options=options)

    asyncio.run(update_job_status(job_id, "processing"))

    try:
        local_output_dir = os.path.join("storage", "output", job_id)
        os.makedirs(local_output_dir, exist_ok=True)

        input_audio_path = options.get("master_path")
        if not input_audio_path or not os.path.exists(input_audio_path):
            raise FileNotFoundError("El archivo de audio maestro solicitado ya no existe en disco.")

        target_instrument = "guitar"
        if ":" in job_type:
            _, target_instrument = job_type.split(":", 1)
        target_instrument = target_instrument.lower()
        if target_instrument not in ["guitar", "bass", "drums", "vocals"]:
            target_instrument = "guitar"

        processor = AudioProcessor(sample_rate=44100)
        y_master, sr_master = processor.load_audio(input_audio_path)
        tempo_data = processor.analyze_tempo(y_master)
        detected_bpm = round(float(tempo_data.get("bpm", 120.0)), 1)

        is_isolated_stem = bool(options.get("is_isolated_stem", True))
        warnings: list[dict] = []

        if is_isolated_stem and target_instrument != "vocals":
            stem_audio_path = options.get("stem_path")
            if not stem_audio_path or not os.path.exists(stem_audio_path):
                raise FileNotFoundError("No se encontró el stem aislado requerido (stem_path).")

            output_stem_path = os.path.join(local_output_dir, f"{target_instrument}.wav")
            processor.convert_to_wav(stem_audio_path, output_stem_path)

            song_ogg_path = os.path.join(local_output_dir, "song.ogg")
            processor.convert_to_ogg(input_audio_path, song_ogg_path)

            stems = {target_instrument: output_stem_path, "song": song_ogg_path}
        else:
            # Separate full song into 6 stems using Demucs (htdemucs_6s), reusing cached stems per master asset
            master_key = os.path.splitext(os.path.basename(input_audio_path))[0]
            cache_dir = os.path.join("storage", "cache", "htdemucs_6s", master_key)
            cached_target = os.path.join(cache_dir, f"{target_instrument}.wav")

            if os.path.exists(cached_target):
                logger.info("Reusing cached htdemucs_6s stems for master asset", cache_dir=cache_dir)
                stems = {}
                for fname in ("vocals.wav", "drums.wav", "bass.wav", "guitar.wav", "backing.wav", "song.ogg"):
                    src_cached = os.path.join(cache_dir, fname)
                    if os.path.exists(src_cached):
                        dest_job = os.path.join(local_output_dir, fname)
                        shutil.copy(src_cached, dest_job)
                        stem_key = os.path.splitext(fname)[0]
                        stems[stem_key] = dest_job
            else:
                stems = processor.separate_stems_mock(
                    input_audio_path,
                    local_output_dir,
                    target_instrument=target_instrument,
                    model_name="htdemucs_6s",
                )
                os.makedirs(cache_dir, exist_ok=True)
                for stem_key, stem_file_path in stems.items():
                    if stem_file_path and os.path.exists(stem_file_path):
                        shutil.copy(stem_file_path, os.path.join(cache_dir, os.path.basename(stem_file_path)))

        stem_path = stems.get(target_instrument)
        if stem_path and os.path.exists(stem_path):
            logger.info("Loading stem for onset detection", instrument=target_instrument, path=stem_path)
            y_stem, _ = processor.load_audio(stem_path)
        else:
            logger.warn("Stem file not found, falling back to master track", instrument=target_instrument)
            y_stem = y_master

        run_options = dict(options)
        genre_profile = processor.resolve_genre_profile(run_options.get("genre"), y_stem=y_stem)
        run_options["genre_profile"] = genre_profile

        vocal_words = None
        use_neural = bool(run_options.get("use_neural_model", True))
        engine_label = "DSP Multi-Banda + HPSS"

        if use_neural and stem_path and os.path.exists(stem_path):
            if target_instrument in ("guitar", "bass"):
                neural_events = transcribe_melodic_with_basic_pitch(
                    stem_path,
                    sensitivity=float(run_options.get("sensitivity", 60.0)),
                    instrument=target_instrument,
                    genre_profile=genre_profile,
                )
                if neural_events:
                    run_options["neural_events"] = neural_events
                    engine_label = "Basic Pitch (ONNX)"
            elif target_instrument == "vocals":
                guide_lyrics = run_options.get("guide_lyrics")
                _, stanzas = parse_guide_lyrics(guide_lyrics if isinstance(guide_lyrics, str) else None)
                if stanzas and all(stanza["seconds"] is None for stanza in stanzas):
                    audio_16k = prepare_vocal_audio_16k(stem_path, y_stem, processor.sr)
                    try:
                        vocal_words = force_align_lyrics(audio_16k, stanzas)
                    except UnsupportedLyrics as exc:
                        warnings.append({
                            "id": f"w-lyrics-format-{job_id}", "severity": "warning", "tick": 0,
                            "message": f"{exc} Se usará Whisper con letra guía.",
                        })
                    else:
                        vocal_words = extend_sustained_vocal_durations(vocal_words, y_stem, processor.sr)
                        engine_label = "Wav2Vec2 (alineación forzada con TXT)"
                        uncertain = sum(word["confidence"] < 0.5 for word in vocal_words)
                        if uncertain:
                            warnings.append({
                                "id": f"w-lyrics-{job_id}", "severity": "warning", "tick": 0,
                                "message": f"{uncertain} palabras tienen baja confianza acústica. Revisa sus tiempos.",
                            })
                if vocal_words is None:
                    vocal_words = transcribe_vocals_with_whisper(
                        stem_path,
                        y_stem=y_stem,
                        sr=processor.sr,
                        guide_lyrics=guide_lyrics if isinstance(guide_lyrics, str) else None,
                    )
                    if vocal_words:
                        engine_label = (
                            "Faster-Whisper + Letra Guía (Karaoke)"
                            if isinstance(guide_lyrics, str) and guide_lyrics.strip()
                            else "Faster-Whisper (Palabra por palabra)"
                        )

        if target_instrument == "vocals":
            if not stem_path or not os.path.exists(stem_path):
                raise ValueError("Falta el stem vocal necesario para detectar la melodía.")
            pitches = detect_vocal_pitches(y_stem, processor.sr)
            run_options["vocal_events"] = align_vocal_pitches(pitches, vocal_words or [])
            engine_label = (engine_label + " + " if vocal_words else "") + "Melodía vocal (YIN)"
            onsets = {}
        else:
            onsets = processor.detect_notes_and_onsets(y_stem, instrument=target_instrument, options=run_options)

        midi_track_map = {
            "guitar": "PART GUITAR",
            "bass": "PART BASS",
            "drums": "PART DRUMS",
            "vocals": "PART VOCALS",
        }
        track_name = midi_track_map.get(target_instrument, "PART GUITAR")
        track_onsets = {track_name: onsets}

        midi_filename = f"chart_{job_id}.mid"
        local_midi_path = os.path.join(local_output_dir, midi_filename)

        frontend_notes = processor.generate_frontend_notes(
            tempo_data,
            track_onsets,
            target_instrument,
            ticks_per_beat=int(run_options.get("ticks_per_beat", 192) or 192),
            options=run_options,
        )

        if target_instrument == "vocals":
            write_vocal_midi(local_midi_path, frontend_notes, int(run_options.get("ticks_per_beat") or 192),
                             float(run_options.get("bpm") or detected_bpm), run_options.get("bpms"))
        else:
            processor.generate_midi_chart(tempo_data, track_onsets, local_midi_path, options=run_options)

        genre_origin = "Auto-detectado" if genre_profile.get("auto_detected") else "Manual"
        warnings.append(
            {
                "id": f"w-engine-{job_id}",
                "tick": 0,
                "message": (
                    f"Motor {target_instrument}: {engine_label} · Perfil: "
                    f"{genre_profile.get('label', 'Rock')} ({genre_origin})."
                ),
                "severity": "info",
            }
        )

        # Build authentic analysis warnings
        requested_bpm = float(options.get("bpm") or detected_bpm)
        if abs(detected_bpm - requested_bpm) >= 3.0:
            warnings.append(
                {
                    "id": f"w-bpm-{job_id}",
                    "tick": 0,
                    "message": f"Tempo detectado en el audio: {detected_bpm} BPM (actual en editor: {requested_bpm} BPM).",
                    "severity": "warning",
                }
            )
        if len(frontend_notes) == 0:
            warnings.append(
                {
                    "id": f"w-empty-{job_id}",
                    "tick": 0,
                    "message": "No se detectaron transientes claros; prueba aumentar la sensibilidad o verificar el stem.",
                    "severity": "warning",
                }
            )
        phrase_count = sum(1 for n in frontend_notes if n.get("type") in ("star_power", "solo"))
        if phrase_count > 0:
            warnings.append(
                {
                    "id": f"w-phrases-{job_id}",
                    "tick": 0,
                    "message": f"Se sugirieron {phrase_count} secciones de Star Power / Solo según la densidad rítmica.",
                    "severity": "info",
                }
            )

        midi_s3_key = f"projects/{project_id}/charts/{midi_filename}"
        asyncio.run(save_midi_asset(project_id, midi_s3_key, owner_id=options.get("owner_id")))
        asyncio.run(
            update_job_status(
                job_id,
                "completed",
                result_data={
                    "notes": frontend_notes,
                    "detected_bpm": detected_bpm,
                    "warnings": warnings,
                },
            )
        )

        logger.info("Audio processing task completed successfully", job_id=job_id, notes_count=len(frontend_notes))
        return {
            "status": "completed",
            "job_id": job_id,
            "project_id": project_id,
            "midi_s3_key": midi_s3_key,
            "bpm": detected_bpm,
        }
    except Exception as e:
        logger.error("Audio processing task failed", job_id=job_id, error=str(e))
        asyncio.run(update_job_status(job_id, "failed", error_details=str(e)))
        if getattr(self.request, "id", None):
            self.update_state(state="FAILURE", meta={"exc_type": type(e).__name__, "exc_message": str(e)})
        raise
