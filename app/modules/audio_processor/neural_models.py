"""Lazy-loaded neural transcription helpers (Spotify Basic Pitch ONNX + Faster-Whisper).

Both models run on CPU with zero TensorFlow dependency on Python 3.13+ and fall back
gracefully to None so the multi-band DSP pipeline always guarantees output.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger()

_WHISPER_MODEL: Any = None
_BASIC_PITCH_MODEL: Any = None


def _resolve_basic_pitch_onnx_path() -> str | None:
    """Locates the prepackaged ONNX model file inside basic_pitch."""
    try:
        import basic_pitch

        pkg_dir = Path(basic_pitch.__file__).resolve().parent
        candidates = [
            pkg_dir / "saved_models" / "icassp_2022" / "nmp.onnx",
            pkg_dir / "saved_models" / "icassp_2022" / "model.onnx",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    except Exception:
        return None
    return None


def _get_basic_pitch_model():
    global _BASIC_PITCH_MODEL
    if _BASIC_PITCH_MODEL is not None:
        return _BASIC_PITCH_MODEL

    from basic_pitch.inference import Model

    onnx_path = _resolve_basic_pitch_onnx_path()
    if not onnx_path:
        raise FileNotFoundError("Basic Pitch ONNX model file (nmp.onnx) not found.")
    _BASIC_PITCH_MODEL = Model(onnx_path)
    return _BASIC_PITCH_MODEL


def transcribe_melodic_with_basic_pitch(
    audio_path: str,
    sensitivity: float = 60.0,
    instrument: str = "guitar",
    genre_profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
    """
    Runs Spotify Basic Pitch (ONNX) on a separated melodic stem and clusters polyphonic
    note events into timestamped onset/chord records with exact MIDI pitches and durations.
    Thresholds and chord clustering adapt to sensitivity and the resolved genre profile.
    """
    if not audio_path or not os.path.exists(audio_path):
        return None

    try:
        from basic_pitch.inference import predict
    except Exception as import_err:
        logger.info("basic-pitch unavailable, falling back to DSP", reason=str(import_err))
        return None

    try:
        gp = genre_profile or {}
        sens = max(10.0, min(100.0, float(sensitivity)))
        # Higher sensitivity lowers onset/frame thresholds
        norm_sens = (sens - 10.0) / 90.0  # 0.0 .. 1.0
        onset_bias = float(gp.get("bp_onset_bias", 0.0))
        frame_bias = float(gp.get("bp_frame_bias", 0.0))
        min_note_len_ms = float(gp.get("bp_min_note_ms", 75.0))
        cluster_window_sec = float(gp.get("chord_cluster_sec", 0.045))

        onset_threshold = round(min(0.88, max(0.28, (0.68 - 0.34 * norm_sens) + onset_bias)), 3)
        frame_threshold = round(min(0.75, max(0.20, (0.45 - 0.22 * norm_sens) + frame_bias)), 3)

        min_freq = 35.0 if instrument == "bass" else 75.0
        max_freq = 420.0 if instrument == "bass" else 1400.0

        model = _get_basic_pitch_model()
        _, _, note_events = predict(
            audio_path,
            model_or_model_path=model,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=min_note_len_ms,
            minimum_frequency=min_freq,
            maximum_frequency=max_freq,
            melodia_trick=True,
        )

        if not note_events:
            return []

        # Sort chronologically by start_time
        sorted_events = sorted(note_events, key=lambda ev: float(ev[0]))

        # Cluster simultaneous/arpeggiated notes within genre-calibrated window into polyphonic chords
        clusters: list[list[tuple[float, float, int, float]]] = []
        for ev in sorted_events:
            start_t = float(ev[0])
            end_t = float(ev[1])
            midi_pitch = int(round(float(ev[2])))
            amplitude = float(ev[3])

            if clusters and abs(start_t - clusters[-1][0][0]) <= cluster_window_sec:
                clusters[-1].append((start_t, end_t, midi_pitch, amplitude))
            else:
                clusters.append([(start_t, end_t, midi_pitch, amplitude)])

        results: list[dict[str, Any]] = []
        for cluster in clusters:
            t_start = float(cluster[0][0])
            t_end = float(max(c[1] for c in cluster))
            duration_sec = max(0.0, t_end - t_start)

            # Deduplicate identical pitches within the cluster keeping strongest amplitude
            best_by_pitch: dict[int, float] = {}
            for _, _, p, amp in cluster:
                if p not in best_by_pitch or amp > best_by_pitch[p]:
                    best_by_pitch[p] = amp

            lead_pitch, max_amp = max(best_by_pitch.items(), key=lambda kv: kv[1])
            # Only treat secondary pitches as true chord tones if they carry meaningful energy (>= 55% of lead)
            chord_pitches = sorted(p for p, amp in best_by_pitch.items() if amp >= max_amp * 0.55)
            if not chord_pitches:
                chord_pitches = [lead_pitch]
            pitch_hz = float(440.0 * (2.0 ** ((lead_pitch - 69) / 12.0)))

            results.append(
                {
                    "time": t_start,
                    "duration_sec": duration_sec,
                    "midi_pitch": lead_pitch,
                    "midi_pitches": chord_pitches,
                    "pitch": pitch_hz,
                    "centroid": pitch_hz,
                    "chroma_class": int(lead_pitch % 12),
                    "chord_density": max(1, min(3, len(chord_pitches))),
                    "strength": float(min(1.0, max(0.05, max_amp))),
                    "rms": float(min(0.4, max_amp * 0.25)),
                    "sustain_ratio": 0.65 if duration_sec >= 0.35 else 0.15,
                    "source": "basic_pitch",
                }
            )

        logger.info(
            "Basic Pitch neural transcription finished",
            instrument=instrument,
            genre=gp.get("key", "auto"),
            raw_notes=len(note_events),
            clustered_events=len(results),
        )
        return results
    except Exception as exc:
        logger.warn("Basic Pitch inference failed, using DSP fallback", error=str(exc))
        return None


def _get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL

    from faster_whisper import WhisperModel

    model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
    _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def transcribe_vocals_with_whisper(audio_path: str) -> list[dict[str, Any]] | None:
    """
    Runs Faster-Whisper word-level timestamp alignment on an isolated vocal stem,
    producing lyric tokens with start/end times and phrase boundaries.
    """
    if not audio_path or not os.path.exists(audio_path):
        return None

    try:
        model = _get_whisper_model()
        segments, info = model.transcribe(
            audio_path,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )

        words_out: list[dict[str, Any]] = []
        for segment in segments:
            seg_words = getattr(segment, "words", None) or []
            cleaned_words = [
                w for w in seg_words if getattr(w, "word", "") and w.word.strip()
            ]
            for idx, w in enumerate(cleaned_words):
                start_t = float(getattr(w, "start", segment.start))
                end_t = float(getattr(w, "end", start_t + 0.18))
                prob = float(getattr(w, "probability", 0.85) or 0.85)
                token = w.word.strip()
                words_out.append(
                    {
                        "time": max(0.0, start_t),
                        "duration_sec": max(0.08, end_t - start_t),
                        "lyric": token,
                        "confidence": round(float(min(0.99, max(0.55, prob))), 2),
                        "phrase_start": idx == 0,
                        "phrase_end": idx == len(cleaned_words) - 1,
                        "language": getattr(info, "language", None),
                    }
                )

        logger.info("Whisper vocal word alignment finished", word_count=len(words_out))
        return words_out
    except Exception as exc:
        logger.warn("Whisper vocal transcription failed, using DSP fallback", error=str(exc))
        return None
