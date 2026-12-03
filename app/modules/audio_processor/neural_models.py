"""Lazy-loaded neural transcription helpers (Spotify Basic Pitch ONNX + Faster-Whisper).

Both models run on CPU with zero TensorFlow dependency on Python 3.13+ and fall back
gracefully to None so the multi-band DSP pipeline always guarantees output.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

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


_LRC_TAG_GLOBAL_RE = re.compile(r"\[(\d{1,2}:)?(\d{1,2}):(\d{1,2})([.,]\d+)?\]|\[(\d+(?:\.\d+)?)\]")
_ANGLE_WORD_TAG_RE = re.compile(r"<(\d{1,2}:)?(\d{1,2}):(\d{1,2})([.,]\d+)?>")
_LRC_OFFSET_RE = re.compile(r"^\[offset:\s*([+-]?\d+)\s*\]$", re.IGNORECASE)
_LRC_META_RE = re.compile(r"^\[[a-z]{1,12}:.*\]$", re.IGNORECASE)
_SUBTITLE_CUE_RE = re.compile(
    r"^((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\s*-->\s*((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)"
)


def _normalize_word_token(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.lower())
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", ascii_only)


def _parse_clock_seconds(clock: str) -> float | None:
    normalized = clock.strip().replace(",", ".")
    parts = normalized.split(":")
    try:
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        return float(normalized)
    except ValueError:
        return None


def parse_guide_lyrics(raw_text: str | None) -> tuple[str, list[dict[str, Any]]]:
    """Extracts clean prompt text and stanzas from plain text, `.lrc`, `.srt`, or `.vtt`."""
    if not raw_text or not raw_text.strip():
        return "", []

    normalized = raw_text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    stanzas: list[dict[str, Any]] = []

    if re.search(r"^\s*WEBVTT\b|-->", normalized, re.MULTILINE):
        for block in re.split(r"\n{2,}", normalized):
            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
            if not lines or lines[0].startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
                continue
            cue_idx = next((idx for idx, ln in enumerate(lines) if _SUBTITLE_CUE_RE.match(ln)), -1)
            if cue_idx == -1:
                continue
            m = _SUBTITLE_CUE_RE.match(lines[cue_idx])
            if not m:
                continue
            start_s = _parse_clock_seconds(m.group(1))
            end_s = _parse_clock_seconds(m.group(2))
            if start_s is None:
                continue
            body = re.sub(r"<[^>]+>", " ", " ".join(lines[cue_idx + 1 :]))
            body = re.sub(r"\s+", " ", body).strip()
            words = [w for w in body.split() if w]
            if words:
                stanzas.append(
                    {
                        "seconds": max(0.0, start_s),
                        "end_seconds": end_s if end_s is not None and end_s > start_s else None,
                        "text": " ".join(words),
                        "words": words,
                    }
                )
        if stanzas:
            stanzas.sort(key=lambda s: float(s["seconds"]))
            prompt = " / ".join(s["text"] for s in stanzas)[:600]
            return prompt, stanzas

    offset_sec = 0.0
    for line in normalized.split("\n"):
        off_match = _LRC_OFFSET_RE.match(line.strip())
        if off_match:
            offset_sec = int(off_match.group(1)) / 1000.0
            break

    has_any_timestamp = bool(_LRC_TAG_GLOBAL_RE.search(normalized))
    for line in normalized.split("\n"):
        trimmed = line.strip()
        if not trimmed:
            continue
        tags = list(_LRC_TAG_GLOBAL_RE.finditer(trimmed))
        if has_any_timestamp and not tags:
            # Skip non-timestamped LRC metadata or comments when timestamped lines exist
            continue
        if _LRC_META_RE.match(trimmed) and not tags:
            continue

        clean_body = _LRC_TAG_GLOBAL_RE.sub("", trimmed)
        clean_body = _ANGLE_WORD_TAG_RE.sub(" ", clean_body)
        clean_body = re.sub(r"\s+", " ", clean_body).strip()
        words = [w for w in clean_body.split() if w]
        if not words:
            continue

        if tags:
            for tag in tags:
                sec = _parse_clock_seconds(tag.group(0)[1:-1])
                if sec is not None:
                    stanzas.append(
                        {
                            "seconds": max(0.0, sec - offset_sec),
                            "end_seconds": None,
                            "text": " ".join(words),
                            "words": words,
                        }
                    )
        else:
            stanzas.append(
                {
                    "seconds": None,
                    "end_seconds": None,
                    "text": " ".join(words),
                    "words": words,
                }
            )

    if has_any_timestamp:
        stanzas.sort(key=lambda s: float(s["seconds"] or 0.0))

    prompt = " / ".join(s["text"] for s in stanzas)[:600]
    return prompt, stanzas


def extend_sustained_vocal_durations(
    words_out: list[dict[str, Any]],
    y_stem: np.ndarray | None,
    sr: int = 44100,
    max_sustain_sec: float = 4.5,
) -> list[dict[str, Any]]:
    """
    Measures real RMS decay on the isolated vocal stem so held karaoke vowels
    preserve their full sustain length instead of truncating at Whisper's short word box.
    """
    if not words_out or y_stem is None or len(y_stem) < max(512, sr // 10):
        return words_out

    hop_length = 512
    frame_length = 2048
    import librosa

    rms = librosa.feature.rms(y=y_stem, frame_length=frame_length, hop_length=hop_length)[0]
    if len(rms) == 0:
        return words_out

    global_peak = float(np.percentile(rms, 98))
    if global_peak <= 1e-4:
        return words_out

    frame_sec = hop_length / float(sr)
    ordered = sorted(words_out, key=lambda item: float(item.get("time", 0.0)))

    for idx, item in enumerate(ordered):
        start_t = max(0.0, float(item.get("time", 0.0)))
        orig_dur = max(0.08, float(item.get("duration_sec", 0.18)))
        end_t = start_t + orig_dur

        next_start = float(ordered[idx + 1].get("time", end_t + max_sustain_sec)) if idx + 1 < len(ordered) else start_t + max_sustain_sec
        upper_t = min(start_t + max_sustain_sec, max(end_t, next_start - 0.04))
        if upper_t <= end_t + 0.03:
            continue

        start_f = max(0, min(len(rms) - 1, int(start_t / frame_sec)))
        end_f = max(start_f + 1, min(len(rms), int(np.ceil(end_t / frame_sec))))
        upper_f = max(end_f, min(len(rms), int(np.floor(upper_t / frame_sec))))

        word_slice = rms[start_f:end_f]
        word_peak = float(np.percentile(word_slice, 80)) if len(word_slice) > 0 else global_peak * 0.35
        hold_threshold = max(global_peak * 0.06, word_peak * 0.24)

        last_active_f = end_f - 1
        dip_frames = 0
        for f_idx in range(end_f, upper_f):
            if rms[f_idx] >= hold_threshold:
                last_active_f = f_idx
                dip_frames = 0
            else:
                dip_frames += 1
                if dip_frames > 2:
                    break

        extended_end = max(end_t, min(upper_t, (last_active_f + 1) * frame_sec))
        item["duration_sec"] = round(max(orig_dur, extended_end - start_t), 3)

    return ordered


def _interpolate_missing_words(
    tokens: list[str],
    window_start: float,
    window_end: float,
    phrase_start_first: bool,
    phrase_end_last: bool,
    confidence: float = 0.72,
) -> list[dict[str, Any]]:
    if not tokens:
        return []
    span = max(0.24 * len(tokens), window_end - window_start)
    step = min(0.55, span / len(tokens))
    dur = max(0.10, min(0.45, step * 0.78))
    out: list[dict[str, Any]] = []
    for idx, tok in enumerate(tokens):
        out.append(
            {
                "time": round(window_start + idx * step, 3),
                "duration_sec": round(dur, 3),
                "lyric": tok,
                "confidence": confidence,
                "phrase_start": phrase_start_first and idx == 0,
                "phrase_end": phrase_end_last and idx == len(tokens) - 1,
            }
        )
    return out


def _align_token_sequence(
    guide_tokens: list[tuple[str, bool, bool]],
    whisper_slice: list[dict[str, Any]],
    fallback_start: float,
    fallback_end: float,
) -> list[dict[str, Any]]:
    """Aligns exact guide words `(word, phrase_start, phrase_end)` onto Whisper word timings."""
    if not guide_tokens:
        return []
    if not whisper_slice:
        return _interpolate_missing_words(
            [g[0] for g in guide_tokens],
            fallback_start,
            fallback_end,
            phrase_start_first=guide_tokens[0][1],
            phrase_end_last=guide_tokens[-1][2],
        )

    g_norm = [_normalize_word_token(g[0]) for g in guide_tokens]
    w_norm = [_normalize_word_token(str(w.get("lyric", ""))) for w in whisper_slice]

    # When lengths match within a tight stanza, preserve natural 1:1 rhythm alignment
    if len(guide_tokens) == len(whisper_slice):
        aligned: list[dict[str, Any]] = []
        for idx, ((word_txt, is_start, is_end), w_item) in enumerate(zip(guide_tokens, whisper_slice)):
            aligned.append(
                {
                    **w_item,
                    "lyric": word_txt,
                    "phrase_start": is_start,
                    "phrase_end": is_end,
                }
            )
        return aligned

    matcher = SequenceMatcher(None, g_norm, w_norm, autojunk=False)
    anchors: dict[int, dict[str, Any]] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            g_idx = block.a + offset
            w_idx = block.b + offset
            if g_idx < len(guide_tokens) and w_idx < len(whisper_slice):
                anchors[g_idx] = whisper_slice[w_idx]

    if not anchors:
        return _interpolate_missing_words(
            [g[0] for g in guide_tokens],
            float(whisper_slice[0].get("time", fallback_start)),
            max(
                fallback_end,
                float(whisper_slice[-1].get("time", fallback_start)) + float(whisper_slice[-1].get("duration_sec", 0.3)),
            ),
            phrase_start_first=guide_tokens[0][1],
            phrase_end_last=guide_tokens[-1][2],
        )

    # Walk guide tokens and fill unmatched runs cleanly between adjacent Whisper anchors
    result: list[dict[str, Any]] = []
    idx = 0
    while idx < len(guide_tokens):
        if idx in anchors:
            word_txt, is_start, is_end = guide_tokens[idx]
            w_item = anchors[idx]
            result.append(
                {
                    **w_item,
                    "lyric": word_txt,
                    "phrase_start": is_start,
                    "phrase_end": is_end,
                }
            )
            idx += 1
            continue

        run_end = idx
        while run_end < len(guide_tokens) and run_end not in anchors:
            run_end += 1

        prev_anchor = anchors.get(idx - 1)
        next_anchor = anchors.get(run_end)
        seg_start = (
            float(prev_anchor["time"]) + max(0.08, float(prev_anchor.get("duration_sec", 0.2))) + 0.02
            if prev_anchor
            else max(fallback_start, float(whisper_slice[0].get("time", fallback_start)))
        )
        if next_anchor:
            seg_end = max(seg_start + 0.14 * (run_end - idx), float(next_anchor["time"]) - 0.03)
        else:
            last_w_end = float(whisper_slice[-1].get("time", seg_start)) + float(whisper_slice[-1].get("duration_sec", 0.35))
            seg_end = max(seg_start + 0.25 * (run_end - idx), fallback_end, last_w_end)

        run_len = run_end - idx
        step = max(0.10, (seg_end - seg_start) / run_len)
        dur = max(0.08, min(0.65, step * 0.80))
        for offset in range(run_len):
            word_txt, is_start, is_end = guide_tokens[idx + offset]
            w_start = seg_start + offset * step
            w_dur = (seg_end - w_start) if (offset == run_len - 1 and not next_anchor and seg_end > w_start) else dur
            result.append(
                {
                    "time": round(w_start, 3),
                    "duration_sec": round(max(0.08, w_dur), 3),
                    "lyric": word_txt,
                    "confidence": 0.82,
                    "phrase_start": is_start,
                    "phrase_end": is_end,
                }
            )
        idx = run_end

    return result


def align_whisper_with_guide_lyrics(
    whisper_words: list[dict[str, Any]],
    guide_lyrics: str | None,
) -> list[dict[str, Any]]:
    """
    Combines Whisper word timestamps & durations with exact user-provided guide lyrics
    (plain `.txt` or `.lrc` / `.srt` / `.vtt`), fixing spelling while keeping karaoke timings.
    """
    _, stanzas = parse_guide_lyrics(guide_lyrics)
    if not stanzas:
        return whisper_words

    ordered_whisper = sorted(whisper_words or [], key=lambda item: float(item.get("time", 0.0)))
    has_timestamps = any(s.get("seconds") is not None for s in stanzas)

    if has_timestamps:
        aligned_all: list[dict[str, Any]] = []
        w_cursor = 0
        for s_idx, stanza in enumerate(stanzas):
            s_start = float(stanza["seconds"] or 0.0)
            next_start = (
                float(stanzas[s_idx + 1]["seconds"])
                if s_idx + 1 < len(stanzas) and stanzas[s_idx + 1].get("seconds") is not None
                else (float(stanza["end_seconds"]) if stanza.get("end_seconds") else s_start + max(1.5, len(stanza["words"]) * 0.45))
            )
            win_lo = s_start - 0.65
            win_hi = max(s_start + 0.35, next_start - 0.15)

            while w_cursor < len(ordered_whisper) and float(ordered_whisper[w_cursor].get("time", 0.0)) < win_lo:
                w_cursor += 1
            win_end_idx = w_cursor
            while win_end_idx < len(ordered_whisper) and float(ordered_whisper[win_end_idx].get("time", 0.0)) <= win_hi:
                win_end_idx += 1

            win_whisper = ordered_whisper[w_cursor:win_end_idx]
            w_cursor = win_end_idx

            g_words = stanza["words"]
            guide_tokens = [(w, i == 0, i == len(g_words) - 1) for i, w in enumerate(g_words)]
            aligned_all.extend(_align_token_sequence(guide_tokens, win_whisper, s_start, next_start - 0.05))
        return aligned_all

    if not ordered_whisper:
        return whisper_words

    flat_guide: list[tuple[str, bool, bool]] = []
    for stanza in stanzas:
        words = stanza["words"]
        for i, w in enumerate(words):
            flat_guide.append((w, i == 0, i == len(words) - 1))

    g_norm = [_normalize_word_token(g[0]) for g in flat_guide]
    w_norm = [_normalize_word_token(str(w.get("lyric", ""))) for w in ordered_whisper]
    matcher = SequenceMatcher(None, g_norm, w_norm, autojunk=False)
    matched_count = sum(b.size for b in matcher.get_matching_blocks())
    overlap_ratio = matched_count / float(max(1, min(len(g_norm), len(w_norm))))
    if overlap_ratio < 0.22:
        return whisper_words

    first_t = float(ordered_whisper[0].get("time", 0.0))
    last_t = float(ordered_whisper[-1].get("time", first_t)) + float(ordered_whisper[-1].get("duration_sec", 0.35))
    return _align_token_sequence(flat_guide, ordered_whisper, first_t, last_t)


def _prepare_whisper_audio_16k(
    audio_path: str,
    y_stem: np.ndarray | None = None,
    sr: int = 44100,
) -> np.ndarray:
    """
    Loads or resamples vocal audio to 16 kHz mono float32 ndarray so Faster-Whisper
    never invokes PyAV `av.open(..., metadata_errors=...)` (incompatible with PyAV 19+).
    """
    import librosa

    if y_stem is not None and len(y_stem) > 0:
        mono = np.asarray(y_stem, dtype=np.float32)
        if mono.ndim > 1:
            mono = np.mean(mono, axis=0, dtype=np.float32)
        if sr != 16000:
            mono = librosa.resample(mono, orig_sr=int(sr), target_sr=16000)
        return np.ascontiguousarray(mono, dtype=np.float32)

    audio_16k, _ = librosa.load(audio_path, sr=16000, mono=True)
    return np.ascontiguousarray(audio_16k, dtype=np.float32)


def transcribe_vocals_with_whisper(
    audio_path: str,
    y_stem: np.ndarray | None = None,
    sr: int = 44100,
    guide_lyrics: str | None = None,
) -> list[dict[str, Any]] | None:
    """
    Runs Faster-Whisper word-level timestamp alignment on an isolated vocal stem,
    optionally guided by reference `.lrc`/`.txt` lyrics, and extends sustained vowel durations.
    """
    if (y_stem is None or len(y_stem) == 0) and (not audio_path or not os.path.exists(audio_path)):
        return None

    try:
        model = _get_whisper_model()
        audio_16k = _prepare_whisper_audio_16k(audio_path, y_stem=y_stem, sr=sr)
        prompt_text, _ = parse_guide_lyrics(guide_lyrics)
        transcribe_kwargs: dict[str, Any] = {
            "word_timestamps": True,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 300},
        }
        if prompt_text:
            transcribe_kwargs["initial_prompt"] = prompt_text

        segments, info = model.transcribe(audio_16k, **transcribe_kwargs)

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

        if guide_lyrics and guide_lyrics.strip():
            words_out = align_whisper_with_guide_lyrics(words_out, guide_lyrics)
        if y_stem is not None:
            words_out = extend_sustained_vocal_durations(words_out, y_stem, sr=sr)

        logger.info("Whisper vocal word alignment finished", word_count=len(words_out), guided=bool(prompt_text))
        return words_out
    except Exception as exc:
        logger.warn("Whisper vocal transcription failed, using DSP fallback", error=str(exc))
        return None
