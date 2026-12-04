from bisect import bisect_left, bisect_right
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import pretty_midi
import structlog

logger = structlog.get_logger()

# Clone Hero / Rock Band MIDI note standard mappings
NOTE_MAPPINGS = {
    "PART GUITAR": {
        "EXPERT": {"G": 96, "R": 97, "Y": 98, "B": 99, "O": 100},
        "HARD": {"G": 84, "R": 85, "Y": 86, "B": 87, "O": 88},
        "MEDIUM": {"G": 72, "R": 73, "Y": 74, "B": 75},
        "EASY": {"G": 60, "R": 61, "Y": 62},
    },
    "PART BASS": {
        "EXPERT": {"G": 96, "R": 97, "Y": 98, "B": 99, "O": 100},
        "HARD": {"G": 84, "R": 85, "Y": 86, "B": 87, "O": 88},
        "MEDIUM": {"G": 72, "R": 73, "Y": 74, "B": 75},
        "EASY": {"G": 60, "R": 61, "Y": 62},
    },
    "PART DRUMS": {
        "EXPERT": {"KICK": 96, "SNARE": 97, "HIHAT": 98, "TOM1": 99, "CYMBAL": 100}
    },
    "PART VOCALS": {
        "EXPERT": {"G": 96, "R": 97, "Y": 98, "B": 99, "O": 100},
        "HARD": {"G": 84, "R": 85, "Y": 86, "B": 87, "O": 88},
        "MEDIUM": {"G": 72, "R": 73, "Y": 74, "B": 75},
        "EASY": {"G": 60, "R": 61, "Y": 62},
    },
}

DIFFICULTY_PROFILES = {
    "easy": {
        "max_lane": 2,
        "min_gap_mult": 4.0,
        "rel_gate_add": 0.28,
        "allow_bursts": False,
        "burst_bias": 1.0,
        "allow_chords": False,
        "max_chord_size": 1,
        "allow_hopo": False,
        "allow_tap": False,
        "allow_open": False,
        "allow_phrases": False,
        "strength_floor": 0.32,
    },
    "medium": {
        "max_lane": 3,
        "min_gap_mult": 2.0,
        "rel_gate_add": 0.18,
        "allow_bursts": False,
        "burst_bias": 1.0,
        "allow_chords": True,
        "max_chord_size": 2,
        "allow_hopo": True,
        "allow_tap": False,
        "allow_open": False,
        "allow_phrases": False,
        "strength_floor": 0.22,
    },
    "hard": {
        "max_lane": 4,
        "min_gap_mult": 1.0,
        "genre_gap_floor": 2.0,
        "rel_gate_add": 0.09,
        "allow_bursts": True,
        "burst_bias": 0.14,
        "allow_chords": True,
        "max_chord_size": 2,
        "allow_hopo": True,
        "allow_tap": False,
        "allow_open": True,
        "allow_phrases": True,
        "strength_floor": 0.15,
    },
    "expert": {
        "max_lane": 4,
        "min_gap_mult": 1.0,
        "genre_gap_floor": 1.0,
        "rel_gate_add": 0.0,
        "allow_bursts": True,
        "burst_bias": 0.0,
        "allow_chords": True,
        "max_chord_size": 3,
        "allow_hopo": True,
        "allow_tap": True,
        "allow_open": True,
        "allow_phrases": True,
        "strength_floor": 0.08,
    },
}

GENRE_PROFILES: Dict[str, Dict[str, Any]] = {
    "pop": {
        "key": "pop",
        "label": "Pop / Electrónica / Synth",
        "bp_onset_bias": 0.10,
        "bp_frame_bias": 0.08,
        "bp_min_note_ms": 95.0,
        "chord_cluster_sec": 0.080,
        "min_gap_mult_scale": 2.0,
        "burst_strength_floor": 0.78,
        "rms_rel_gate": 0.48,
        "strength_floor_bias": 0.18,
        "max_chord_cap": 2,
        "allow_dense_chords": False,
        "allow_tap": True,
    },
    "ballad": {
        "key": "ballad",
        "label": "Balada / Acústica / R&B",
        "bp_onset_bias": 0.13,
        "bp_frame_bias": 0.10,
        "bp_min_note_ms": 120.0,
        "chord_cluster_sec": 0.095,
        "min_gap_mult_scale": 2.5,
        "burst_strength_floor": 0.85,
        "rms_rel_gate": 0.52,
        "strength_floor_bias": 0.22,
        "max_chord_cap": 2,
        "allow_dense_chords": False,
        "allow_tap": False,
    },
    "rock": {
        "key": "rock",
        "label": "Rock / Indie / Punk",
        "bp_onset_bias": 0.03,
        "bp_frame_bias": 0.02,
        "bp_min_note_ms": 75.0,
        "chord_cluster_sec": 0.045,
        "min_gap_mult_scale": 1.5,
        "burst_strength_floor": 0.62,
        "rms_rel_gate": 0.34,
        "strength_floor_bias": 0.08,
        "max_chord_cap": 3,
        "allow_dense_chords": True,
        "allow_tap": True,
    },
    "metal": {
        "key": "metal",
        "label": "Metal / Shred / Prog",
        "bp_onset_bias": -0.04,
        "bp_frame_bias": -0.03,
        "bp_min_note_ms": 60.0,
        "chord_cluster_sec": 0.030,
        "min_gap_mult_scale": 1.0,
        "burst_strength_floor": 0.45,
        "rms_rel_gate": 0.20,
        "strength_floor_bias": 0.0,
        "max_chord_cap": 3,
        "allow_dense_chords": True,
        "allow_tap": True,
    },
    "funk": {
        "key": "funk",
        "label": "Funk / Hip-Hop / Urbano",
        "bp_onset_bias": 0.07,
        "bp_frame_bias": 0.05,
        "bp_min_note_ms": 80.0,
        "chord_cluster_sec": 0.060,
        "min_gap_mult_scale": 1.5,
        "burst_strength_floor": 0.68,
        "rms_rel_gate": 0.42,
        "strength_floor_bias": 0.12,
        "max_chord_cap": 2,
        "allow_dense_chords": False,
        "allow_tap": True,
    },
    "duranguense": {
        "key": "duranguense",
        "label": "Duranguense / Regional / Banda",
        "bp_onset_bias": 0.04,
        "bp_frame_bias": 0.03,
        "bp_min_note_ms": 65.0,
        "chord_cluster_sec": 0.040,
        "min_gap_mult_scale": 1.2,
        "burst_strength_floor": 0.58,
        "rms_rel_gate": 0.38,
        "strength_floor_bias": 0.08,
        "max_chord_cap": 2,
        "allow_dense_chords": False,
        "allow_tap": True,
    },
    "merengue": {
        "key": "merengue",
        "label": "Merengue / Mambo",
        "bp_onset_bias": 0.06,
        "bp_frame_bias": 0.05,
        "bp_min_note_ms": 65.0,
        "chord_cluster_sec": 0.045,
        "min_gap_mult_scale": 1.25,
        "burst_strength_floor": 0.62,
        "rms_rel_gate": 0.45,
        "strength_floor_bias": 0.13,
        "max_chord_cap": 2,
        "allow_dense_chords": False,
        "allow_tap": True,
    },
    "bachata": {
        "key": "bachata",
        "label": "Bachata / Bolero",
        "bp_onset_bias": 0.05,
        "bp_frame_bias": 0.04,
        "bp_min_note_ms": 80.0,
        "chord_cluster_sec": 0.055,
        "min_gap_mult_scale": 1.65,
        "burst_strength_floor": 0.70,
        "rms_rel_gate": 0.42,
        "strength_floor_bias": 0.12,
        "max_chord_cap": 2,
        "allow_dense_chords": False,
        "allow_tap": True,
    },
    "cumbia": {
        "key": "cumbia",
        "label": "Cumbia / Tropical / Vallenato",
        "bp_onset_bias": 0.07,
        "bp_frame_bias": 0.05,
        "bp_min_note_ms": 80.0,
        "chord_cluster_sec": 0.060,
        "min_gap_mult_scale": 1.5,
        "burst_strength_floor": 0.66,
        "rms_rel_gate": 0.44,
        "strength_floor_bias": 0.14,
        "max_chord_cap": 2,
        "allow_dense_chords": False,
        "allow_tap": True,
    },
    "salsa": {
        "key": "salsa",
        "label": "Salsa / Timba / Son",
        "bp_onset_bias": 0.04,
        "bp_frame_bias": 0.03,
        "bp_min_note_ms": 70.0,
        "chord_cluster_sec": 0.050,
        "min_gap_mult_scale": 1.35,
        "burst_strength_floor": 0.60,
        "rms_rel_gate": 0.40,
        "strength_floor_bias": 0.10,
        "max_chord_cap": 3,
        "allow_dense_chords": False,
        "allow_tap": True,
    },
    "jazz": {
        "key": "jazz",
        "label": "Jazz / Blues / Fusión",
        "bp_onset_bias": 0.02,
        "bp_frame_bias": 0.01,
        "bp_min_note_ms": 65.0,
        "chord_cluster_sec": 0.050,
        "min_gap_mult_scale": 1.3,
        "burst_strength_floor": 0.56,
        "rms_rel_gate": 0.32,
        "strength_floor_bias": 0.06,
        "max_chord_cap": 3,
        "allow_dense_chords": True,
        "allow_tap": True,
    },
    "orchestral": {
        "key": "orchestral",
        "label": "Clásica / Soundtrack / Orquestal",
        "bp_onset_bias": 0.09,
        "bp_frame_bias": 0.07,
        "bp_min_note_ms": 105.0,
        "chord_cluster_sec": 0.085,
        "min_gap_mult_scale": 1.9,
        "burst_strength_floor": 0.74,
        "rms_rel_gate": 0.44,
        "strength_floor_bias": 0.16,
        "max_chord_cap": 3,
        "allow_dense_chords": False,
        "allow_tap": False,
    },
}

_GENRE_ALIASES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("metal", "shred", "prog", "thrash", "djent", "hardcore", "heavy"), "metal"),
    (("duranguense", "pasito", "regional", "banda", "norteno", "norteño", "sierreno", "sierreño", "corrido", "mariachi", "ranchera", "grupero", "tejano", "quebradita"), "duranguense"),
    (("merengue", "mambo", "pambiche"), "merengue"),
    (("bachata", "bolero", "trova", "requinto"), "bachata"),
    (("cumbia", "tropical", "vallenato", "chicha", "sonidero", "tex-mex"), "cumbia"),
    (("salsa", "timba", "son cubano", "montuno", "guaguanco", "guaguancó", "boogaloo", "latin jazz"), "salsa"),
    (("jazz", "blues", "fusion", "fusión", "swing", "bossa", "bebop"), "jazz"),
    (("orchestral", "orquestal", "classical", "clasica", "clásica", "soundtrack", "cinematic", "symphonic", "sinfonica", "sinfónica", "bso"), "orchestral"),
    (("ballad", "balada", "acoustic", "acustica", "acústica", "r&b", "rnb", "soul", "folk", "lofi"), "ballad"),
    (("pop", "synth", "electronic", "electrónica", "electronica", "edm", "dance", "disco", "electro"), "pop"),
    (("funk", "hiphop", "hip-hop", "hip hop", "rap", "urbano", "reggaeton", "reggaetón", "dembow", "trap", "latin", "latino", "groove"), "funk"),
    (("rock", "indie", "punk", "alt", "alternative", "grunge"), "rock"),
)


class AudioProcessor:
    def __init__(self, sample_rate: int = 44100):
        self.sr = sample_rate

    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """Loads audio file safely using librosa."""
        logger.info("Loading audio file", path=file_path)
        y, sr = librosa.load(file_path, sr=self.sr)
        return y, sr

    def analyze_tempo(self, y: np.ndarray) -> Dict[str, Any]:
        """Detects base BPM and beat alignments using librosa beat tracking."""
        logger.info("Analyzing tempo and beats")
        if len(y) == 0:
            return {"bpm": 120.0, "beat_times": [], "beat_frames": []}

        onset_env = librosa.onset.onset_strength(y=y, sr=self.sr)
        tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=self.sr)
        beat_times = librosa.frames_to_time(beats, sr=self.sr)
        bpm_val = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
        if not np.isfinite(bpm_val) or bpm_val <= 0:
            bpm_val = 120.0

        logger.info("Tempo detection completed", bpm=bpm_val, beat_count=len(beat_times))
        return {
            "bpm": bpm_val,
            "beat_times": beat_times.tolist(),
            "beat_frames": beats.tolist(),
        }

    def _apply_sos_filter(self, sos: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Applies zero-phase SOS filtering when buffer length allows, falling back to sosfilt."""
        from scipy.signal import sosfilt, sosfiltfilt

        if len(y) > 27:
            return sosfiltfilt(sos, y)
        return sosfilt(sos, y)

    def _detect_band_onsets(
        self,
        y_band: np.ndarray,
        rms: np.ndarray | None,
        rms_threshold: float,
        sens_factor: float,
        wait_base: int,
        pre_max_base: int,
        pre_avg_base: int,
        delta_base: float,
    ) -> List[Dict[str, Any]]:
        """Extracts backtracked onset timestamps, per-band adaptive RMS, and strength."""
        if len(y_band) == 0:
            return []

        band_rms = librosa.feature.rms(y=y_band, frame_length=2048, hop_length=512)[0]
        if len(band_rms) == 0:
            return []
        noise_floor = float(np.percentile(band_rms, 15))
        adaptive_thresh = max(rms_threshold * 0.6, noise_floor * 1.65)

        env = librosa.onset.onset_strength(y=y_band, sr=self.sr)
        max_env = float(np.max(env)) if len(env) > 0 else 0.0
        if max_env <= 0:
            return []

        peaks = librosa.onset.onset_detect(
            onset_envelope=env,
            sr=self.sr,
            backtrack=True,
            wait=max(1, int(wait_base * sens_factor)),
            pre_max=max(1, int(pre_max_base * sens_factor)),
            post_max=max(1, int(pre_max_base * sens_factor)),
            pre_avg=max(1, int(pre_avg_base * sens_factor)),
            post_avg=max(1, int(pre_avg_base * sens_factor)),
            delta=max(0.02, delta_base * sens_factor),
        )

        results: List[Dict[str, Any]] = []
        for p in peaks:
            if p >= len(band_rms):
                continue
            local_rms = float(np.max(band_rms[p : min(len(band_rms), p + 3)]))
            if local_rms <= adaptive_thresh:
                continue
            strength = float(min(1.0, max(0.0, np.max(env[p : min(len(env), p + 3)]) / max_env)))
            tail_end = min(len(band_rms), p + 10)
            tail_rms = float(np.mean(band_rms[p + 1 : tail_end])) if p + 1 < tail_end else 0.0
            sustain_ratio = float(tail_rms / max(local_rms, 1e-6))
            results.append(
                {
                    "time": float(librosa.frames_to_time(p, sr=self.sr)),
                    "pitch": 0.0,
                    "strength": strength,
                    "rms": local_rms,
                    "sustain_ratio": sustain_ratio,
                    "chord_density": 1,
                }
            )
        return results

    def _suppress_cross_bleed(
        self,
        dominant_hits: List[Dict[str, Any]],
        bleed_candidates: List[Dict[str, Any]],
        window_sec: float = 0.022,
        dom_ratio: float = 0.9,
    ) -> List[Dict[str, Any]]:
        """Filters simultaneous phantom hits on bleed-prone bands (e.g. snare rattle triggering tom)."""
        if not dominant_hits or not bleed_candidates:
            return bleed_candidates
        dom_times = np.array([h["time"] for h in dominant_hits], dtype=np.float64)
        filtered: List[Dict[str, Any]] = []
        for cand in bleed_candidates:
            idx = bisect_left(dom_times, cand["time"] - window_sec)
            suppressed = False
            while idx < len(dom_times) and dom_times[idx] <= cand["time"] + window_sec:
                if dominant_hits[idx]["rms"] >= cand["rms"] * dom_ratio:
                    suppressed = True
                    break
                idx += 1
            if not suppressed:
                filtered.append(cand)
        return filtered

    def detect_notes_and_onsets(
        self, y: np.ndarray, instrument: str = "guitar", options: dict | None = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Detects note onsets using per-band adaptive DSP + cross-bleed suppression for drums,
        HPSS + backtracked SuperFlux/YIN/Chroma DSP for melodic tracks, or precomputed Basic Pitch neural events.
        """
        logger.info("Detecting onsets/transients with advanced DSP", instrument=instrument)
        from scipy.signal import butter

        options = options or {}
        if len(y) == 0:
            return {}

        neural_events = options.get("neural_events")
        if instrument in ("guitar", "bass") and isinstance(neural_events, list) and len(neural_events) > 0:
            logger.info("Using precomputed Basic Pitch neural events", instrument=instrument, count=len(neural_events))
            return {"default": neural_events}

        sensitivity = float(options.get("sensitivity", 55.0))
        sensitivity = max(10.0, min(100.0, sensitivity))
        # sensitivity 50 -> 1.0, 100 -> 0.5 (more notes), 10 -> 1.4 (fewer notes)
        sens_factor = max(0.45, 1.0 - ((sensitivity - 50.0) / 100.0))

        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        noise_floor = float(np.percentile(rms, 15)) if len(rms) > 0 else 0.0
        rms_threshold = max(0.008, 0.02 * sens_factor, noise_floor * 1.5)

        onsets_dict: Dict[str, List[Dict[str, Any]]] = {}

        if instrument == "drums":
            # 1. KICK (< 150 Hz) -> Lane 0
            sos_kick = butter(4, 150, "low", fs=self.sr, output="sos")
            y_kick = self._apply_sos_filter(sos_kick, y)
            onsets_dict["kick"] = self._detect_band_onsets(
                y_kick, rms, rms_threshold * 0.9, sens_factor, 10, 3, 8, 0.18
            )

            # 2. SNARE (200 - 1100 Hz) -> Lane 1
            sos_snare = butter(4, [200, 1100], "bandpass", fs=self.sr, output="sos")
            y_snare = self._apply_sos_filter(sos_snare, y)
            snare_hits = self._detect_band_onsets(
                y_snare, rms, rms_threshold * 0.9, sens_factor, 10, 3, 8, 0.18
            )
            onsets_dict["snare"] = snare_hits

            # 3. TOMS (1100 - 4500 Hz) -> Lane 3 (with snare wire bleed suppression)
            sos_tom = butter(4, [1100, 4500], "bandpass", fs=self.sr, output="sos")
            y_tom = self._apply_sos_filter(sos_tom, y)
            raw_toms = self._detect_band_onsets(
                y_tom, rms, rms_threshold, sens_factor, 10, 3, 8, 0.22
            )
            onsets_dict["tom"] = self._suppress_cross_bleed(snare_hits, raw_toms, window_sec=0.022, dom_ratio=0.85)

            # 4. HI-HAT vs CRASH (> 5000 Hz) -> Lane 2 (Hi-Hat) / Lane 4 (Crash)
            sos_cym = butter(4, 5000, "high", fs=self.sr, output="sos")
            y_cym = self._apply_sos_filter(sos_cym, y)
            cymbal_hits = self._detect_band_onsets(
                y_cym, rms, rms_threshold * 0.75, sens_factor, 7, 2, 6, 0.14
            )
            hihats: List[Dict[str, Any]] = []
            crashes: List[Dict[str, Any]] = []
            for hit in cymbal_hits:
                if hit["strength"] >= 0.70 and hit["sustain_ratio"] >= 0.50:
                    crashes.append(hit)
                else:
                    hihats.append(hit)
            onsets_dict["hihat"] = hihats
            onsets_dict["crash"] = crashes

        elif instrument in ["bass", "guitar", "vocals"]:
            # Harmonic-Percussive Separation isolates clean attacks vs pitched sustains
            if len(y) >= self.sr // 2:
                try:
                    y_harm, y_perc = librosa.effects.hpss(y, margin=1.5)
                except Exception:
                    y_harm, y_perc = y, y
            else:
                y_harm, y_perc = y, y

            S_perc = librosa.feature.melspectrogram(y=y_perc, sr=self.sr, n_mels=128, fmax=8000)
            S_db = librosa.power_to_db(S_perc, ref=np.max)
            onset_env = librosa.onset.onset_strength(S=S_db, sr=self.sr, max_size=3)
            max_env = float(np.max(onset_env)) if len(onset_env) > 0 else 0.0
            if max_env <= 0:
                return {"default": []}

            peaks = librosa.onset.onset_detect(
                onset_envelope=onset_env,
                sr=self.sr,
                backtrack=True,
                wait=max(1, int(8 * sens_factor)),
                pre_max=max(1, int(3 * sens_factor)),
                post_max=max(1, int(3 * sens_factor)),
                pre_avg=max(1, int(5 * sens_factor)),
                post_avg=max(1, int(5 * sens_factor)),
                delta=max(0.03, 0.08 * sens_factor),
            )

            rms_harm = librosa.feature.rms(y=y_harm, frame_length=2048, hop_length=512)[0]
            centroids = librosa.feature.spectral_centroid(y=y_harm, sr=self.sr)[0]

            # Chromagram for harmonic pitch class & chord spread
            chroma = None
            try:
                chroma = librosa.feature.chroma_cqt(y=y_harm, sr=self.sr)
            except Exception:
                try:
                    chroma = librosa.feature.chroma_stft(y=y_harm, sr=self.sr)
                except Exception:
                    chroma = None

            # Fundamental frequency contour (YIN) for monophonic instruments (bass, vocals)
            f0_series = None
            if instrument in ["bass", "vocals"] and len(y_harm) >= 2048:
                fmin = 35.0 if instrument == "bass" else 80.0
                fmax = 420.0 if instrument == "bass" else 1100.0
                try:
                    f0_series = librosa.yin(y_harm, fmin=fmin, fmax=fmax, sr=self.sr, frame_length=2048, hop_length=512)
                except Exception:
                    f0_series = None

            onsets_with_pitch: List[Dict[str, Any]] = []
            for peak in peaks:
                if peak >= len(rms):
                    continue
                local_rms = float(np.max(rms[peak : min(len(rms), peak + 3)]))
                if local_rms <= rms_threshold:
                    continue

                peak_idx = min(len(centroids) - 1, max(0, int(peak + 1)))
                centroid_hz = float(centroids[peak_idx])
                pitch_hz = centroid_hz

                if f0_series is not None and peak_idx < len(f0_series):
                    f0_val = float(f0_series[peak_idx])
                    if np.isfinite(f0_val) and f0_val > 0:
                        pitch_hz = f0_val

                chroma_class = 0
                chord_density = 1
                if chroma is not None and peak_idx < chroma.shape[1]:
                    col = chroma[:, peak_idx]
                    chroma_class = int(np.argmax(col))
                    active_bins = int(np.sum(col >= 0.65))
                    chord_density = max(1, min(3, active_bins))

                strength = float(min(1.0, max(0.0, np.max(onset_env[peak : min(len(onset_env), peak + 3)]) / max_env)))
                tail_end = min(len(rms_harm), peak + 10)
                harm_peak = float(rms_harm[min(len(rms_harm) - 1, peak + 1)]) if len(rms_harm) > 0 else local_rms
                tail_rms = float(np.mean(rms_harm[peak + 1 : tail_end])) if peak + 1 < tail_end else 0.0
                sustain_ratio = float(tail_rms / max(harm_peak, 1e-6))

                onsets_with_pitch.append(
                    {
                        "time": float(librosa.frames_to_time(peak, sr=self.sr)),
                        "pitch": pitch_hz,
                        "centroid": centroid_hz,
                        "chroma_class": chroma_class,
                        "chord_density": chord_density,
                        "strength": strength,
                        "rms": local_rms,
                        "sustain_ratio": sustain_ratio,
                    }
                )

            onsets_dict["default"] = onsets_with_pitch

        return onsets_dict

    def quantize_time(
        self, time_secs: float, bpm: float, snap_fraction: float = 0.0625, ppq: int = 480
    ) -> float:
        """Cuantiza un timestamp en segundos al tick más cercano de la rejilla."""
        if time_secs < 0 or bpm <= 0:
            return 0.0
        beats = (time_secs * bpm) / 60.0
        ticks = beats * ppq
        snap_ticks = (snap_fraction * 4) * ppq
        if snap_ticks <= 0:
            return time_secs
        quantized_tick = round(ticks / snap_ticks) * snap_ticks
        quantized_beats = quantized_tick / ppq
        return float((quantized_beats * 60.0) / bpm)

    def generate_midi_chart(
        self,
        tempo_data: Dict[str, Any],
        track_onsets: Dict[str, Dict[str, List[Any]]],
        output_path: str,
        snap_fraction: float = 0.0625,
        options: dict | None = None,
    ):
        """Genera un archivo MIDI multipista cuantizado."""
        logger.info("Generating quantized MIDI chart with DSP mappings", output_path=output_path)
        options = options or {}
        bpm = float(options.get("bpm")) if options.get("bpm") else tempo_data["bpm"]
        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)

        for track_name, onset_cats in track_onsets.items():
            if track_name not in NOTE_MAPPINGS:
                continue

            instrument = pretty_midi.Instrument(program=0, name=track_name)
            mappings = NOTE_MAPPINGS[track_name].get("EXPERT", {})

            if track_name == "PART DRUMS":
                category_to_pitch = {
                    "kick": mappings.get("KICK", 96),
                    "snare": mappings.get("SNARE", 97),
                    "hihat": mappings.get("HIHAT", 98),
                    "tom": mappings.get("TOM1", 99),
                    "crash": mappings.get("CYMBAL", 100),
                    "default": mappings.get("CYMBAL", 100),
                }
            else:
                category_to_pitch = {"default": mappings.get("G", 96)}

            for cat, onsets in onset_cats.items():
                pitch = category_to_pitch.get(cat, mappings.get("G", 96))
                for onset in onsets:
                    t_start_raw = onset["time"] if isinstance(onset, dict) else onset
                    t_start = self.quantize_time(t_start_raw, bpm, snap_fraction)
                    t_end = t_start + 0.12
                    if track_name != "PART DRUMS":
                        colors = list(mappings.values())
                        pitch = colors[int(t_start * 10) % len(colors)]
                    instrument.notes.append(pretty_midi.Note(velocity=100, pitch=pitch, start=t_start, end=t_end))
                    if track_name == "PART DRUMS" and cat == "tom":
                        # Pro Drums Rock Band MIDI marker 111 marks Blue pad (99) as a Tom instead of Cymbal
                        instrument.notes.append(pretty_midi.Note(velocity=100, pitch=111, start=t_start, end=t_end))

            pm.instruments.append(instrument)

        pm.write(output_path)
        logger.info("MIDI chart successfully created and quantized", output_path=output_path)

    def _calibrate_confidence(self, strength: float, rms_val: float) -> float:
        """Produces calibrated confidence in [0.30, 0.99] so weak background events can be filtered."""
        raw = 0.35 + 0.50 * min(1.0, max(0.0, strength)) + 0.14 * min(1.0, max(0.0, rms_val * 4.0))
        return round(float(min(0.99, max(0.30, raw))), 2)

    def resolve_genre_profile(
        self,
        genre: str | None,
        y_stem: np.ndarray | None = None,
        onset_times: list[float] | None = None,
    ) -> Dict[str, Any]:
        """
        Maps user-selected genre (or 'auto') to calibrated rhythmic/neural thresholds.
        In 'auto' mode, classifies stem energy & transient density into metal/rock/pop/ballad.
        """
        raw_genre = (genre or "").strip().lower()
        if raw_genre and raw_genre != "auto":
            for keywords, key in _GENRE_ALIASES:
                if any(kw in raw_genre for kw in keywords):
                    return {**GENRE_PROFILES[key], "auto_detected": False}

        peaks_per_sec: float | None = None
        if y_stem is not None and len(y_stem) > self.sr // 2:
            duration_sec = max(0.5, len(y_stem) / float(self.sr))
            onset_env = librosa.onset.onset_strength(y=y_stem, sr=self.sr, hop_length=512)
            max_env = float(np.max(onset_env)) if len(onset_env) > 0 else 0.0
            if max_env > 0:
                norm_env = onset_env / max_env
                peaks = librosa.util.peak_pick(
                    norm_env,
                    pre_max=3,
                    post_max=3,
                    pre_avg=6,
                    post_avg=6,
                    delta=0.14,
                    wait=4,
                )
                peaks_per_sec = len(peaks) / duration_sec
        elif onset_times and len(onset_times) >= 2:
            span = max(0.5, float(onset_times[-1]) - float(onset_times[0]))
            peaks_per_sec = len(onset_times) / span

        if peaks_per_sec is None:
            return {**GENRE_PROFILES["rock"], "auto_detected": True}

        if peaks_per_sec >= 4.8:
            chosen = "metal"
        elif peaks_per_sec >= 2.9:
            chosen = "rock"
        elif peaks_per_sec >= 1.6:
            chosen = "pop"
        else:
            chosen = "ballad"

        logger.info(
            "Auto-detected rhythmic genre profile",
            chosen_genre=chosen,
            peaks_per_sec=round(peaks_per_sec, 2),
        )
        return {**GENRE_PROFILES[chosen], "auto_detected": True}

    def _seconds_to_tick_with_map(
        self,
        audio_sec: float,
        audio_offset: float,
        bpms: list[dict[str, Any]] | None,
        ticks_per_beat: int,
        fallback_bpm: float,
    ) -> float:
        """Converts audio seconds (shifted by chart offset) to exact tick using variable BPM map."""
        target_seconds = max(0.0, float(audio_sec) + float(audio_offset))
        if target_seconds <= 0.0:
            return 0.0

        normalized = sorted(
            [
                {
                    "tick": max(0, int(b.get("tick", 0))),
                    "bpm": float(b.get("bpm", fallback_bpm)) if float(b.get("bpm", 0)) > 0 else fallback_bpm,
                }
                for b in (bpms or [])
            ],
            key=lambda b: b["tick"],
        )
        if not normalized or normalized[0]["tick"] > 0:
            normalized.insert(0, {"tick": 0, "bpm": fallback_bpm})

        curr_secs = 0.0
        curr_tick = 0.0
        curr_bpm = normalized[0]["bpm"]
        for i in range(1, len(normalized)):
            nxt = normalized[i]
            delta_ticks = nxt["tick"] - curr_tick
            seg_secs = delta_ticks * (60.0 / (curr_bpm * ticks_per_beat))
            if curr_secs + seg_secs >= target_seconds:
                break
            curr_secs += seg_secs
            curr_tick = float(nxt["tick"])
            curr_bpm = nxt["bpm"]

        remaining = target_seconds - curr_secs
        if remaining > 0.0:
            curr_tick += remaining / (60.0 / (curr_bpm * ticks_per_beat))
        return curr_tick

    def _get_measure_beat_info(
        self,
        tick: int,
        ticks_per_beat: int,
        time_signatures: list[dict[str, Any]] | None,
    ) -> tuple[float, float]:
        """Returns `(beat_in_measure, beats_per_measure)` respecting active time signature."""
        normalized_ts = sorted(
            [
                {
                    "tick": max(0, int(t.get("tick", 0))),
                    "numerator": max(1, int(t.get("numerator", 4))),
                    "denominator": max(2, int(t.get("denominator", 4))),
                }
                for t in (time_signatures or [])
            ],
            key=lambda t: t["tick"],
        )
        if not normalized_ts or normalized_ts[0]["tick"] > 0:
            normalized_ts.insert(0, {"tick": 0, "numerator": 4, "denominator": 4})

        active = normalized_ts[0]
        for seg in normalized_ts[1:]:
            if tick >= seg["tick"]:
                active = seg
            else:
                break

        beat_ticks = max(1.0, ticks_per_beat * (4.0 / active["denominator"]))
        beats_in_measure = float(active["numerator"])
        measure_beat = ((tick - active["tick"]) / beat_ticks) % beats_in_measure
        return measure_beat, beats_in_measure

    def _adaptive_snap_tick(
        self, raw_tick: float, ticks_per_beat: int, quantization: int = 16
    ) -> tuple[int, int]:
        """Snaps `raw_tick` to standard grid or triplet grid when quantization/fit calls for triplets."""
        quant = max(4, int(quantization or 16))
        binary_step = max(1, int(round(ticks_per_beat / 4)))
        triplet_step = max(1, int(round(ticks_per_beat / 3)))
        if quant in (12, 24, 48):
            step = max(1, int(round(ticks_per_beat / (quant / 4.0))))
            return max(0, int(round(raw_tick / step)) * step), step

        bin_snapped = int(round(raw_tick / binary_step)) * binary_step
        tri_snapped = int(round(raw_tick / triplet_step)) * triplet_step
        bin_err = abs(raw_tick - bin_snapped)
        tri_err = abs(raw_tick - tri_snapped)
        if bin_err > (binary_step * 0.34) and (tri_err * 1.45) < bin_err:
            return max(0, tri_snapped), triplet_step
        return max(0, bin_snapped), binary_step

    def _assign_melodic_lane(
        self,
        pitch_hz: float,
        prev_pitch_hz: float | None,
        prev_lane: int,
        chroma_class: int,
        max_lane: int,
        target_instrument: str,
        midi_pitch: int | None = None,
        prev_midi_pitch: int | None = None,
        riff_lane_memory: dict[int, int] | None = None,
    ) -> int:
        """Maps MIDI pitch / contour across lanes [0..max_lane] with riff consistency."""
        if target_instrument == "vocals":
            return 0

        # Exact semitone contour + pitch-class memory when Basic Pitch MIDI pitch is known
        if midi_pitch is not None and midi_pitch > 0:
            if prev_midi_pitch is not None and prev_midi_pitch > 0:
                semitone_diff = midi_pitch - prev_midi_pitch
                if semitone_diff == 0:
                    return prev_lane
                if riff_lane_memory is not None and midi_pitch in riff_lane_memory and abs(semitone_diff) <= 7:
                    return min(max_lane, max(0, riff_lane_memory[midi_pitch]))
                if semitone_diff > 0:
                    step = 2 if semitone_diff >= 5 else 1
                    return min(max_lane, prev_lane + step)
                step = 2 if semitone_diff <= -5 else 1
                return max(0, prev_lane - step)

            # Initial lane from MIDI note range
            low_midi = 36 if target_instrument == "bass" else 48
            high_midi = 60 if target_instrument == "bass" else 84
            norm = (midi_pitch - low_midi) / max(12.0, float(high_midi - low_midi))
            return int(min(max_lane, max(0, round(norm * max_lane))))

        if prev_pitch_hz is not None and pitch_hz > 0 and prev_pitch_hz > 0:
            ratio = pitch_hz / prev_pitch_hz
            if ratio >= 1.07:
                step = 2 if ratio >= 1.25 else 1
                return min(max_lane, prev_lane + step)
            if ratio <= 0.935:
                step = 2 if ratio <= 0.8 else 1
                return max(0, prev_lane - step)
            return prev_lane

        if chroma_class > 0:
            return int(chroma_class % (max_lane + 1))

        if pitch_hz > 0:
            low_ref = 60.0 if target_instrument == "bass" else 130.0
            high_ref = 350.0 if target_instrument == "bass" else 1600.0
            norm = (np.log2(max(low_ref, pitch_hz)) - np.log2(low_ref)) / max(
                0.5, np.log2(high_ref) - np.log2(low_ref)
            )
            return int(min(max_lane, max(0, round(norm * max_lane))))

        return 0

    def _build_whisper_vocal_notes(
        self,
        whisper_words: list[dict[str, Any]],
        bpm: float,
        bpms: list[dict[str, Any]] | None,
        audio_offset: float,
        quantization: int,
        ticks_per_beat: int,
    ) -> List[Dict[str, Any]]:
        """Aligns Faster-Whisper word timestamps to chart ticks with Clone Hero phrase markers."""
        notes: List[Dict[str, Any]] = []
        last_tick = -1
        for idx, item in enumerate(whisper_words):
            t_secs = float(item.get("time", 0.0))
            dur_secs = float(item.get("duration_sec", 0.2))
            lyric = str(item.get("lyric", "")).strip()
            measured = "vocalPitch" in item
            if not lyric and not measured:
                continue

            raw_tick = self._seconds_to_tick_with_map(t_secs, audio_offset, bpms, ticks_per_beat, bpm)
            raw_end = self._seconds_to_tick_with_map(t_secs + dur_secs, audio_offset, bpms, ticks_per_beat, bpm)
            if measured:
                if raw_end <= 0:
                    continue
                tick = max(last_tick + 1, round(raw_tick))
                duration = max(1, round(raw_end) - tick)
            else:
                tick, snap_step = self._adaptive_snap_tick(raw_tick, ticks_per_beat, quantization)
                if tick <= last_tick:
                    tick = last_tick + max(24, snap_step // 2)
                duration = max(24, min(ticks_per_beat * 8, int(round(raw_end - tick))))
            last_tick = tick

            notes.append(
                {
                    "id": f"ai-voc-{idx}-{tick}",
                    "tick": tick,
                    "lane": 0,
                    "confidence": float(item.get("confidence", 0.85)),
                    "reason": f"Melodía vocal · MIDI {item['vocalPitch']}" if item.get("vocalPitch") is not None else f"Letra · {lyric}",
                    **({"vocalPitch": item["vocalPitch"]} if measured else {}),
                    "duration": duration,
                    "type": "strum",
                    "lyric": lyric,
                    "phraseStart": bool(item.get("phrase_start", False)),
                    "phraseEnd": bool(item.get("phrase_end", False)),
                }
            )
        # Prevent any held sustain tail from overlapping the next vocal word tick
        for idx in range(len(notes) - 1):
            gap = notes[idx + 1]["tick"] - notes[idx]["tick"]
            max_dur = gap if "vocalPitch" in notes[idx] else max(12, gap - 12)
            if notes[idx]["duration"] > max_dur:
                notes[idx]["duration"] = max_dur
        return notes

    def generate_frontend_notes(
        self,
        tempo_data: Dict[str, Any],
        track_onsets: Dict[str, Dict[str, List[Any]]],
        target_instrument: str,
        ticks_per_beat: int = 192,
        options: dict | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Generates AI note suggestions aligned to the frontend grid (supporting tempo maps,
        time signatures, offset, triplet snapping, Basic Pitch MIDI chords, and Whisper lyrics).
        """
        logger.info("Generating advanced AI JSON notes payload", instrument=target_instrument)
        options = options or {}
        bpm = float(options.get("bpm")) if options.get("bpm") else float(tempo_data.get("bpm", 120.0))
        if bpm <= 0:
            bpm = 120.0

        bpms_map = options.get("bpms") if isinstance(options.get("bpms"), list) else None
        ts_map = options.get("time_signatures") if isinstance(options.get("time_signatures"), list) else None
        audio_offset = float(options.get("audio_offset") or 0.0)
        quantization = int(options.get("quantization") or 16)
        ticks_per_beat = int(options.get("ticks_per_beat", ticks_per_beat) or 192)

        if target_instrument == "vocals" and "vocal_events" in options:
            return self._build_whisper_vocal_notes(
                options["vocal_events"], bpm, bpms_map, audio_offset, quantization, ticks_per_beat
            )
        whisper_words = options.get("whisper_words")
        if target_instrument == "vocals" and isinstance(whisper_words, list) and len(whisper_words) > 0:
            vocal_notes = self._build_whisper_vocal_notes(
                whisper_words, bpm, bpms_map, audio_offset, quantization, ticks_per_beat
            )
            if vocal_notes:
                logger.info("Generated Whisper word-aligned vocal notes", count=len(vocal_notes))
                return vocal_notes

        difficulty = str(options.get("difficulty", "expert")).lower()
        profile = DIFFICULTY_PROFILES.get(difficulty, DIFFICULTY_PROFILES["expert"])

        midi_track_map = {
            "guitar": "PART GUITAR",
            "bass": "PART BASS",
            "drums": "PART DRUMS",
            "vocals": "PART VOCALS",
        }
        track_name = midi_track_map.get(target_instrument, "PART GUITAR")
        onset_cats = track_onsets.get(track_name, {"default": []})

        flat_onsets: List[Tuple[Any, str]] = []
        for cat, onsets in onset_cats.items():
            for onset in onsets:
                flat_onsets.append((onset, cat))

        flat_onsets.sort(key=lambda x: x[0]["time"] if isinstance(x[0], dict) else x[0])
        if not flat_onsets:
            return []

        onset_times = [item[0]["time"] if isinstance(item[0], dict) else float(item[0]) for item in flat_onsets]
        genre_profile = options.get("genre_profile")
        if not isinstance(genre_profile, dict):
            genre_profile = self.resolve_genre_profile(options.get("genre"), onset_times=onset_times)

        base_snap_ticks = max(1, round(ticks_per_beat / 4))  # 1/16 note grid (48 ticks @ 192 TPB)
        min_gap_ticks = max(base_snap_ticks, int(round(base_snap_ticks * float(profile["min_gap_mult"]))))
        genre_scale = max(float(genre_profile.get("min_gap_mult_scale", 1.0)), float(profile.get("genre_gap_floor", 1.0)))
        genre_gap_ticks = min(
            ticks_per_beat * 2,
            max(min_gap_ticks, int(round(min_gap_ticks * genre_scale))),
        )
        if profile.get("allow_bursts", False):
            burst_strength_floor = min(
                0.96, float(genre_profile.get("burst_strength_floor", 0.55)) + float(profile.get("burst_bias", 0.0))
            )
        else:
            burst_strength_floor = 999.0
        max_lane = int(profile["max_lane"])

        sensitivity = max(10.0, min(100.0, float(options.get("sensitivity", 60.0))))
        # Lower sensitivity (< 60) strictly raises minimum strength gate
        sens_bias = (60.0 - sensitivity) / 320.0  # -0.125 @ 100% .. +0.156 @ 10%
        strength_floor = max(
            0.05,
            min(
                0.75,
                float(profile["strength_floor"]) + float(genre_profile.get("strength_floor_bias", 0.0)) + sens_bias,
            ),
        )

        # Relative track noise gate: combines genre baseline with difficulty selectivity
        if target_instrument in ("guitar", "bass"):
            strengths = [float(item[0].get("strength", 0.75)) if isinstance(item[0], dict) else 0.75 for item in flat_onsets]
            ref_strength = float(np.percentile(strengths, 80)) if strengths else 0.0
            rel_gate = min(0.85, float(genre_profile.get("rms_rel_gate", 0.25)) + float(profile.get("rel_gate_add", 0.0)))
            strength_floor = max(strength_floor, min(0.70, ref_strength * rel_gate))

        frontend_notes: List[Dict[str, Any]] = []
        occupied_cells: set[Tuple[int, int]] = set()
        open_ticks: set[int] = set()
        last_tick = -9999
        prev_pitch_hz: float | None = None
        prev_midi_pitch: int | None = None
        prev_lane = 1
        last_phrase_end_tick = -9999
        riff_lane_memory: dict[int, int] = {}

        for i, (onset_data, cat) in enumerate(flat_onsets):
            if isinstance(onset_data, dict):
                t_secs = float(onset_data["time"])
                pitch_hz = float(onset_data.get("pitch", 0.0))
                centroid_hz = float(onset_data.get("centroid", pitch_hz))
                chroma_class = int(onset_data.get("chroma_class", 0))
                chord_density = int(onset_data.get("chord_density", 1))
                strength = float(onset_data.get("strength", 0.75))
                rms_val = float(onset_data.get("rms", 0.1))
                sustain_ratio = float(onset_data.get("sustain_ratio", 0.0))
                midi_pitch = int(onset_data["midi_pitch"]) if onset_data.get("midi_pitch") is not None else None
                midi_pitches = onset_data.get("midi_pitches") if isinstance(onset_data.get("midi_pitches"), list) else None
                duration_sec = float(onset_data.get("duration_sec", 0.0))
                source_tag = str(onset_data.get("source", "dsp"))
            else:
                t_secs = float(onset_data)
                pitch_hz = 0.0
                centroid_hz = 0.0
                chroma_class = 0
                chord_density = 1
                strength = 0.75
                rms_val = 0.1
                sustain_ratio = 0.0
                midi_pitch = None
                midi_pitches = None
                duration_sec = 0.0
                source_tag = "dsp"

            if strength < strength_floor:
                continue

            # O(log N) sliding window density (+/- 2.0 seconds)
            left_idx = bisect_left(onset_times, t_secs - 2.0)
            right_idx = bisect_right(onset_times, t_secs + 2.0)
            density_count = right_idx - left_idx
            local_complexity = min(100.0, max(10.0, (density_count / 15.0) * 100.0))

            raw_tick = self._seconds_to_tick_with_map(t_secs, audio_offset, bpms_map, ticks_per_beat, bpm)
            tick, snap_ticks = self._adaptive_snap_tick(raw_tick, ticks_per_beat, quantization)

            delta_ticks_prev = tick - last_tick if last_tick != -9999 else 9999
            if target_instrument != "drums" and delta_ticks_prev != 0:
                if delta_ticks_prev < min_gap_ticks:
                    continue
                if delta_ticks_prev < genre_gap_ticks and strength < burst_strength_floor:
                    continue

            if i < len(onset_times) - 1:
                next_raw_tick = self._seconds_to_tick_with_map(
                    onset_times[i + 1], audio_offset, bpms_map, ticks_per_beat, bpm
                )
                next_snapped, _ = self._adaptive_snap_tick(next_raw_tick, ticks_per_beat, quantization)
                delta_ticks_next = max(0, next_snapped - tick)
            else:
                delta_ticks_next = 9999

            measure_beat, _ = self._get_measure_beat_info(tick, ticks_per_beat, ts_map)
            beat_num = int(tick // max(1, ticks_per_beat))
            confidence = self._calibrate_confidence(strength, rms_val)
            notes_to_add: List[Tuple[int, str, str, int]] = []

            if target_instrument == "drums":
                if cat == "kick":
                    notes_to_add.append((0, "kick_pedal", "Bombo (DSP Baja Frecuencia)", 0))
                elif cat == "snare":
                    notes_to_add.append((1, "strum", "Caja/Tarola (DSP Media Frecuencia)", 0))
                elif cat == "tom" and max_lane >= 3:
                    notes_to_add.append((3, "strum", "Tom (DSP Media-Alta)", 0))
                elif cat == "crash" and max_lane >= 4:
                    notes_to_add.append((4, "cymbal", "Crash Cymbal (Platillo Pro Drums)", 0))
                else:
                    drum_lane = min(max_lane, 2)
                    drum_type = "cymbal" if drum_lane >= 2 else "strum"
                    notes_to_add.append((drum_lane, drum_type, "Hi-Hat / Platillo (Pro Drums)", 0))
            else:
                if delta_ticks_prev == 0:
                    continue

                if delta_ticks_prev > ticks_per_beat * 4:
                    riff_lane_memory.clear()

                lane = self._assign_melodic_lane(
                    pitch_hz,
                    prev_pitch_hz,
                    prev_lane,
                    chroma_class,
                    max_lane,
                    target_instrument,
                    midi_pitch=midi_pitch,
                    prev_midi_pitch=prev_midi_pitch,
                    riff_lane_memory=riff_lane_memory,
                )
                if midi_pitch is not None:
                    riff_lane_memory[midi_pitch] = lane
                    prev_midi_pitch = midi_pitch
                prev_pitch_hz = pitch_hz if pitch_hz > 0 else prev_pitch_hz
                prev_lane = lane

                note_type = "strum"
                duration = 0
                if target_instrument == "vocals":
                    reason = f"Voz / Fraseo ({int(pitch_hz)} Hz)" if pitch_hz > 0 else "Frase vocal detectada"
                elif source_tag == "basic_pitch" and midi_pitch is not None:
                    reason = f"Basic Pitch (MIDI {midi_pitch} · {int(pitch_hz)} Hz)"
                else:
                    reason = f"Rasgueo ({int(pitch_hz)} Hz)" if pitch_hz > 0 else "Rasgueo rítmico"

                # HOPO & Tap (fast passages within 1/16 or 1/8) - guitar/bass only
                if target_instrument != "vocals":
                    if (
                        profile["allow_tap"]
                        and genre_profile.get("allow_tap", True)
                        and delta_ticks_prev <= snap_ticks
                        and local_complexity >= 65
                    ):
                        note_type = "tap"
                        reason = "Tap/Slider (Pasaje rápido)"
                    elif profile["allow_hopo"] and delta_ticks_prev <= snap_ticks * 2 and local_complexity >= 30:
                        note_type = "hopo"
                        reason = "HOPO (Ligado rápido)"

                # Sustain: use exact neural note end time when Basic Pitch provides it, else RMS tail
                if target_instrument != "vocals" and delta_ticks_next >= ticks_per_beat:
                    if source_tag == "basic_pitch" and duration_sec >= 0.35:
                        end_raw = self._seconds_to_tick_with_map(
                            t_secs + duration_sec, audio_offset, bpms_map, ticks_per_beat, bpm
                        )
                        cand_dur = int(round((end_raw - tick) / snap_ticks)) * snap_ticks
                        duration = max(0, min(delta_ticks_next - snap_ticks, cand_dur, ticks_per_beat * 4))
                    elif sustain_ratio >= 0.42 and strength >= 0.35:
                        duration = max(0, min(delta_ticks_next - snap_ticks, ticks_per_beat * 4))
                    if duration > 0 and source_tag != "basic_pitch":
                        reason = "Sustain (Nota sostenida)"
                elif target_instrument == "vocals" and delta_ticks_next >= snap_ticks * 2:
                    duration = min(delta_ticks_next - snap_ticks, ticks_per_beat)

                notes_to_add.append((lane, note_type, reason, duration))

                # Ergonomic harmonic chords without 4 -> 0 wrap-around
                is_neural_chord = bool(midi_pitches and len(midi_pitches) >= 2)
                allow_dense_chords = bool(genre_profile.get("allow_dense_chords", True))
                want_two = is_neural_chord or (
                    allow_dense_chords and (chord_density >= 2 or (measure_beat < 0.25 and local_complexity >= 50))
                )
                effective_chord_cap = min(
                    int(profile.get("max_chord_size", 2)),
                    int(genre_profile.get("max_chord_cap", 3)),
                )
                if (
                    target_instrument != "vocals"
                    and profile["allow_chords"]
                    and note_type == "strum"
                    and want_two
                    and (difficulty != "medium" or measure_beat < 0.25 or strength >= 0.78)
                ):
                    chord_lane = lane + 1 if lane + 1 <= max_lane else max(0, lane - 1)
                    if chord_lane != lane:
                        notes_to_add.append((chord_lane, note_type, "Acorde Armónico (2 notas)", duration))

                    want_three = (midi_pitches and len(midi_pitches) >= 3) or (
                        allow_dense_chords and chord_density >= 3 and measure_beat == 0 and local_complexity >= 75
                    )
                    if effective_chord_cap >= 3 and want_three and max_lane >= 3:
                        chord_lane_3 = lane + 2 if lane + 2 <= max_lane else max(0, lane - 2)
                        if chord_lane_3 not in (lane, chord_lane):
                            notes_to_add.append((chord_lane_3, note_type, "Power Chord (3 notas)", duration))

                # Open Notes only on heavy low-centroid downbeats
                if (
                    target_instrument == "guitar"
                    and profile["allow_open"]
                    and note_type == "strum"
                    and centroid_hz > 0
                    and centroid_hz < 950
                    and strength >= 0.72
                    and measure_beat % 1.0 < 0.1
                    and delta_ticks_prev <= snap_ticks * 2
                ):
                    notes_to_add = [(7, "open", "Open Note (Grave acentuado)", duration)]

            # Star Power / Solo phrases on high-energy sections (non-overlapping)
            if (
                profile["allow_phrases"]
                and target_instrument in ("guitar", "bass", "drums")
                and tick - last_phrase_end_tick >= ticks_per_beat * 8
                and measure_beat == 0
                and strength >= 0.75
            ):
                if local_complexity >= 80 and target_instrument != "bass":
                    phrase_dur = ticks_per_beat * 4
                    notes_to_add.append((0, "solo", "Sección de Solo (Alta densidad)", phrase_dur))
                    last_phrase_end_tick = tick + phrase_dur
                elif local_complexity >= 55:
                    phrase_dur = ticks_per_beat * 2
                    notes_to_add.append((0, "star_power", "Frase Star Power (Energía)", phrase_dur))
                    last_phrase_end_tick = tick + phrase_dur

            for l, n_type, r, d in notes_to_add:
                is_phrase = n_type in ("star_power", "solo")
                if not is_phrase:
                    if l == 7 and any(t == tick for (t, _) in occupied_cells):
                        continue
                    if l != 7 and tick in open_ticks:
                        continue
                    if (tick, l) in occupied_cells:
                        continue
                    occupied_cells.add((tick, l))
                    if l == 7:
                        open_ticks.add(tick)

                frontend_notes.append(
                    {
                        "id": f"ai-gen-{beat_num}-{tick}-{l}-{n_type}",
                        "tick": tick,
                        "lane": l,
                        "confidence": confidence,
                        "reason": r,
                        "duration": d,
                        "type": n_type,
                    }
                )
            last_tick = tick

        logger.info("Generated advanced notes successfully", count=len(frontend_notes), difficulty=difficulty)
        return frontend_notes

    @staticmethod
    def _load_audio_frames(source_path: str) -> tuple[np.ndarray, int]:
        """Decodes an audio file to contiguous 2D float32 frames `(samples, channels)` and sample rate."""
        import soundfile as sf

        if not source_path or not os.path.exists(source_path):
            raise FileNotFoundError(f"Audio source file does not exist: {source_path}")

        try:
            data, sr = sf.read(source_path, dtype="float32", always_2d=True)
            return data, int(sr)
        except Exception:
            y, sr = librosa.load(source_path, sr=None, mono=False)
            arr = np.asarray(y, dtype=np.float32)
            data = arr[:, None] if arr.ndim == 1 else arr.T
            return data, int(sr)

    @classmethod
    def _transcode_audio(
        cls,
        source_path: str,
        dest_path: str,
        ffmpeg_args: list[str],
        sf_format: str,
        sf_subtype: str,
    ) -> None:
        """Transcodes audio cleanly via ffmpeg or chunked SoundFile without silent raw-copy fallbacks."""
        import soundfile as sf

        if not source_path or not os.path.exists(source_path):
            raise FileNotFoundError(f"Source audio not found for conversion: {source_path}")

        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            try:
                subprocess.run(
                    [ffmpeg_exe, "-y", "-i", source_path, *ffmpeg_args, dest_path],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                return
            except Exception as ffmpeg_err:
                logger.warn("ffmpeg conversion failed, trying soundfile", format=sf_format, error=str(ffmpeg_err))

        try:
            data, sr = cls._load_audio_frames(source_path)
            channels = data.shape[1] if data.ndim == 2 else 1
            chunk_frames = 65536
            with sf.SoundFile(
                dest_path,
                mode="w",
                samplerate=sr,
                channels=channels,
                format=sf_format,
                subtype=sf_subtype,
            ) as out_file:
                for start in range(0, len(data), chunk_frames):
                    out_file.write(np.ascontiguousarray(data[start : start + chunk_frames]))
        except Exception as err:
            if os.path.exists(dest_path):
                try:
                    os.remove(dest_path)
                except OSError:
                    pass
            logger.error("Audio encoding failed", format=sf_format, source=source_path, error=str(err))
            raise RuntimeError(f"Failed to encode audio to {sf_format}: {err}") from err

    @classmethod
    def convert_to_wav(cls, source_path: str, dest_wav_path: str) -> None:
        """Converts any supported audio input (MP3, FLAC, OGG, M4A, WAV) to genuine PCM_16 WAV."""
        cls._transcode_audio(source_path, dest_wav_path, ["-codec:a", "pcm_s16le"], "WAV", "PCM_16")

    @classmethod
    def convert_to_ogg(cls, source_path: str, dest_ogg_path: str) -> None:
        """Converts audio strictly to real OGG Vorbis, raising RuntimeError on encoding failure."""
        cls._transcode_audio(source_path, dest_ogg_path, ["-codec:a", "libvorbis", "-qscale:a", "5"], "OGG", "VORBIS")

    @staticmethod
    def find_demucs_executable() -> str | None:
        """Finds demucs CLI on PATH or alongside the active Python executable."""
        found = shutil.which("demucs")
        if found:
            return found
        scripts_dir = os.path.dirname(sys.executable)
        for name in ("demucs.exe", "demucs"):
            candidate = os.path.join(scripts_dir, name)
            if os.path.isfile(candidate):
                return candidate
        return None

    def _collect_demucs_stems(self, demucs_nested_dir: str, output_dir: str) -> Dict[str, str]:
        """Collects htdemucs_6s stems (preserving isolated guitar.wav) and mixes piano+other into backing.wav."""
        import soundfile as sf

        stems: Dict[str, str] = {}
        direct_stems = ["vocals", "drums", "bass", "guitar"]
        has_dedicated_guitar = os.path.exists(os.path.join(demucs_nested_dir, "guitar.wav"))

        for stem_name in direct_stems:
            src = os.path.join(demucs_nested_dir, f"{stem_name}.wav")
            if not os.path.exists(src) and stem_name == "guitar" and not has_dedicated_guitar:
                src = os.path.join(demucs_nested_dir, "other.wav")
            if os.path.exists(src):
                dest = os.path.join(output_dir, f"{stem_name}.wav")
                if os.path.exists(dest):
                    os.remove(dest)
                shutil.move(src, dest)
                stems[stem_name] = dest

        # Combine remaining accompaniment stems (piano + other) into backing.wav for 6-stem models
        backing_sources = [
            os.path.join(demucs_nested_dir, name)
            for name in ("piano.wav", "other.wav")
            if os.path.exists(os.path.join(demucs_nested_dir, name))
        ]
        if backing_sources:
            backing_dest = os.path.join(output_dir, "backing.wav")
            if len(backing_sources) == 1:
                if os.path.exists(backing_dest):
                    os.remove(backing_dest)
                shutil.move(backing_sources[0], backing_dest)
            else:
                arrays = []
                sr_out = self.sr
                for path in backing_sources:
                    data, sr_file = sf.read(path, dtype="float32")
                    sr_out = sr_file
                    arrays.append(data)
                max_len = max(arr.shape[0] for arr in arrays)
                channels = max(arr.shape[1] if arr.ndim > 1 else 1 for arr in arrays)
                mixed = np.zeros((max_len, channels), dtype=np.float32)
                for arr in arrays:
                    if arr.ndim == 1:
                        arr_2d = np.repeat(arr[:, None], channels, axis=1)
                    else:
                        arr_2d = arr
                    mixed[: arr_2d.shape[0], : arr_2d.shape[1]] += arr_2d
                mixed = np.clip(mixed, -1.0, 1.0)
                sf.write(backing_dest, mixed, sr_out)
                for path in backing_sources:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
            stems["backing"] = backing_dest

        return stems

    def separate_stems_mock(
        self,
        file_path: str,
        output_dir: str,
        target_instrument: str | None = None,
        model_name: str = "htdemucs_6s",
    ) -> Dict[str, str]:
        """Runs Demucs 6-stem neural separation (htdemucs_6s) and creates song.ogg."""
        os.makedirs(output_dir, exist_ok=True)

        demucs_path = self.find_demucs_executable()
        if not demucs_path:
            raise RuntimeError("Demucs CLI no encontrado en el entorno.")

        abs_input = os.path.abspath(file_path)
        abs_output = os.path.abspath(output_dir)
        backend_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

        logger.info("Demucs CLI detected! Running 6-stem separation...", command=demucs_path, model=model_name)
        cmd = [
            sys.executable,
            "-m",
            "app.modules.audio_processor.demucs_runner",
            "-n",
            model_name,
            "-o",
            abs_output,
            abs_input,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, cwd=backend_root)
        if result.returncode != 0:
            combined = f"{result.stdout or ''}\n{result.stderr or ''}"
            meaningful = [
                line.strip()
                for line in combined.splitlines()
                if line.strip() and "MB/s]" not in line and "%|" not in line
            ]
            tail = " | ".join(meaningful[-8:]) if meaningful else combined[-500:]
            raise RuntimeError(f"Demucs falló (código {result.returncode}): {tail[-500:]}")

        filename_without_ext = os.path.splitext(os.path.basename(file_path))[0]
        demucs_nested_dir = os.path.join(output_dir, model_name, filename_without_ext)
        if not os.path.exists(demucs_nested_dir):
            raise RuntimeError(f"Demucs completó pero no se encontró el directorio {demucs_nested_dir}.")

        stems = self._collect_demucs_stems(demucs_nested_dir, output_dir)

        song_ogg_path = os.path.join(output_dir, "song.ogg")
        if not os.path.exists(song_ogg_path):
            self.convert_to_ogg(file_path, song_ogg_path)

        stems["song"] = song_ogg_path
        return stems
