import os
import tempfile
import unittest
import numpy as np
import soundfile as sf

from app.modules.audio_processor.demucs_runner import (
    soundfile_torchaudio_load,
    soundfile_torchaudio_save,
)
from app.modules.audio_processor.processor import AudioProcessor


class AudioProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = AudioProcessor(sample_rate=22050)

    def test_detect_drum_bands_and_map_all_kit_lanes(self) -> None:
        sr = 22050
        duration = 3.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        y = np.zeros_like(t, dtype=np.float32)

        def add_burst(start_sec: float, freq_hz: float, amp: float = 0.8, length_sec: float = 0.08) -> None:
            start_idx = int(start_sec * sr)
            end_idx = min(len(y), start_idx + int(length_sec * sr))
            seg_t = np.arange(end_idx - start_idx) / sr
            env = np.exp(-seg_t * 25.0)
            y[start_idx:end_idx] += (amp * np.sin(2 * np.pi * freq_hz * seg_t) * env).astype(np.float32)

        # Kick (80Hz), Snare (450Hz), Tom (2000Hz), Hihat/Crash (7000Hz)
        add_burst(0.5, 80.0, 0.9)
        add_burst(1.0, 450.0, 0.85)
        add_burst(1.5, 2200.0, 0.85)
        add_burst(2.0, 7500.0, 0.85)

        onsets = self.processor.detect_notes_and_onsets(y, instrument="drums", options={"sensitivity": 70})
        self.assertIn("kick", onsets)
        self.assertIn("snare", onsets)
        self.assertIn("tom", onsets)
        self.assertGreater(len(onsets["kick"]), 0)
        self.assertGreater(len(onsets["snare"]), 0)
        self.assertGreater(len(onsets["tom"]), 0)

        notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            {"PART DRUMS": onsets},
            "drums",
            options={"bpm": 120.0, "difficulty": "expert"},
        )
        lanes_present = {n["lane"] for n in notes}
        self.assertIn(0, lanes_present)
        self.assertIn(1, lanes_present)
        self.assertIn(3, lanes_present)
        kick_notes = [n for n in notes if n["lane"] == 0 and n["type"] == "kick_pedal"]
        self.assertGreater(len(kick_notes), 0)
        cymbal_notes = [n for n in notes if n["type"] == "cymbal" and n["lane"] in (2, 4)]
        self.assertGreater(len(cymbal_notes), 0)

    def test_difficulty_scaling_and_tap_generation(self) -> None:
        # Build dense 16th-note bursts (0.125s apart at 120 BPM = 48 ticks)
        synthetic_onsets = {
            "PART GUITAR": {
                "default": [
                    {
                        "time": i * 0.125,
                        "pitch": 220.0 + (i % 5) * 60.0,
                        "centroid": 1200.0,
                        "chroma_class": i % 12,
                        "chord_density": 2 if i % 4 == 0 else 1,
                        "strength": 0.9 if i % 4 == 0 else 0.45,
                        "rms": 0.2 if i % 4 == 0 else 0.08,
                        "sustain_ratio": 0.2,
                    }
                    for i in range(1, 24)
                ]
            }
        }

        easy_notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            synthetic_onsets,
            "guitar",
            options={"bpm": 120.0, "difficulty": "easy"},
        )
        expert_notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            synthetic_onsets,
            "guitar",
            options={"bpm": 120.0, "difficulty": "expert"},
        )

        self.assertGreater(len(expert_notes), len(easy_notes))
        self.assertTrue(all(n["lane"] <= 2 for n in easy_notes))
        self.assertTrue(all(n["type"] == "strum" for n in easy_notes))

        # Expert must be able to generate tap notes (previously impossible due to <= 24 bug)
        expert_types = {n["type"] for n in expert_notes}
        self.assertIn("tap", expert_types)

        # Confidence must be calibrated (not hardcoded 0.85)
        confidences = {n["confidence"] for n in expert_notes}
        self.assertGreater(len(confidences), 1)
        self.assertTrue(all(0.55 <= c <= 0.99 for c in confidences))

    def test_collect_demucs_6s_stems_preserves_isolated_guitar_and_mixes_backing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = os.path.join(tmpdir, "htdemucs_6s", "song")
            out_dir = os.path.join(tmpdir, "out")
            os.makedirs(nested, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)

            sr = 22050
            guitar_sig = np.full(1000, 0.4, dtype=np.float32)
            piano_sig = np.full(1000, 0.2, dtype=np.float32)
            other_sig = np.full(1000, 0.3, dtype=np.float32)
            bass_sig = np.full(1000, 0.1, dtype=np.float32)

            sf.write(os.path.join(nested, "guitar.wav"), guitar_sig, sr)
            sf.write(os.path.join(nested, "piano.wav"), piano_sig, sr)
            sf.write(os.path.join(nested, "other.wav"), other_sig, sr)
            sf.write(os.path.join(nested, "bass.wav"), bass_sig, sr)

            stems = self.processor._collect_demucs_stems(nested, out_dir)
            self.assertIn("guitar", stems)
            self.assertIn("bass", stems)
            self.assertIn("backing", stems)

            # Guitar must remain the dedicated guitar stem (not overwritten by other.wav)
            loaded_guitar, _ = sf.read(stems["guitar"], dtype="float32")
            self.assertAlmostEqual(float(np.mean(loaded_guitar)), 0.4, places=3)

            # Backing must combine piano + other
            loaded_backing, _ = sf.read(stems["backing"], dtype="float32")
            self.assertAlmostEqual(float(np.mean(loaded_backing)), 0.5, places=3)

    def test_convert_to_ogg_produces_valid_vorbis_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            src_wav = os.path.join(tmpdir, "input.wav")
            out_ogg = os.path.join(tmpdir, "song.ogg")
            sr = 22050
            # Span multiple 65536-frame encoding chunks (~7 seconds stereo)
            samples = int(sr * 7)
            t = np.linspace(0, 7.0, samples, endpoint=False)
            mono = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            stereo = np.stack([mono, -mono], axis=1)
            sf.write(src_wav, stereo, sr)

            self.processor.convert_to_ogg(src_wav, out_ogg)
            self.assertTrue(os.path.exists(out_ogg))
            with open(out_ogg, "rb") as f:
                magic = f.read(4)
            self.assertEqual(magic, b"OggS")

    def test_convert_to_wav_transcodes_non_wav_and_ogg_raises_on_failure(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            src_ogg = os.path.join(tmpdir, "stem_source.ogg")
            out_wav = os.path.join(tmpdir, "guitar.wav")
            sr = 22050
            t = np.linspace(0, 1.0, sr, endpoint=False)
            sig = (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
            sf.write(src_ogg, sig, sr, format="OGG", subtype="VORBIS")

            # Transcode OGG -> genuine RIFF/WAVE WAV
            self.processor.convert_to_wav(src_ogg, out_wav)
            with open(out_wav, "rb") as f:
                header = f.read(12)
            self.assertTrue(header.startswith(b"RIFF") and header[8:12] == b"WAVE")

            # Transcode MP3 fallback via librosa.load -> genuine RIFF/WAVE WAV
            fake_mp3 = os.path.join(tmpdir, "stem.mp3")
            with open(fake_mp3, "wb") as f:
                f.write(b"ID3\x03\x00\x00\x00dummy")
            out_mp3_wav = os.path.join(tmpdir, "guitar_from_mp3.wav")
            with patch("app.modules.audio_processor.processor.shutil.which", return_value=None):
                with patch("app.modules.audio_processor.processor.librosa.load", return_value=(sig, sr)):
                    self.processor.convert_to_wav(fake_mp3, out_mp3_wav)
            with open(out_mp3_wav, "rb") as f:
                mp3_wav_hdr = f.read(12)
            self.assertTrue(mp3_wav_hdr.startswith(b"RIFF") and mp3_wav_hdr[8:12] == b"WAVE")

            # Encoding failure in convert_to_ogg must raise RuntimeError and NOT copy broken file
            bad_src = os.path.join(tmpdir, "corrupt.bin")
            with open(bad_src, "wb") as f:
                f.write(b"NOT_REAL_AUDIO_CONTENT")
            failed_ogg = os.path.join(tmpdir, "failed.ogg")
            with patch("app.modules.audio_processor.processor.shutil.which", return_value=None):
                with self.assertRaises(RuntimeError):
                    self.processor.convert_to_ogg(bad_src, failed_ogg)
            self.assertFalse(os.path.exists(failed_ogg))

    def test_demucs_runner_soundfile_io_roundtrip(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "stereo_test.wav")
            # Stereo tensor in torchaudio (channels, frames) layout
            sr = 44100
            samples = torch.linspace(-0.5, 0.5, 4410, dtype=torch.float32)
            stereo = torch.stack([samples, -samples], dim=0)

            soundfile_torchaudio_save(wav_path, stereo, sr, encoding="PCM_S", bits_per_sample=16)
            loaded, loaded_sr = soundfile_torchaudio_load(wav_path)
            self.assertEqual(loaded_sr, sr)
            self.assertEqual(tuple(loaded.shape), (2, 4410))
            self.assertAlmostEqual(float(torch.max(torch.abs(loaded - stereo))), 0.0, places=3)

    def test_suppress_cross_bleed_filters_simultaneous_rattle_and_keeps_distinct_hits(self) -> None:
        dominant = [{"time": 1.000, "rms": 0.50}, {"time": 2.000, "rms": 0.15}]
        bleed_candidates = [
            {"time": 1.010, "rms": 0.30},  # Snare rattle within 22ms (0.50 >= 0.30 * 0.9) -> suppressed
            {"time": 1.500, "rms": 0.25},  # Independent hit far away -> kept
            {"time": 2.005, "rms": 0.40},  # Strong real tom simultaneous with weak snare -> kept
        ]
        filtered = self.processor._suppress_cross_bleed(dominant, bleed_candidates)
        self.assertEqual(len(filtered), 2)
        self.assertAlmostEqual(filtered[0]["time"], 1.500, places=3)
        self.assertAlmostEqual(filtered[1]["time"], 2.005, places=3)

    def test_variable_bpm_offset_time_signature_and_triplet_snap(self) -> None:
        # 120 BPM for beat 0..4 (0..768 ticks = 2.0s), then 240 BPM from tick 768 onward.
        bpms = [{"tick": 0, "bpm": 120.0}, {"tick": 768, "bpm": 240.0}]
        # At t=2.0s with offset 0.5s -> 2.5s -> 2.0s at 120 BPM (768 ticks) + 0.5s at 240 BPM (2 beats = 384 ticks) = 1152 ticks
        tick = self.processor._seconds_to_tick_with_map(2.0, 0.5, bpms, ticks_per_beat=192, fallback_bpm=120.0)
        self.assertAlmostEqual(tick, 1152.0, places=3)

        # 3/4 vs 6/8 measure beat info
        beat_34, b_per_m_34 = self.processor._get_measure_beat_info(
            192, 192, [{"tick": 0, "numerator": 3, "denominator": 4}]
        )
        self.assertAlmostEqual(beat_34, 1.0, places=3)
        self.assertAlmostEqual(b_per_m_34, 3.0, places=3)

        # 6/8 has eighth-note denominator -> beat_ticks = 192 * (4/8) = 96 -> tick 192 is beat 2.0 of 6
        beat_68, b_per_m_68 = self.processor._get_measure_beat_info(
            192, 192, [{"tick": 0, "numerator": 6, "denominator": 8}]
        )
        self.assertAlmostEqual(beat_68, 2.0, places=3)
        self.assertAlmostEqual(b_per_m_68, 6.0, places=3)

        # Triplet snapping on quantization=12 (192/3 = 64 ticks)
        snapped, step = self.processor._adaptive_snap_tick(66.0, ticks_per_beat=192, quantization=12)
        self.assertEqual(snapped, 64)
        self.assertEqual(step, 64)

    def test_generate_frontend_notes_basic_pitch_chords_no_wrap_and_riff_consistency(self) -> None:
        # At 120 BPM & 192 TPB: 0.5s = 192 ticks, 1.0s = 384 ticks, 1.5s = 576 ticks
        neural_events = [
            {
                "time": 0.5,
                "duration_sec": 0.5,
                "midi_pitch": 82,  # High pitch -> lands at lane 4
                "midi_pitches": [75, 82],  # 2-note chord, must NOT wrap from lane 4 to lane 0
                "pitch": 932.33,
                "centroid": 932.33,
                "chroma_class": 10,
                "chord_density": 2,
                "strength": 0.9,
                "rms": 0.25,
                "sustain_ratio": 0.65,
                "source": "basic_pitch",
            },
            {
                "time": 1.0,
                "duration_sec": 0.2,
                "midi_pitch": 60,  # Lower pitch -> moves left
                "midi_pitches": [60],
                "pitch": 261.63,
                "centroid": 261.63,
                "chroma_class": 0,
                "chord_density": 1,
                "strength": 0.85,
                "rms": 0.2,
                "sustain_ratio": 0.1,
                "source": "basic_pitch",
            },
            {
                "time": 1.5,
                "duration_sec": 0.2,
                "midi_pitch": 64,  # Higher -> steps up
                "midi_pitches": [64],
                "pitch": 329.63,
                "centroid": 329.63,
                "chroma_class": 4,
                "chord_density": 1,
                "strength": 0.85,
                "rms": 0.2,
                "sustain_ratio": 0.1,
                "source": "basic_pitch",
            },
            {
                "time": 2.0,
                "duration_sec": 0.2,
                "midi_pitch": 60,  # Returns to MIDI 60 -> must recall same lane from riff memory!
                "midi_pitches": [60],
                "pitch": 261.63,
                "centroid": 261.63,
                "chroma_class": 0,
                "chord_density": 1,
                "strength": 0.85,
                "rms": 0.2,
                "sustain_ratio": 0.1,
                "source": "basic_pitch",
            },
        ]
        notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            {"PART GUITAR": {"default": neural_events}},
            "guitar",
            ticks_per_beat=192,
            options={"difficulty": "expert", "bpm": 120.0},
        )
        # First chord at tick 192 has 2 notes in adjacent lanes <= 4 (no wrap to lane 0)
        chord_tick_192 = [n for n in notes if n["tick"] == 192]
        self.assertEqual(len(chord_tick_192), 2)
        chord_lanes = sorted(n["lane"] for n in chord_tick_192)
        self.assertEqual(chord_lanes[-1] - chord_lanes[0], 1)
        self.assertTrue(all(n["duration"] > 0 for n in chord_tick_192))

        # Riff consistency: MIDI 60 at tick 384 and tick 768 share the exact same lane
        note_384 = next(n for n in notes if n["tick"] == 384)
        note_768 = next(n for n in notes if n["tick"] == 768)
        self.assertEqual(note_384["lane"], note_768["lane"])

    def test_generate_frontend_notes_whisper_vocals_lyrics_and_phrases(self) -> None:
        whisper_words = [
            {"time": 1.0, "duration_sec": 0.25, "lyric": "Hello", "confidence": 0.94, "phrase_start": True, "phrase_end": False},
            {"time": 1.5, "duration_sec": 0.30, "lyric": "world", "confidence": 0.91, "phrase_start": False, "phrase_end": True},
        ]
        notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            {"PART VOCALS": {"default": []}},
            "vocals",
            ticks_per_beat=192,
            options={"bpm": 120.0, "whisper_words": whisper_words},
        )
        self.assertEqual(len(notes), 2)
        self.assertEqual(notes[0]["tick"], 384)
        self.assertEqual(notes[0]["lyric"], "Hello")
        self.assertTrue(notes[0]["phraseStart"])
        self.assertFalse(notes[0]["phraseEnd"])
        self.assertEqual(notes[1]["tick"], 576)
        self.assertEqual(notes[1]["lyric"], "world")
        self.assertFalse(notes[1]["phraseStart"])
        self.assertTrue(notes[1]["phraseEnd"])

    def test_genre_calibration_reduces_pop_overcharting_vs_metal(self) -> None:
        # Resolve aliases and auto onset density
        self.assertEqual(self.processor.resolve_genre_profile("Synth-Pop")["key"], "pop")
        self.assertEqual(self.processor.resolve_genre_profile("Balada Acústica")["key"], "ballad")
        self.assertEqual(self.processor.resolve_genre_profile("Heavy Metal")["key"], "metal")
        auto_sparse = self.processor.resolve_genre_profile("auto", onset_times=[0.0, 1.0, 2.0, 3.0])
        self.assertTrue(auto_sparse["auto_detected"])
        self.assertEqual(auto_sparse["key"], "ballad")

        # Dense 1/16 pop-like stem with background synth bleed (strength 0.30..0.72)
        dense_events = {
            "PART GUITAR": {
                "default": [
                    {
                        "time": i * 0.125,
                        "pitch": 330.0 + (i % 4) * 50.0,
                        "centroid": 1000.0,
                        "chroma_class": i % 12,
                        "chord_density": 3 if i % 4 == 0 else 1,
                        "strength": 0.72 if i % 4 == 0 else 0.30,
                        "rms": 0.18 if i % 4 == 0 else 0.05,
                        "sustain_ratio": 0.15,
                    }
                    for i in range(1, 25)
                ]
            }
        }
        metal_notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            dense_events,
            "guitar",
            options={"bpm": 120.0, "difficulty": "expert", "genre": "metal", "sensitivity": 60},
        )
        pop_notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            dense_events,
            "guitar",
            options={"bpm": 120.0, "difficulty": "expert", "genre": "pop", "sensitivity": 60},
        )
        self.assertGreaterEqual(len(metal_notes), len(pop_notes) * 2)
        # Pop filters weak phantom notes cleanly below confidence 0.55 or removes them
        self.assertGreater(len(pop_notes), 0)
        self.assertTrue(all(n["confidence"] >= 0.55 for n in pop_notes))

    def test_all_four_difficulties_progress_monotonically_in_pop_and_metal(self) -> None:
        events = {
            "PART GUITAR": {
                "default": [
                    {
                        "time": i * 0.125,
                        "pitch": 260.0 + (i % 6) * 45.0,
                        "centroid": 1100.0,
                        "chroma_class": i % 12,
                        "chord_density": 3 if i % 8 == 0 else (2 if i % 4 == 0 else 1),
                        "strength": 0.90 if i % 4 == 0 else (0.58 if i % 2 == 0 else 0.44),
                        "rms": 0.22 if i % 4 == 0 else 0.10,
                        "sustain_ratio": 0.1,
                    }
                    for i in range(1, 33)
                ]
            }
        }
        for genre in ("pop", "metal"):
            counts = {}
            lanes_max = {}
            for diff in ("easy", "medium", "hard", "expert"):
                gen = self.processor.generate_frontend_notes(
                    {"bpm": 120.0},
                    events,
                    "guitar",
                    options={"bpm": 120.0, "difficulty": diff, "genre": genre, "sensitivity": 60},
                )
                counts[diff] = len(gen)
                lanes_max[diff] = max((n["lane"] for n in gen if n["lane"] != 7), default=0)

            self.assertLess(counts["easy"], counts["medium"], f"{genre}: {counts}")
            self.assertLess(counts["medium"], counts["hard"], f"{genre}: {counts}")
            self.assertLess(counts["hard"], counts["expert"], f"{genre}: {counts}")
            self.assertLessEqual(lanes_max["easy"], 2)
            self.assertLessEqual(lanes_max["medium"], 3)

    def test_latin_regional_and_extended_genres_resolve_and_calibrate_cleanly(self) -> None:
        expected_aliases = {
            "duranguense": "duranguense",
            "Banda Sinaloense": "duranguense",
            "Corrido Sierreño": "duranguense",
            "merengue": "merengue",
            "Merengue Mambo": "merengue",
            "bachata": "bachata",
            "Bachata / Bolero": "bachata",
            "cumbia": "cumbia",
            "Cumbia Sonidera": "cumbia",
            "salsa": "salsa",
            "Salsa Montuno": "salsa",
            "jazz": "jazz",
            "Jazz Fusión": "jazz",
            "orchestral": "orchestral",
            "Clásica / Soundtrack": "orchestral",
            "Reggaetón Latino": "funk",
        }
        for raw, expected_key in expected_aliases.items():
            resolved = self.processor.resolve_genre_profile(raw)
            self.assertEqual(resolved["key"], expected_key, f"raw={raw}")
            self.assertFalse(resolved["auto_detected"])

        sample_events = {
            "PART GUITAR": {
                "default": [
                    {
                        "time": i * 0.16,
                        "pitch": 300.0 + (i % 5) * 40.0,
                        "centroid": 950.0,
                        "chroma_class": i % 12,
                        "chord_density": 2 if i % 4 == 0 else 1,
                        "strength": 0.78 if i % 2 == 0 else 0.35,
                        "rms": 0.20 if i % 2 == 0 else 0.06,
                        "sustain_ratio": 0.2,
                    }
                    for i in range(1, 21)
                ]
            }
        }
        for genre_key in ("duranguense", "merengue", "bachata", "cumbia", "salsa", "jazz", "orchestral"):
            generated = self.processor.generate_frontend_notes(
                {"bpm": 135.0},
                sample_events,
                "guitar",
                options={"bpm": 135.0, "difficulty": "expert", "genre": genre_key, "sensitivity": 60},
            )
            self.assertGreater(len(generated), 0, f"Expected notes for {genre_key}")

    def test_karaoke_vocal_sustain_extension_and_guide_lyric_alignment(self) -> None:
        import numpy as np
        from app.modules.audio_processor.neural_models import (
            align_whisper_with_guide_lyrics,
            extend_sustained_vocal_durations,
        )

        # Synthetic isolated vocal stem: short word at 1.0..1.35s, then long held vowel from 1.5..3.7s
        sr = 44100
        y_stem = np.zeros(sr * 5, dtype=np.float32)
        t_axis = np.arange(len(y_stem), dtype=np.float32) / float(sr)
        short_mask = (t_axis >= 1.0) & (t_axis <= 1.35)
        held_mask = (t_axis >= 1.5) & (t_axis <= 3.7)
        y_stem[short_mask] = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_axis[short_mask])
        y_stem[held_mask] = 0.28 * np.sin(2.0 * np.pi * 240.0 * t_axis[held_mask])

        # Whisper returned slightly misheard lyrics & short initial duration box on the held vowel
        whisper_raw = [
            {"time": 1.0, "duration_sec": 0.25, "lyric": "por", "confidence": 0.9},
            {"time": 1.5, "duration_sec": 0.35, "lyric": "tando", "confidence": 0.88},
        ]
        guide_lrc = "[00:01.00] Por tu tanto"

        aligned = align_whisper_with_guide_lyrics(whisper_raw, guide_lrc)
        self.assertEqual([w["lyric"] for w in aligned], ["Por", "tu", "tanto"])
        self.assertTrue(aligned[0]["phrase_start"])
        self.assertTrue(aligned[-1]["phrase_end"])

        extended = extend_sustained_vocal_durations(aligned, y_stem, sr=sr)
        # Held word ("tanto" at ~1.5s) should stretch past 2.0s while stopping before silence (~3.7s)
        self.assertGreaterEqual(extended[-1]["duration_sec"], 1.8)
        self.assertLessEqual(extended[-1]["duration_sec"], 2.6)

        # Converter should preserve long karaoke sustains (> 2 beats = 384 ticks at 120 BPM) without overlapping
        notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            {"PART VOCALS": {"default": []}},
            "vocals",
            ticks_per_beat=192,
            options={"bpm": 120.0, "whisper_words": extended},
        )
        self.assertEqual([n["lyric"] for n in notes], ["Por", "tu", "tanto"])
        self.assertGreater(notes[-1]["duration"], 384)
        for i in range(len(notes) - 1):
            self.assertLessEqual(notes[i]["tick"] + notes[i]["duration"], notes[i + 1]["tick"])

    def test_whisper_passes_16khz_float32_ndarray_and_vocal_dsp_never_labels_rasgueo(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from app.modules.audio_processor.neural_models import transcribe_vocals_with_whisper

        captured = {}

        class DummyModel:
            def transcribe(self, audio, **kwargs):
                captured["audio"] = audio
                captured["kwargs"] = kwargs
                seg = SimpleNamespace(
                    start=0.5,
                    words=[SimpleNamespace(start=0.5, end=0.9, word=" cantar", probability=0.95)],
                )
                return iter([seg]), SimpleNamespace(language="es")

        y_44k = 0.2 * np.sin(2.0 * np.pi * 220.0 * (np.arange(44100 * 2, dtype=np.float32) / 44100.0))
        with patch("app.modules.audio_processor.neural_models._get_whisper_model", return_value=DummyModel()):
            res = transcribe_vocals_with_whisper("unused.wav", y_stem=y_44k, sr=44100)

        self.assertIsInstance(captured["audio"], np.ndarray)
        self.assertEqual(captured["audio"].dtype, np.float32)
        self.assertEqual(len(captured["audio"]), 32000)
        self.assertEqual(res[0]["lyric"], "cantar")

        # Vocal DSP fallback must never emit guitar "Rasgueo" reasons
        dsp_vocal_notes = self.processor.generate_frontend_notes(
            {"bpm": 120.0},
            {"PART VOCALS": {"default": [{"time": 1.0, "pitch": 220.0, "strength": 0.9, "rms": 0.25}]}},
            "vocals",
            options={"bpm": 120.0, "difficulty": "expert"},
        )
        self.assertEqual(len(dsp_vocal_notes), 1)
        self.assertNotIn("Rasgueo", dsp_vocal_notes[0]["reason"])
        self.assertIn("Voz", dsp_vocal_notes[0]["reason"])


if __name__ == "__main__":
    unittest.main()
