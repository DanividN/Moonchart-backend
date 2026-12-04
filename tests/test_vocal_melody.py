import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

from app.modules.audio_processor import tasks
from app.modules.audio_processor.vocal_melody import align_vocal_pitches, detect_vocal_pitches


class VocalMelodyTests(unittest.TestCase):
    def test_silence_noise_and_two_words_on_one_pitch(self):
        rng = np.random.default_rng(20)
        self.assertEqual(detect_vocal_pitches(np.zeros(11025), 11025), [])
        self.assertEqual(detect_vocal_pitches(rng.normal(0, .02, 11025), 11025), [])
        span = {"time": 0, "end": 1, "vocalPitch": 62, "confidence": .9}
        words = [{"time": t, "duration_sec": .5, "lyric": lyric}
                 for t, lyric in [(0, "es"), (.5, "hoy"), (1, "hey#")]]
        events = align_vocal_pitches([span], words)
        self.assertEqual([(e["lyric"], e["vocalPitch"]) for e in events],
                         [("es", 62), ("hoy", 62), ("hey#", None)])
        self.assertEqual(align_vocal_pitches([span], [])[0]["vocalPitch"], 62)

    def test_worker_exports_the_same_two_pitches_and_timed_words_as_the_editor(self):
        rate = 22050
        t = np.arange(rate // 2) / rate
        audio = np.r_[np.zeros(rate // 4), .6*np.sin(2*np.pi*220*t),
                      .6*np.sin(2*np.pi*329.628*t), np.zeros(rate // 4)]
        words = [{"time": .24, "duration_sec": 1.06, "lyric": "luz", "phrase_start": True, "phrase_end": True}]
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            cache = Path("storage/cache/htdemucs_6s/test_song")
            cache.mkdir(parents=True)
            sf.write("test_song.wav", audio, rate)
            sf.write(cache / "vocals.wav", audio, rate)
            with (patch.object(tasks, "transcribe_vocals_with_whisper", return_value=words),
                  patch.object(tasks, "save_midi_asset"),
                  patch.object(tasks, "update_job_status") as status):
                result = tasks.process_audio_asset.run("test", None, "", "midi_generation:vocals", {
                    "master_path": os.path.abspath("test_song.wav"), "bpm": 120, "ticks_per_beat": 192,
                    "bpms": [{"tick": 0, "bpm": 120}, {"tick": 192, "bpm": 90}],
                })
            self.assertEqual(result["status"], "completed")
            notes = status.await_args.kwargs["result_data"]["notes"]
            self.assertEqual([(n["lyric"], n["vocalPitch"]) for n in notes], [("luz", 57), ("+", 64)])
            self.assertTrue(notes[0]["phraseStart"] and notes[-1]["phraseEnd"])
            self.assertAlmostEqual(notes[0]["tick"], 96, delta=12)
            self.assertAlmostEqual(notes[1]["tick"], 264, delta=14)
            midi = mido.MidiFile("storage/output/test/chart_test.mid")
            track = next(track for track in midi.tracks if track.name == "PART VOCALS")
            tick = 0
            events = []
            for msg in track:
                tick += msg.time
                if msg.type in ("note_on", "note_off") and msg.note < 85:
                    events.append((tick, msg.type, msg.note))
            expected = [(n["tick"], "note_on", n["vocalPitch"]) for n in notes]
            expected.extend((n["tick"]+n["duration"], "note_off", n["vocalPitch"]) for n in notes)
            self.assertEqual(events, sorted(expected))
            self.assertEqual([m.text for m in track if m.type == "lyrics"], ["luz", "+"])
            self.assertEqual(len([m for m in midi.tracks[0] if m.type == "set_tempo"]), 2)
