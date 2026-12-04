import unittest
from unittest.mock import patch

import numpy as np

from app.modules.audio_processor import forced_lyrics
from app.modules.audio_processor.neural_models import parse_guide_lyrics


class ForcedLyricsTests(unittest.TestCase):
    def test_repeated_letters_silences_and_original_spelling(self):
        vocab = {"<pad>": 0, "|": 1, "A": 2}
        # Blanks separate repeated letters and permit an instrumental gap.
        best = [0, 0, 2, 0, 2, 1, 0, 0, 0, 2, 0]
        scores = np.full((len(best), 3), -12, dtype=np.float32)
        scores[np.arange(len(best)), best] = 0
        _, stanzas = parse_guide_lyrics("Áa!\na")
        with (patch.object(forced_lyrics, "_model", return_value=(None, vocab)),
              patch.object(forced_lyrics, "_emissions", return_value=scores)):
            words = forced_lyrics.force_align_lyrics(np.ones(400), stanzas)
        self.assertEqual([w["lyric"] for w in words], ["Áa!", "a"])
        np.testing.assert_allclose([w["time"] for w in words], [.04, .18])
        np.testing.assert_allclose([w["duration_sec"] for w in words], [.06, .02])
        self.assertTrue(all(w["phrase_start"] and w["phrase_end"] for w in words))

    def test_impossible_repeats_and_silence(self):
        with self.assertRaises(ValueError):
            forced_lyrics._ctc_path(np.zeros((2, 2)), [1, 1], 0)
        with self.assertRaises(ValueError):
            forced_lyrics.force_align_lyrics(np.zeros(16000), [{"words": ["voz"]}])


    def test_unsupported_text_is_reported_before_downloading_a_model(self):
        _, stanzas = parse_guide_lyrics("uno 2")
        with patch.object(forced_lyrics, "_model") as model:
            with self.assertRaises(forced_lyrics.UnsupportedLyrics):
                forced_lyrics.force_align_lyrics(np.ones(400), stanzas)
            model.assert_not_called()
