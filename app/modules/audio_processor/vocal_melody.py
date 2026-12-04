"""Predominant sung melody from an isolated vocal stem, with optional timed words."""
from bisect import bisect_right
from math import gcd

import librosa
import mido
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import resample_poly


def detect_vocal_pitches(audio, sample_rate):
    """Estimate a single fundamental per frame and group stable semitones into notes."""
    rate, hop, window = 11025, 110, 512
    if len(audio) < sample_rate * 0.08 or not np.any(audio):
        return []
    divisor = gcd(rate, sample_rate)
    y = resample_poly(audio, rate // divisor, sample_rate // divisor)
    gate = max(1e-4, float(np.max(np.abs(y))) * 0.009)
    padded = np.pad(y, (window // 2, window // 2))
    pitches, strengths = [], []
    # Bounded chunks with overlapping analysis windows keep full-song memory predictable.
    for pos in range(0, len(y), hop * 1000):
        chunk = padded[pos:pos + hop * 999 + window]
        frames = librosa.util.frame(chunk, frame_length=window, hop_length=hop).T
        f0 = librosa.yin(chunk, fmin=62, fmax=1100, sr=rate, frame_length=window,
                         hop_length=hop, center=False)
        for frame, hz in zip(frames, f0):
            lag = int(round(rate / hz))
            left, right = frame[:-lag], frame[lag:]
            energy = np.linalg.norm(left) * np.linalg.norm(right)
            correlation = float(np.dot(left, right) / energy) if energy > 0 else 0.
            semitone = 69 + 12 * np.log2(hz / 440)
            voiced = (np.mean(frame * frame) >= gate * gate and correlation >= 0.80
                      and 35.5 <= semitone < 84.5)
            pitches.append(semitone if voiced else 0.)
            strengths.append(correlation)

    smooth = median_filter(pitches, size=5, mode="nearest")
    spans = []
    previous, start = 0, 0
    for i, value in enumerate(np.append(smooth, 0.)):
        # Hysteresis suppresses vibrato near a semitone boundary.
        pitch = previous if previous and abs(value - previous) < 0.7 else int(round(value))
        if pitch == previous:
            continue
        if previous and i - start >= 7:
            spans.append({"time": start * hop / rate, "end": min(len(y), i * hop) / rate,
                          "vocalPitch": previous, "confidence": round(float(np.clip(
                              np.median(strengths[start:i]), 0, 0.99)), 2)})
        previous, start = pitch, i
    return spans


def align_vocal_pitches(spans, words):
    """Split sung notes at word boundaries and mark additional notes of a word with '+'."""
    words = sorted((word for word in words if word.get("lyric")), key=lambda w: w["time"])
    starts = [w["time"] for w in words]
    ends = [min(w["time"] + w["duration_sec"], starts[i+1] if i+1 < len(words) else float("inf"))
            for i, w in enumerate(words)]
    by_word = [[] for _ in words]
    result = []
    for span in spans:
        pos, end = span["time"], span["end"]
        index = bisect_right(ends, pos)
        while pos < end:
            in_word = index < len(words) and starts[index] <= pos
            boundary = ends[index] if in_word else (starts[index] if index < len(words) else end)
            stop = min(end, boundary)
            if stop - pos >= (0.025 if in_word else 0.07):
                event = {"time": pos, "duration_sec": stop - pos, "vocalPitch": span["vocalPitch"],
                         "confidence": span["confidence"]}
                (by_word[index] if in_word else result).append(event)
            pos = stop
            if in_word:
                index += 1
    for word, segments in zip(words, by_word):
        if not segments:
            result.append({**word, "vocalPitch": None})
            continue
        for i, segment in enumerate(segments):
            segment.update(lyric=word["lyric"] if i == 0 else "+",
                           phrase_start=i == 0 and word.get("phrase_start", False),
                           phrase_end=i == len(segments)-1 and word.get("phrase_end", False))
        result.extend(segments)
    return sorted(result, key=lambda e: e["time"])


def write_vocal_midi(path, notes, resolution, bpm, tempo_map):
    """Write the same notes and tempo grid that the editor receives, including lyric events."""
    midi = mido.MidiFile(ticks_per_beat=resolution)
    sync = midi.add_track("TEMPO")
    tempos = {0: bpm}
    tempos.update({int(change["tick"]): float(change["bpm"]) for change in tempo_map or []
                   if change.get("bpm", 0) > 0 and change.get("tick", -1) >= 0})
    last = 0
    for tick, value in sorted(tempos.items()):
        sync.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(value), time=tick-last))
        last = tick

    track = midi.add_track("PART VOCALS")
    events = []
    phrase_start = None
    for note in notes:
        tick, end = note["tick"], note["tick"] + note["duration"]
        pitch = note.get("vocalPitch")
        if note.get("phraseStart"):
            phrase_start = tick
        if note.get("lyric"):
            events.append((tick, mido.MetaMessage("lyrics", text=note["lyric"])))
        if pitch is not None:
            events.append((tick, mido.Message("note_on", note=pitch, velocity=100)))
            events.append((end, mido.Message("note_off", note=pitch, velocity=0)))
        if note.get("phraseEnd") and phrase_start is not None:
            events.append((phrase_start, mido.Message("note_on", note=105, velocity=100)))
            events.append((end, mido.Message("note_off", note=105, velocity=0)))
            phrase_start = None
    # Use the legacy MIDI encoding when it covers all supplied lyrics.
    if any(ord(c) > 255 for n in notes for c in n.get("lyric", "")):
        midi.charset = "utf-8"
    last = 0
    for tick, event in sorted(events, key=lambda entry: entry[0]):
        track.append(event.copy(time=tick-last))
        last = tick
    midi.save(path)
