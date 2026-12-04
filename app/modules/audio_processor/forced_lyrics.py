"""Align known lyrics to 16 kHz mono vocals using frame-level CTC acoustic scores."""
from functools import lru_cache
import json
from math import isqrt
from pathlib import Path
import unicodedata

import numpy as np
from scipy.special import log_softmax

MODEL_ID = "Xenova/wav2vec2-base-960h"
REVISION = "a19f851b3d42865797e410752b4c570c871e4825"
STRIDE = 320  # 20 ms at 16 kHz
RECEPTIVE_FIELD = 400


class UnsupportedLyrics(ValueError):
    """Guide contains words outside the acoustic model vocabulary."""


@lru_cache(maxsize=1)
def _model():
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    def cached(name):
        options = dict(repo_id=MODEL_ID, revision=REVISION, filename=name,
                       cache_dir="storage/cache/lyrics")
        try:
            return hf_hub_download(**options, local_files_only=True)
        except LocalEntryNotFoundError:
            return hf_hub_download(**options)

    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.enable_cpu_mem_arena = False
    try:
        vocab = json.loads(Path(cached("vocab.json")).read_text(encoding="utf-8"))
        session = ort.InferenceSession(cached("onnx/model_quantized.onnx"), config,
                                       providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise RuntimeError("No se pudo cargar el modelo acústico de letras. Comprueba la caché "
                           "del worker o su conexión para la primera descarga.") from exc
    return session, vocab


def _emissions(session, audio):
    # Keep a second of context on either side. Inputs start on the same convolution
    # grid, so overlapping windows contribute each 20 ms frame exactly once.
    frames = 1 + (len(audio) - RECEPTIVE_FIELD) // STRIDE
    chunks = []
    for begin in range(0, frames, 250):
        end = min(frames, begin + 250)
        left, right = max(0, begin - 50), min(frames, end + 50)
        samples = audio[left * STRIDE:(right - 1) * STRIDE + RECEPTIVE_FIELD]
        samples = (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7)
        logits = session.run(None, {"input_values": samples[None, :]})[0][0]
        chunks.append(log_softmax(logits[begin - left:end - left], axis=-1))
    return np.concatenate(chunks)


def _ctc_path(scores, tokens, blank):
    """Viterbi path over alternating blanks and labels, with bounded traceback memory."""
    states = np.full(2 * len(tokens) + 1, blank, dtype=np.intp)
    states[1::2] = tokens
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    if len(scores) < len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:])):
        raise ValueError("La pista es demasiado corta para alinear esta letra.")

    initial = np.full(len(states), -np.inf, dtype=np.float32)
    initial[0] = 0
    predecessors = np.full((3, len(states)), -np.inf, dtype=np.float32)

    def advance(previous, frame, trace=None):
        predecessors[0] = previous
        predecessors[1, 1:] = previous[:-1]
        predecessors[2, 2:] = previous[:-2]
        predecessors[2, ~skip] = -np.inf
        if trace is not None:
            trace[:] = np.argmax(predecessors, axis=0)
        return predecessors.max(axis=0) + frame[states]

    block = max(1, isqrt(len(scores)))
    checkpoints = []
    current = initial
    for i, frame in enumerate(scores):
        if i % block == 0:
            checkpoints.append(current)
        current = advance(current, frame)
    state = len(states) - 2 + int(np.argmax(current[-2:]))
    path = np.empty(len(scores), dtype=np.intp)
    for group in reversed(range(len(checkpoints))):
        first = group * block
        frames = scores[first:first + block]
        current = checkpoints[group]
        trace = np.empty((len(frames), len(states)), dtype=np.uint8)
        for i, frame in enumerate(frames):
            current = advance(current, frame, trace[i])
        for i in reversed(range(len(frames))):
            path[first + i] = state
            state -= int(trace[i, state])
    return path


def force_align_lyrics(audio, stanzas):
    """Return original words and phrase boundaries, timing each word from its letters."""
    if len(audio) < RECEPTIVE_FIELD or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
        raise ValueError("No hay señal vocal suficiente para alinear la letra.")
    words, characters = [], []
    for stanza in stanzas:
        first = len(words)
        for word in stanza["words"]:
            normalized = unicodedata.normalize("NFKD", word.upper().replace("’", "'"))
            letters = [c for c in normalized if c.isalnum() or c == "'"]
            if not letters or letters == ["'"]:
                continue
            if any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ'" for c in letters):
                raise UnsupportedLyrics("La letra contiene números o caracteres fuera del alfabeto latino.")
            if characters:
                characters.append("|")
            start = len(characters)
            characters.extend(letters)
            words.append((word, start, len(characters), len(words) == first, False))
        if len(words) > first:
            words[-1] = (*words[-1][:-1], True)
    if not words:
        raise ValueError("El archivo debe contener palabras cantadas.")
    session, vocab = _model()
    tokens = [vocab[c] for c in characters]
    scores = _emissions(session, audio)
    path = _ctc_path(scores, tokens, vocab["<pad>"])
    aligned = []
    for word, start, end, phrase_start, phrase_end in words:
        left, right = np.searchsorted(path, [2 * start + 1, 2 * end], side="left")
        frames = np.arange(left, right)
        voiced = frames[path[frames] % 2 == 1]
        labels = np.asarray(tokens[start:end])[(path[voiced] - 1) // 2 - start]
        confidence = np.exp(scores[voiced, labels]).mean()
        aligned.append(dict(lyric=word, time=left * STRIDE / 16000,
                            duration_sec=(right - left) * STRIDE / 16000,
                            confidence=round(float(confidence), 2),
                            phrase_start=phrase_start, phrase_end=phrase_end))
    return aligned
