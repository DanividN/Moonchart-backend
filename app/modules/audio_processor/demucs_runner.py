"""CLI wrapper for Demucs that avoids torchcodec/system-FFmpeg failures on Windows.

PyTorch/TorchAudio 2.9+ delegates audio I/O to torchcodec, which crashes on Windows
if shared FFmpeg DLLs are not installed system-wide. By patching `torchaudio.load`
and `torchaudio.save` with `soundfile` + `librosa` before calling `demucs.separate`,
Demucs can decode MP3/WAV/OGG/FLAC inputs and save separated WAV stems reliably.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio


def soundfile_torchaudio_load(
    filepath: str,
    *args: Any,
    **kwargs: Any,
) -> tuple[torch.Tensor, int]:
    """Loads audio via soundfile (with librosa fallback) in torchaudio (channels, frames) layout."""
    path_str = os.fspath(filepath)
    try:
        data, sr = sf.read(path_str, dtype="float32", always_2d=True)
        # soundfile returns (frames, channels); torchaudio expects (channels, frames)
        tensor = torch.from_numpy(np.ascontiguousarray(data.T))
        return tensor, int(sr)
    except Exception:
        y, sr = librosa.load(path_str, sr=None, mono=False)
        arr = np.asarray(y, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        tensor = torch.from_numpy(np.ascontiguousarray(arr))
        return tensor, int(sr)


def soundfile_torchaudio_save(
    filepath: str,
    src: torch.Tensor,
    sample_rate: int,
    *args: Any,
    encoding: str | None = None,
    bits_per_sample: int | None = None,
    **kwargs: Any,
) -> None:
    """Saves a (channels, frames) tensor as WAV/FLAC via soundfile without torchcodec."""
    path_str = os.fspath(filepath)
    np_audio = src.detach().cpu().numpy()
    if np_audio.ndim == 1:
        np_audio = np_audio[:, None]
    elif np_audio.ndim == 2:
        np_audio = np_audio.T

    subtype = "PCM_16"
    if encoding == "PCM_F" or bits_per_sample == 32:
        subtype = "FLOAT"
    elif bits_per_sample == 24:
        subtype = "PCM_24"

    channels = np_audio.shape[1]
    chunk_frames = 262144
    with sf.SoundFile(
        path_str,
        mode="w",
        samplerate=int(sample_rate),
        channels=channels,
        subtype=subtype,
    ) as wav_file:
        for start in range(0, len(np_audio), chunk_frames):
            wav_file.write(np.ascontiguousarray(np_audio[start : start + chunk_frames]))


def patch_torchaudio_io() -> None:
    """Replaces torchaudio.load and torchaudio.save with soundfile-backed implementations."""
    torchaudio.load = soundfile_torchaudio_load  # type: ignore[assignment]
    torchaudio.save = soundfile_torchaudio_save  # type: ignore[assignment]


def main(argv: list[str] | None = None) -> None:
    patch_torchaudio_io()
    from demucs.separate import main as demucs_main

    demucs_main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
