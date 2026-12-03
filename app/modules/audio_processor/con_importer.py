"""Xbox 360 STFS (CON/LIVE/PIRS) custom song package extractor & MOGG stem splitter.

Extracts `songs.dta` metadata, `.mid`/`.chart` files, and unencrypted `MOGG` (`0x0A`) audio
streams into playable stereo `song.ogg` + individual instrument `.wav` stems.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import struct
from typing import Any

import numpy as np
import soundfile as sf

STFS_MAGICS = (b"CON ", b"LIVE", b"PIRS")
STFS_BLOCK_SIZE = 0x1000
STFS_HASHES_PER_L0 = 170
STFS_HASHES_PER_L1 = 28900


def _decode_dta_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_dta_string(text: str, key: str) -> str | None:
    pattern = re.compile(rf"\({re.escape(key)}\s+\"([^\"]+)\"\)", re.IGNORECASE)
    match = pattern.search(text)
    if match:
        return match.group(1).strip()
    bare_pattern = re.compile(rf"\({re.escape(key)}\s+([^\s()]+)\)", re.IGNORECASE)
    bare_match = bare_pattern.search(text)
    if bare_match:
        return bare_match.group(1).strip()
    return None


def _extract_dta_int_list(block: str) -> list[int]:
    return [int(tok) for tok in re.findall(r"-?\d+", block)]


def _find_dta_section(text: str, key: str) -> str | None:
    """Returns the balanced S-expression inner body of `(<key> ...)` or None."""
    match = re.search(rf"\(\s*{re.escape(key)}\b", text, re.IGNORECASE)
    if not match:
        return None
    depth = 1
    pos = match.end()
    in_quotes = False
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[match.end() : pos]
        pos += 1
    return None


def parse_songs_dta(dta_bytes: bytes) -> dict[str, Any]:
    """Parses Rock Band `songs.dta` S-expression metadata and track-to-channel mapping."""
    text = _decode_dta_bytes(dta_bytes)

    name = _extract_dta_string(text, "name")
    # `(song (name songs/...))` also has `(name ...)`; prefer the top-level quoted name
    quoted_name = re.search(r"\(\s*name\s+\"([^\"]+)\"\s*\)", text)
    if quoted_name:
        name = quoted_name.group(1).strip()

    artist = _extract_dta_string(text, "artist")
    album = _extract_dta_string(text, "album_name")
    genre = _extract_dta_string(text, "genre")
    charter = _extract_dta_string(text, "author")
    year_str = _extract_dta_string(text, "year_released")
    length_str = _extract_dta_string(text, "song_length")

    tracks_map: dict[str, list[int]] = {}
    tracks_inner = _find_dta_section(text, "tracks")
    if tracks_inner:
        for key in ("drum", "bass", "guitar", "vocals"):
            ch_match = re.search(rf"\(\s*{key}\s+\(([^)]*)\)\s*\)", tracks_inner, re.IGNORECASE)
            if ch_match:
                tracks_map[key] = _extract_dta_int_list(ch_match.group(1))

    pans: list[float] = []
    pans_inner = _find_dta_section(text, "pans")
    if pans_inner:
        pans = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", pans_inner)]

    # Map RB3 rank values loosely into 0..6 difficulty stars
    def _rank_to_tier(rank_val: int | None) -> int:
        if rank_val is None or rank_val <= 0:
            return -1
        if rank_val < 160:
            return 1
        if rank_val < 220:
            return 2
        if rank_val < 290:
            return 3
        if rank_val < 360:
            return 4
        if rank_val < 430:
            return 5
        return 6

    rank_inner = _find_dta_section(text, "rank")
    ranks: dict[str, int] = {}
    if rank_inner:
        for rk in ("drum", "guitar", "bass", "vocals", "band"):
            rm = re.search(rf"\(\s*{rk}\s+(\d+)\s*\)", rank_inner, re.IGNORECASE)
            if rm:
                ranks[rk] = _rank_to_tier(int(rm.group(1)))

    return {
        "name": name,
        "artist": artist,
        "album": album,
        "genre": genre,
        "charter": charter,
        "year": year_str,
        "song_length": int(length_str) if length_str and length_str.isdigit() else None,
        "tracks": tracks_map,
        "pans": pans,
        "ranks": ranks,
    }


def _stfs_block_offset(base_offset: int, block_num: int, hash_block_count: int) -> int:
    num_hashes = (block_num // STFS_HASHES_PER_L0) + 1
    if block_num >= STFS_HASHES_PER_L0:
        num_hashes += (block_num // STFS_HASHES_PER_L1) + 1
    return base_offset + (block_num + num_hashes * hash_block_count) * STFS_BLOCK_SIZE


def _stfs_read_chain(
    data: bytes,
    base_offset: int,
    hash_block_count: int,
    start_block: int,
    size: int,
    is_contiguous: bool,
) -> bytes:
    if size <= 0:
        return b""

    out = bytearray()
    blk = start_block
    remaining = size
    seen_blocks: set[int] = set()

    while remaining > 0 and blk >= 0:
        if blk in seen_blocks:
            raise ValueError("Tabla de bloques STFS corrupta (ciclo detectado).")
        seen_blocks.add(blk)

        offset = _stfs_block_offset(base_offset, blk, hash_block_count)
        if offset + STFS_BLOCK_SIZE > len(data) and offset >= len(data):
            raise ValueError("El archivo CON está incompleto o truncado.")

        chunk = min(STFS_BLOCK_SIZE, remaining)
        out.extend(data[offset : offset + chunk])
        remaining -= chunk
        if remaining <= 0:
            break

        if is_contiguous:
            blk += 1
        else:
            table_idx = blk // STFS_HASHES_PER_L0
            l1_extra = ((table_idx // STFS_HASHES_PER_L0) + 1) * hash_block_count if table_idx > 0 else 0
            hash_base = base_offset + (table_idx * (STFS_HASHES_PER_L0 + hash_block_count) + l1_extra) * STFS_BLOCK_SIZE
            entry_offset = hash_base + (blk % STFS_HASHES_PER_L0) * 0x18
            if entry_offset + 24 > len(data):
                raise ValueError("Entrada de tabla hash STFS fuera de rango.")
            blk = int.from_bytes(data[entry_offset + 21 : entry_offset + 24], "big", signed=True)

    return bytes(out)


def extract_mogg_ogg_slice(mogg_bytes: bytes) -> bytes:
    """Validates an unencrypted (`0x0A`) Rock Band `.mogg` container and returns its Ogg Vorbis stream."""
    if len(mogg_bytes) < 8:
        raise ValueError("El archivo .mogg dentro del paquete CON está vacío o dañado.")

    version, ogg_offset = struct.unpack("<II", mogg_bytes[:8])
    if version != 0x0A:
        raise ValueError(
            "Este paquete CON usa audio MOGG cifrado oficial de consola Xbox 360/RB3 (versión "
            f"0x{version:X}) y requiere descifrado previo con Nautilus."
        )
    if ogg_offset >= len(mogg_bytes) or not mogg_bytes[ogg_offset : ogg_offset + 4].startswith(b"OggS"):
        raise ValueError("No se encontró un flujo Ogg Vorbis válido dentro del archivo .mogg.")

    return mogg_bytes[ogg_offset:]


def extract_con_song_package(con_bytes: bytes) -> dict[str, Any]:
    """
    Unpacks an Xbox 360 STFS (`CON `/`LIVE`/`PIRS`) custom song archive and extracts
    metadata (`songs.dta`), chart (`.mid`/`.chart`), and audio (`.mogg`/`.ogg`/`.wav`).
    """
    if len(con_bytes) < 0xB000 or con_bytes[:4] not in STFS_MAGICS:
        raise ValueError("El archivo no tiene una cabecera Xbox 360 CON/LIVE/PIRS válida.")

    header_size = struct.unpack(">I", con_bytes[0x340:0x344])[0]
    base_offset = ((header_size + 0xFFF) // STFS_BLOCK_SIZE) * STFS_BLOCK_SIZE
    if base_offset < 0xA000 or base_offset >= len(con_bytes):
        raise ValueError("Tamaño de cabecera STFS inválido en el paquete CON.")

    vol_desc = con_bytes[0x379 : 0x379 + 0x24]
    flags = vol_desc[2]
    hash_block_count = 1 if (flags & 1) else 2
    ft_blocks = max(1, struct.unpack("<H", vol_desc[3:5])[0])
    ft_start = int.from_bytes(vol_desc[5:8], "little")

    ft_raw = _stfs_read_chain(
        con_bytes,
        base_offset,
        hash_block_count,
        ft_start,
        ft_blocks * STFS_BLOCK_SIZE,
        is_contiguous=True,
    )

    entries: list[dict[str, Any]] = []
    for idx in range(len(ft_raw) // 64):
        rec = ft_raw[idx * 64 : (idx + 1) * 64]
        flags_byte = rec[0x28]
        name_len = flags_byte & 0x3F
        if name_len == 0:
            break
        name = rec[:name_len].decode("utf-8", errors="replace")
        entries.append(
            {
                "name": name,
                "is_dir": bool(flags_byte & 0x80),
                "is_contiguous": bool(flags_byte & 0x40),
                "start_block": int.from_bytes(rec[0x2F:0x32], "little"),
                "parent": struct.unpack(">h", rec[0x32:0x34])[0],
                "size": struct.unpack(">I", rec[0x34:0x38])[0],
            }
        )

    def _full_path(entry_idx: int) -> str:
        parts = [entries[entry_idx]["name"]]
        parent = entries[entry_idx]["parent"]
        guard = 0
        while 0 <= parent < len(entries) and guard < 16:
            parts.append(entries[parent]["name"])
            parent = entries[parent]["parent"]
            guard += 1
        return "/".join(reversed(parts))

    dta_bytes: bytes | None = None
    mid_bytes: bytes | None = None
    mid_name: str | None = None
    chart_bytes: bytes | None = None
    audio_bytes: bytes | None = None
    audio_ext: str | None = None

    for idx, entry in enumerate(entries):
        if entry["is_dir"] or entry["size"] <= 0:
            continue
        lower_name = entry["name"].lower()
        rel_path = _full_path(idx).lower()

        if lower_name == "songs.dta":
            dta_bytes = _stfs_read_chain(
                con_bytes, base_offset, hash_block_count, entry["start_block"], entry["size"], entry["is_contiguous"]
            )
        elif lower_name.endswith(".mid") or lower_name.endswith(".midi"):
            if mid_bytes is None or "notes" in lower_name:
                mid_bytes = _stfs_read_chain(
                    con_bytes,
                    base_offset,
                    hash_block_count,
                    entry["start_block"],
                    entry["size"],
                    entry["is_contiguous"],
                )
                mid_name = entry["name"]
        elif lower_name.endswith(".chart") and chart_bytes is None:
            chart_bytes = _stfs_read_chain(
                con_bytes, base_offset, hash_block_count, entry["start_block"], entry["size"], entry["is_contiguous"]
            )
        elif lower_name.endswith(".mogg") and "weights" not in rel_path:
            raw_mogg = _stfs_read_chain(
                con_bytes, base_offset, hash_block_count, entry["start_block"], entry["size"], entry["is_contiguous"]
            )
            audio_bytes = extract_mogg_ogg_slice(raw_mogg)
            audio_ext = "ogg"
        elif audio_bytes is None and lower_name.endswith((".ogg", ".wav", ".mp3")):
            audio_bytes = _stfs_read_chain(
                con_bytes, base_offset, hash_block_count, entry["start_block"], entry["size"], entry["is_contiguous"]
            )
            audio_ext = lower_name.rsplit(".", 1)[-1]

    if mid_bytes is None and chart_bytes is None:
        raise ValueError("El paquete CON no contiene un archivo .mid ni .chart editable.")
    if audio_bytes is None:
        raise ValueError("El paquete CON no contiene un archivo .mogg ni pista de audio extraíble.")

    metadata = parse_songs_dta(dta_bytes) if dta_bytes else {}
    return {
        "metadata": metadata,
        "midi_bytes": mid_bytes,
        "midi_filename": mid_name,
        "chart_bytes": chart_bytes,
        "audio_bytes": audio_bytes,
        "audio_ext": audio_ext or "ogg",
    }


def _mix_channels_stereo(samples_2d: np.ndarray, ch_indices: list[int], pans: list[float] | None = None) -> np.ndarray:
    """Mixes the requested channel indices from `(N, C)` samples into `(N, 2)` stereo float32."""
    total_channels = samples_2d.shape[1]
    valid = [ch for ch in ch_indices if 0 <= ch < total_channels]
    if not valid:
        return np.zeros((samples_2d.shape[0], 2), dtype=np.float32)

    if len(valid) == 2 and (
        not pans or (pans[valid[0]] <= -0.5 and pans[valid[1]] >= 0.5)
    ):
        stereo = samples_2d[:, valid].astype(np.float32)
    else:
        left = np.zeros(samples_2d.shape[0], dtype=np.float32)
        right = np.zeros(samples_2d.shape[0], dtype=np.float32)
        for idx, ch in enumerate(valid):
            pan = pans[ch] if pans and ch < len(pans) else (0.0 if len(valid) == 1 else (-1.0 if idx % 2 == 0 else 1.0))
            pan_clamped = max(-1.0, min(1.0, float(pan)))
            l_gain = np.sqrt(0.5 * (1.0 - pan_clamped))
            r_gain = np.sqrt(0.5 * (1.0 + pan_clamped))
            sig = samples_2d[:, ch]
            left += sig * l_gain
            right += sig * r_gain
        stereo = np.stack([left, right], axis=1)

    peak = float(np.max(np.abs(stereo))) if stereo.size > 0 else 0.0
    if peak > 0.98:
        stereo = stereo * (0.95 / peak)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _write_audio_chunked(
    file_path: str,
    samples_2d: np.ndarray,
    samplerate: int,
    fmt: str,
    subtype: str,
    chunk_frames: int = 65536,
) -> None:
    """Writes audio in bounded frame chunks to avoid libsndfile Vorbis buffer limits on full songs."""
    contiguous = np.ascontiguousarray(samples_2d, dtype=np.float32)
    channels = contiguous.shape[1] if contiguous.ndim > 1 else 1
    with sf.SoundFile(file_path, "w", samplerate=int(samplerate), channels=channels, format=fmt, subtype=subtype) as out:
        for start in range(0, len(contiguous), chunk_frames):
            out.write(contiguous[start : start + chunk_frames])


def materialize_con_audio_stems(
    audio_bytes: bytes,
    tracks_map: dict[str, list[int]],
    pans: list[float] | None,
    output_dir: str,
    master_out_path: str,
) -> list[str]:
    """
    Decodes extracted CON `.ogg`/`.wav` audio and writes `song.ogg` + individual
    instrument stems (`drums.wav`, `bass.wav`, `guitar.wav`, `vocals.wav`, `backing.wav`)
    compatible with `/api/v1/audio/download/stem/{job_id}/{stem_name}`.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(master_out_path), exist_ok=True)

    samples, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    total_channels = samples.shape[1]
    all_channels = list(range(total_channels))

    # Full master stereo mixdown (`song.ogg`)
    song_stereo = _mix_channels_stereo(samples, all_channels, pans)
    song_out_path = os.path.join(output_dir, "song.ogg")
    _write_audio_chunked(song_out_path, song_stereo, sr, fmt="OGG", subtype="VORBIS")
    shutil.copy2(song_out_path, master_out_path)

    written_stems = ["song"]
    stem_alias = {
        "drum": "drums",
        "drums": "drums",
        "bass": "bass",
        "guitar": "guitar",
        "vocals": "vocals",
    }

    used_channels: set[int] = set()
    for dta_key, stem_name in stem_alias.items():
        ch_list = [ch for ch in (tracks_map.get(dta_key) or []) if 0 <= ch < total_channels]
        if not ch_list:
            continue
        used_channels.update(ch_list)
        stem_stereo = _mix_channels_stereo(samples, ch_list, pans)
        _write_audio_chunked(
            os.path.join(output_dir, f"{stem_name}.wav"),
            stem_stereo,
            sr,
            fmt="WAV",
            subtype="PCM_16",
        )
        written_stems.append(stem_name)

    remaining_channels = [ch for ch in all_channels if ch not in used_channels]
    if remaining_channels:
        backing_stereo = _mix_channels_stereo(samples, remaining_channels, pans)
        _write_audio_chunked(
            os.path.join(output_dir, "backing.wav"),
            backing_stereo,
            sr,
            fmt="WAV",
            subtype="PCM_16",
        )
        written_stems.append("backing")

    return written_stems
