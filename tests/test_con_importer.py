import io
import os
import shutil
import struct
import tempfile
import unittest
from contextlib import chdir
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf
from sqlalchemy.ext.asyncio import AsyncSession

from app.main import app
from app.api.dependencies import get_current_user
from app.core.database import get_db
from app.modules.users.models import User
from app.modules.audio_processor.con_importer import (
    STFS_BLOCK_SIZE,
    extract_con_song_package,
    extract_mogg_ogg_slice,
    materialize_con_audio_stems,
    parse_songs_dta,
)


def _build_synthetic_con_package(files: list[tuple[str, bytes]]) -> bytes:
    """Builds a minimal contiguous Xbox 360 STFS (`CON `) package in memory for testing."""
    base_offset = 0xB000
    # Layout: block 0 = file table, blocks 1..N = file contents sequentially
    next_block = 1
    records = bytearray()
    block_payloads: list[bytes] = []

    for name, content in files:
        name_bytes = name.encode("utf-8")[:40]
        rec = bytearray(64)
        rec[: len(name_bytes)] = name_bytes
        rec[0x28] = (len(name_bytes) & 0x3F) | 0x40  # contiguous file
        blocks_needed = max(1, (len(content) + STFS_BLOCK_SIZE - 1) // STFS_BLOCK_SIZE)
        rec[0x29:0x2C] = blocks_needed.to_bytes(3, "little")
        rec[0x2C:0x2F] = blocks_needed.to_bytes(3, "little")
        rec[0x2F:0x32] = next_block.to_bytes(3, "little")
        struct.pack_into(">h", rec, 0x32, -1)
        struct.pack_into(">I", rec, 0x34, len(content))
        records.extend(rec)

        padded = content.ljust(blocks_needed * STFS_BLOCK_SIZE, b"\x00")
        for b_idx in range(blocks_needed):
            block_payloads.append(padded[b_idx * STFS_BLOCK_SIZE : (b_idx + 1) * STFS_BLOCK_SIZE])
        next_block += blocks_needed

    ft_padded = bytes(records).ljust(STFS_BLOCK_SIZE, b"\x00")
    all_data_blocks = [ft_padded, *block_payloads]

    # Allocate total backing buffer (header + level-0 hash tables every 170 blocks)
    total_blocks = len(all_data_blocks)
    num_l0_tables = (total_blocks + 169) // 170
    buf = bytearray(base_offset + (total_blocks + num_l0_tables) * STFS_BLOCK_SIZE)
    buf[:4] = b"CON "
    struct.pack_into(">I", buf, 0x340, 0xAD0E)
    # Volume descriptor at 0x379: size=0x24, version=0, flags=1 (single hash block), ft_blocks=1, ft_start=0
    buf[0x379] = 0x24
    buf[0x37A] = 0x00
    buf[0x37B] = 0x01
    struct.pack_into("<H", buf, 0x37C, 1)
    buf[0x37E:0x381] = (0).to_bytes(3, "little")

    for blk_idx, blk_data in enumerate(all_data_blocks):
        nh = (blk_idx // 170) + 1
        off = base_offset + (blk_idx + nh) * STFS_BLOCK_SIZE
        buf[off : off + STFS_BLOCK_SIZE] = blk_data

    return bytes(buf)


class ConImporterTests(unittest.TestCase):
    def test_parse_songs_dta_extracts_metadata_and_channel_map(self) -> None:
        dta = b"""
        (newwoman
           (name "New Woman")
           (artist "LISA ft. ROSAL\xcdA")
           (album_name "Alter Ego")
           (song
              (name songs/newwoman/newwoman)
              (tracks
                 (
                    (drum (0 1))
                    (bass (2 3))
                    (guitar (4 5))
                    (vocals (6 7))
                 )
              )
              (pans (-1.0 1.0 -1.0 1.0 -1.0 1.0 -1.0 1.0 -1.0 1.0))
           )
           (genre pop)
           (year_released 2024)
           (rank
              (drum 250)
              (guitar 180)
              (bass 150)
              (vocals 320)
           )
        )
        """
        meta = parse_songs_dta(dta)
        self.assertEqual(meta["name"], "New Woman")
        self.assertEqual(meta["artist"], "LISA ft. ROSALÍA")
        self.assertEqual(meta["album"], "Alter Ego")
        self.assertEqual(meta["tracks"]["guitar"], [4, 5])
        self.assertEqual(meta["tracks"]["vocals"], [6, 7])
        self.assertEqual(meta["ranks"]["vocals"], 4)

    def test_extract_con_and_materialize_stems(self) -> None:
        sr = 44100
        t = np.arange(sr // 2, dtype=np.float32) / float(sr)
        samples = np.zeros((len(t), 6), dtype=np.float32)
        samples[:, 0] = 0.2 * np.sin(2 * np.pi * 110 * t)
        samples[:, 1] = 0.2 * np.sin(2 * np.pi * 110 * t)
        samples[:, 2] = 0.2 * np.sin(2 * np.pi * 330 * t)
        samples[:, 3] = 0.2 * np.sin(2 * np.pi * 330 * t)
        samples[:, 4] = 0.15 * np.sin(2 * np.pi * 500 * t)
        samples[:, 5] = 0.15 * np.sin(2 * np.pi * 500 * t)

        ogg_buf = io.BytesIO()
        sf.write(ogg_buf, samples, sr, format="OGG", subtype="VORBIS")
        ogg_bytes = ogg_buf.getvalue()
        mogg_bytes = struct.pack("<II", 0x0A, 16) + b"\x00" * 8 + ogg_bytes

        dta = b'(test (name "Test Song") (artist "Demo") (song (tracks ((drum (0 1)) (guitar (2 3))))))'
        fake_mid = b"MThd\x00\x00\x00\x06\x00\x01\x00\x01\x00\xc0MTrk\x00\x00\x00\x04\x00\xff\x2f\x00"

        con_bytes = _build_synthetic_con_package(
            [("songs.dta", dta), ("test.mid", fake_mid), ("test.mogg", mogg_bytes)]
        )
        extracted = extract_con_song_package(con_bytes)
        self.assertEqual(extracted["metadata"]["name"], "Test Song")
        self.assertEqual(extracted["midi_bytes"], fake_mid)

        tmp_dir = tempfile.mkdtemp(prefix="con_test_")
        try:
            out_dir = os.path.join(tmp_dir, "out")
            master_path = os.path.join(tmp_dir, "in", "master.ogg")
            stems = materialize_con_audio_stems(
                extracted["audio_bytes"],
                extracted["metadata"]["tracks"],
                None,
                out_dir,
                master_path,
            )
            self.assertIn("song", stems)
            self.assertIn("drums", stems)
            self.assertIn("guitar", stems)
            self.assertIn("backing", stems)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "song.ogg")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "guitar.wav")))
            self.assertTrue(os.path.exists(master_path))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_encrypted_mogg_and_invalid_con_raise_clear_errors(self) -> None:
        encrypted_mogg = struct.pack("<II", 0x0B, 16) + b"\x00" * 32
        with self.assertRaises(ValueError):
            extract_mogg_ogg_slice(encrypted_mogg)

        with self.assertRaises(ValueError):
            extract_con_song_package(b"NOT_A_CON_FILE" * 100)

    def test_import_con_endpoint_requires_authentication(self) -> None:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/audio/import-con",
            files={"file": ("song_con", b"CON " + b"\x00" * 64, "application/octet-stream")},
        )
        self.assertEqual(resp.status_code, 401)

    def test_authenticated_con_upload_creates_audio_and_job(self) -> None:
        audio = io.BytesIO()
        sf.write(audio, np.zeros((800, 2)), 8000, format="WAV")
        package = _build_synthetic_con_package([
            ("songs.dta", b'(demo (name "Demo"))'),
            ("notes.chart", b"[Song]\n{\n}"),
            ("song.wav", audio.getvalue()),
        ])
        user = User(id=uuid4(), email_verified=True)
        db = MagicMock(spec=AsyncSession)
        overrides = {get_current_user: lambda: user, get_db: lambda: db}
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            with patch.dict(app.dependency_overrides, overrides), TestClient(app) as client:
                response = client.post("/api/v1/audio/import-con", files={"file": ("demo.con", package)})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            asset, job = [call.args[0] for call in db.add.call_args_list]
            self.assertEqual((asset.owner_id, job.owner_id), (user.id, user.id))
            self.assertEqual(asset.id, UUID(result["master_asset_id"]))
            self.assertEqual(job.id, UUID(result["job_id"]))
            self.assertTrue(os.path.isfile(asset.s3_key))
            self.assertIn("song", result["stems"])
            db.commit.assert_awaited_once()

    def test_unexpected_import_error_is_readable_from_the_editor(self) -> None:
        origin = "http://localhost:3300"
        overrides = {get_current_user: lambda: User(id=uuid4(), email_verified=True), get_db: lambda: None}
        package = _build_synthetic_con_package([("notes.chart", b"[Song]")])
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            with (
                patch.dict(app.dependency_overrides, overrides),
                patch("app.api.v1.audio.extract_con_song_package", side_effect=RuntimeError("test error")),
                TestClient(app) as client,
            ):
                response = client.post(
                    "/api/v1/audio/import-con",
                    files={"file": ("demo.con", package)},
                    headers={"Origin": origin, "X-Request-ID": "con-test"},
                )
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.headers["access-control-allow-origin"], origin)
        self.assertEqual(response.headers["x-request-id"], "con-test")
        self.assertEqual(response.json(), {"detail": "Internal server error"})


if __name__ == "__main__":
    unittest.main()
