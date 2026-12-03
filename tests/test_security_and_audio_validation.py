import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import uuid

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.v1.audio import (
    _assert_job_ownership,
    _resolve_asset_path,
    validate_audio_magic_bytes,
    validate_storage_path,
)
from app.core.security import get_password_hash, verify_password
from app.main import app
from app.modules.users.schemas import UserCreate


class SecurityAndValidationTests(unittest.TestCase):
    def test_password_hashing_and_long_password_support(self):
        plain = "S3cur3P@ssword!"
        hashed = get_password_hash(plain)
        self.assertNotEqual(hashed, plain)
        self.assertTrue(verify_password(plain, hashed))
        self.assertFalse(verify_password("WrongPassword!", hashed))

        # Passwords with identical first 72 bytes must remain distinct.
        long_password = "a" * 100
        long_hash = get_password_hash(long_password)
        self.assertTrue(verify_password(long_password, long_hash))
        self.assertFalse(verify_password("a" * 99 + "b", long_hash))

    def test_user_create_prevents_mass_assignment_and_short_passwords(self):
        with self.assertRaises(ValidationError):
            UserCreate(email="user@example.com", password="short")

        user = UserCreate(
            email="user@example.com",
            password="validpassword123",
            role="admin",
            is_active=False,
        )
        dumped = user.model_dump()
        self.assertEqual(dumped, {"email": "user@example.com", "password": "validpassword123"})

    def test_validate_audio_magic_bytes(self):
        self.assertTrue(validate_audio_magic_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt "))
        self.assertTrue(validate_audio_magic_bytes(b"ID3\x03\x00\x00\x00"))
        self.assertTrue(validate_audio_magic_bytes(b"\xff\xfb\x90\x00"))
        self.assertTrue(validate_audio_magic_bytes(b"OggS\x00\x02"))
        self.assertTrue(validate_audio_magic_bytes(b"fLaC\x00\x00\x00\x22"))
        self.assertTrue(validate_audio_magic_bytes(b"\x00\x00\x00\x20ftypM4A "))

        self.assertFalse(validate_audio_magic_bytes(b"MZ\x90\x00"))
        self.assertFalse(validate_audio_magic_bytes(b"<html><body>hi</body></html>"))
        self.assertFalse(validate_audio_magic_bytes(b"abc"))

    def test_protected_endpoints_require_authentication(self):
        job_id = "00000000-0000-0000-0000-000000000000"
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/v1/projects/").status_code, 401)
            self.assertEqual(
                client.post(
                    "/api/v1/audio/upload",
                    files={"file": ("song.wav", b"RIFF\x00\x00\x00\x00WAVEfmt ", "audio/wav")},
                ).status_code,
                401,
            )
            self.assertEqual(
                client.post(
                    "/api/v1/audio/process",
                    json={"job_type": "midi_generation:guitar", "master_asset_id": job_id},
                ).status_code,
                401,
            )
            self.assertEqual(client.get(f"/api/v1/audio/jobs/{job_id}").status_code, 401)
            self.assertEqual(client.get(f"/api/v1/audio/download/stem/{job_id}/song").status_code, 401)

    def test_request_id_middleware_propagates_and_generates_header(self):
        with TestClient(app) as client:
            res_custom = client.get("/api/v1/openapi.json", headers={"X-Request-ID": "trace-block3-123"})
            self.assertEqual(res_custom.status_code, 200)
            self.assertEqual(res_custom.headers.get("X-Request-ID"), "trace-block3-123")

            res_auto = client.get("/api/v1/openapi.json")
            self.assertEqual(res_auto.status_code, 200)
            generated_id = res_auto.headers.get("X-Request-ID")
            self.assertTrue(generated_id)
            uuid.UUID(generated_id)

    def test_strict_owner_idor_blocks_unowned_or_foreign_job(self):
        owner = SimpleNamespace(id=uuid.uuid4())
        other_id = uuid.uuid4()

        own_job = SimpleNamespace(owner_id=owner.id)
        self.assertIs(_assert_job_ownership(own_job, owner), own_job)

        for bad_owner_id in (None, other_id):
            foreign_job = SimpleNamespace(owner_id=bad_owner_id)
            with self.assertRaises(HTTPException) as ctx:
                _assert_job_ownership(foreign_job, owner)
            self.assertEqual(ctx.exception.status_code, 403)

    def test_validate_storage_path_blocks_traversal_and_external_paths(self):
        for bad_path in ("", "../.env", "storage", "storage/../app/main.py", "/etc/passwd", "C:\\Windows\\System32\\cmd.exe"):
            with self.assertRaises(HTTPException) as ctx:
                validate_storage_path(bad_path)
            self.assertEqual(ctx.exception.status_code, 400)

        safe = validate_storage_path(os.path.join("storage", "input", "song_123.wav"))
        self.assertTrue(safe.startswith(os.path.realpath("storage")))

    def test_resolve_asset_path_rejects_missing_asset_and_cross_project_without_fallback(self):
        owner = SimpleNamespace(id=uuid.uuid4())
        proj_a = uuid.uuid4()
        proj_b = uuid.uuid4()
        missing_id = uuid.uuid4()

        # Requested asset points to nonexistent file -> 404 (no fallback to user's other songs)
        missing_asset = SimpleNamespace(
            id=missing_id,
            owner_id=owner.id,
            project_id=proj_a,
            asset_type="master_track",
            s3_key=os.path.join("storage", "input", f"does_not_exist_{missing_id}.wav"),
        )
        db = MagicMock()
        db.get = AsyncMock(return_value=missing_asset)

        with self.assertRaises(HTTPException) as ctx_missing:
            asyncio.run(_resolve_asset_path(db, owner, missing_id, "master_track", project_id=proj_a))
        self.assertEqual(ctx_missing.exception.status_code, 404)

        # Asset belonging to Project A requested while processing Project B -> 403
        with self.assertRaises(HTTPException) as ctx_cross:
            asyncio.run(_resolve_asset_path(db, owner, missing_id, "master_track", project_id=proj_b))
        self.assertEqual(ctx_cross.exception.status_code, 403)

        # Unscoped request with no project_id & no asset_id returns None (no cross-project lookup)
        res_unscoped = asyncio.run(_resolve_asset_path(db, owner, None, "master_track", project_id=None))
        self.assertIsNone(res_unscoped)

    def test_worker_fails_explicitly_when_master_audio_missing(self):
        from app.modules.audio_processor.tasks import process_audio_asset

        fake_job_id = str(uuid.uuid4())
        with patch("app.modules.audio_processor.tasks.update_job_status", new_callable=AsyncMock) as mock_update:
            with self.assertRaises(FileNotFoundError):
                process_audio_asset.run(
                    fake_job_id,
                    None,
                    "storage/input/missing.wav",
                    "midi_generation:guitar",
                    {"master_path": "storage/input/nonexistent_track_xyz.wav"},
                )
            # Second status update marks job as failed
            statuses = [call.args[1] for call in mock_update.call_args_list]
            self.assertIn("failed", statuses)

    def test_manual_audio_assets_registration_endpoint_is_removed(self):
        client = TestClient(app)
        resp = client.post(
            "/api/v1/audio/assets",
            json={"asset_type": "master", "s3_key": "storage/input/other_user.mp3"},
        )
        self.assertIn(resp.status_code, (404, 405))


if __name__ == "__main__":
    unittest.main()
