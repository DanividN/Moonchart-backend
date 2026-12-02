import unittest
from types import SimpleNamespace
import uuid

from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api.v1.audio import _assert_job_ownership, validate_audio_magic_bytes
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

        # bcrypt 5.0 rejects >72-byte inputs unless truncated safely in security.py
        long_password = "a" * 100
        long_hash = get_password_hash(long_password)
        self.assertTrue(verify_password(long_password, long_hash))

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


if __name__ == "__main__":
    unittest.main()
