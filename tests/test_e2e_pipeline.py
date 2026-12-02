import io
import os
import time
import unittest
import uuid

import httpx
import numpy as np
import soundfile as sf


def _build_synthetic_wav_bytes(duration_sec: float = 1.5, sr: int = 44100) -> bytes:
    """Generates a deterministic synthetic WAV audio buffer with periodic guitar-like transients."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    signal = 0.08 * np.sin(2 * np.pi * 220.0 * t)
    for beat_sec in (0.25, 0.55, 0.85, 1.15):
        idx = int(beat_sec * sr)
        burst_len = min(int(0.08 * sr), len(signal) - idx)
        if burst_len > 0:
            env = np.exp(-np.linspace(0, 6, burst_len))
            signal[idx : idx + burst_len] += 0.65 * env * np.sin(2 * np.pi * 440.0 * t[:burst_len])

    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@unittest.skipUnless(
    os.getenv("RUN_LIVE_E2E") == "1",
    "Set RUN_LIVE_E2E=1 with FastAPI, Celery, PostgreSQL and Redis running to execute live E2E tests.",
)
class LiveStackE2EPipelineTests(unittest.TestCase):
    base_url = os.getenv("E2E_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

    def test_full_auth_project_audio_celery_and_idor_flow(self):
        run_id = uuid.uuid4().hex[:10]
        user_a_email = f"e2e_a_{run_id}@example.com"
        user_b_email = f"e2e_b_{run_id}@example.com"
        password = "StrongE2EPassword!123"

        with httpx.Client(base_url=self.base_url, timeout=30.0) as client:
            # 1. Health & X-Request-ID propagation
            health = client.get("/health", headers={"X-Request-ID": f"e2e-{run_id}"})
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.headers.get("X-Request-ID"), f"e2e-{run_id}")
            health_json = health.json()
            self.assertTrue(health_json["database"], f"DB not ready: {health_json}")
            self.assertTrue(health_json["celery_ready"], f"Celery not ready: {health_json}")

            # 2. Unauthenticated access must return 401
            self.assertEqual(client.get("/api/v1/projects/").status_code, 401)

            # 3. Register + Login User A
            reg_a = client.post(
                "/api/v1/users/register",
                json={"email": user_a_email, "password": password, "role": "admin"},
            )
            self.assertEqual(reg_a.status_code, 200, reg_a.text)
            self.assertEqual(reg_a.json()["role"], "user")

            login_a = client.post(
                "/api/v1/users/login",
                data={"username": user_a_email, "password": password},
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            self.assertEqual(login_a.status_code, 200, login_a.text)
            token_a = login_a.json()["access_token"]
            headers_a = {"Authorization": f"Bearer {token_a}"}

            me_a = client.get("/api/v1/users/me", headers=headers_a)
            self.assertEqual(me_a.status_code, 200)
            self.assertEqual(me_a.json()["email"], user_a_email)

            # 4. Create, list, update cloud project in PostgreSQL
            created_proj = client.post(
                "/api/v1/projects/",
                headers=headers_a,
                json={
                    "title": f"E2E Song {run_id}",
                    "artist": "Test Artist",
                    "bpm_base": 128.0,
                    "chart_data": {
                        "version": 1,
                        "notes": [
                            {
                                "id": "n-seed",
                                "tick": 192,
                                "lane": 0,
                                "duration": 0,
                                "difficulty": "expert",
                                "instrument": "guitar",
                                "type": "strum",
                            }
                        ],
                        "bpms": [{"tick": 0, "bpm": 128}],
                        "ticksPerBeat": 192,
                    },
                },
            )
            self.assertEqual(created_proj.status_code, 201, created_proj.text)
            project_id = created_proj.json()["id"]

            listed = client.get("/api/v1/projects/", headers=headers_a)
            self.assertEqual(listed.status_code, 200)
            self.assertTrue(any(p["id"] == project_id for p in listed.json()))

            updated_proj = client.put(
                f"/api/v1/projects/{project_id}",
                headers=headers_a,
                json={"title": f"E2E Song Updated {run_id}", "bpm_base": 135.0},
            )
            self.assertEqual(updated_proj.status_code, 200)
            self.assertEqual(updated_proj.json()["title"], f"E2E Song Updated {run_id}")

            # 5. Reject disguised executable uploaded as .wav (magic bytes check)
            bad_upload = client.post(
                f"/api/v1/audio/upload?project_id={project_id}",
                headers=headers_a,
                files={"file": ("fake.wav", b"MZ\x90\x00\x03\x00\x00\x00not_audio", "audio/wav")},
            )
            self.assertEqual(bad_upload.status_code, 400)

            # 6. Upload real synthetic master WAV and stem WAV
            wav_bytes = _build_synthetic_wav_bytes()
            master_up = client.post(
                f"/api/v1/audio/upload?project_id={project_id}",
                headers=headers_a,
                files={"file": ("master.wav", wav_bytes, "audio/wav")},
            )
            self.assertEqual(master_up.status_code, 200, master_up.text)
            master_id = master_up.json()["id"]

            stem_up = client.post(
                f"/api/v1/audio/upload-stem?project_id={project_id}",
                headers=headers_a,
                files={"file": ("guitar.wav", wav_bytes, "audio/wav")},
            )
            self.assertEqual(stem_up.status_code, 200, stem_up.text)
            stem_id = stem_up.json()["id"]

            # 7. Trigger Celery AI note generation job & poll until completed
            job_res = client.post(
                "/api/v1/audio/process",
                headers=headers_a,
                json={
                    "project_id": project_id,
                    "job_type": "midi_generation:guitar",
                    "master_asset_id": master_id,
                    "stem_asset_id": stem_id,
                    "options": {
                        "bpm": 135,
                        "ticks_per_beat": 192,
                        "difficulty": "expert",
                        "sensitivity": 80,
                        "is_isolated_stem": True,
                    },
                },
            )
            self.assertEqual(job_res.status_code, 200, job_res.text)
            job_id = job_res.json()["id"]

            deadline = time.monotonic() + 60.0
            final_job = None
            while time.monotonic() < deadline:
                poll = client.get(f"/api/v1/audio/jobs/{job_id}", headers=headers_a)
                self.assertEqual(poll.status_code, 200)
                payload = poll.json()
                if payload["status"] in ("completed", "failed"):
                    final_job = payload
                    break
                time.sleep(0.5)

            self.assertIsNotNone(final_job, "Celery job timed out before completing")
            self.assertEqual(final_job["status"], "completed", final_job)
            generated_notes = final_job["result_data"]["notes"]
            self.assertGreater(len(generated_notes), 0)

            # 8. Download generated MIDI, OGG song, and WAV stem
            midi_dl = client.get(f"/api/v1/audio/download/midi/{job_id}", headers=headers_a)
            self.assertEqual(midi_dl.status_code, 200)
            self.assertTrue(midi_dl.content.startswith(b"MThd"))

            song_dl = client.get(f"/api/v1/audio/download/stem/{job_id}/song", headers=headers_a)
            self.assertEqual(song_dl.status_code, 200)
            self.assertTrue(song_dl.content.startswith(b"OggS"))

            stem_dl = client.get(f"/api/v1/audio/download/stem/{job_id}/guitar", headers=headers_a)
            self.assertEqual(stem_dl.status_code, 200)
            self.assertTrue(stem_dl.content.startswith(b"RIFF"))

            # 9. Cross-user IDOR isolation checks (User B must receive 403)
            reg_b = client.post(
                "/api/v1/users/register",
                json={"email": user_b_email, "password": password},
            )
            self.assertEqual(reg_b.status_code, 200, reg_b.text)
            login_b = client.post(
                "/api/v1/users/login",
                data={"username": user_b_email, "password": password},
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            self.assertEqual(login_b.status_code, 200)
            headers_b = {"Authorization": f"Bearer {login_b.json()['access_token']}"}

            self.assertEqual(client.get(f"/api/v1/projects/{project_id}", headers=headers_b).status_code, 403)
            self.assertEqual(client.get(f"/api/v1/audio/jobs/{job_id}", headers=headers_b).status_code, 403)
            self.assertEqual(
                client.get(f"/api/v1/audio/download/stem/{job_id}/song", headers=headers_b).status_code,
                403,
            )

            # 10. Delete project & verify 404
            deleted = client.delete(f"/api/v1/projects/{project_id}", headers=headers_a)
            self.assertEqual(deleted.status_code, 204)
            self.assertEqual(client.get(f"/api/v1/projects/{project_id}", headers=headers_a).status_code, 404)


if __name__ == "__main__":
    unittest.main()
