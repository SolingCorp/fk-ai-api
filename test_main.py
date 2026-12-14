import io
import json
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import main


class MainServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_clean_text_for_tts_strips_status_markers_and_markdown(self):
        raw = (
            "*(Fetching health records...)*\n\n"
            "*(Processing document: labs.pdf...)*\n\n"
            "## Summary\n"
            "- Your **LDL** is `95 mg/dL`.\n"
            "See [Full Report](https://example.com) for details."
        )
        cleaned = main.clean_text_for_tts(raw)
        self.assertNotIn("Fetching health records", cleaned)
        self.assertNotIn("Processing document", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertIn("Summary", cleaned)
        self.assertIn("Your LDL is 95 mg/dL.", cleaned)
        self.assertIn("See Full Report for details.", cleaned)

    def test_normalize_audio_upload(self):
        mime, name = main.normalize_audio_upload("audio/webm;codecs=opus", "blob")
        self.assertEqual(mime, "audio/webm")
        self.assertEqual(name, "voice-note.webm")

        mime2, name2 = main.normalize_audio_upload("audio/mp4", "recording.m4a")
        self.assertEqual(mime2, "audio/mp4")
        self.assertEqual(name2, "voice-note.m4a")

    def test_pcm_to_wav_produces_valid_wav_header(self):
        pcm = b"\x00\x00" * 100
        wav_bytes = main.pcm_to_wav(pcm, "audio/L16;rate=24000")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 100)

    def test_voice_stream_endpoint_transcribes_streams_and_saves_audio(self):
        async def fake_stream(*args, **kwargs):
            yield SimpleNamespace(function_calls=None, text="Your blood pressure looks normal.")

        save_mock = AsyncMock()
        with (
            patch.object(main, "fetch_chat_context", AsyncMock(return_value=(42, []))),
            patch.object(main, "transcribe_audio", AsyncMock(return_value="How is my blood pressure?")),
            patch.object(main, "gemini_stream_chunks", side_effect=fake_stream),
            patch.object(main, "save_chat_interaction", save_mock),
        ):
            res = self.client.post(
                "/chat/voice/stream",
                headers={"Authorization": "Bearer test-token"},
                data={"conversation_id": "42", "duration": "4"},
                files={"audio": ("question.webm", b"fake-webm-bytes", "audio/webm;codecs=opus")},
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Conversation-ID"), "42")
        self.assertIn("Your blood pressure looks normal.", res.text)
        self.assertIn("[[TRANSCRIPT:", res.text)

        transcript_line = [line for line in res.text.splitlines() if line.startswith("[[TRANSCRIPT:")][0]
        payload = json.loads(transcript_line[len("[[TRANSCRIPT:"):-2])
        self.assertEqual(payload["text"], "How is my blood pressure?")

        save_mock.assert_awaited_once()
        kwargs = save_mock.call_args.kwargs
        self.assertEqual(kwargs["conversation_id"], 42)
        self.assertEqual(kwargs["user_message"], "How is my blood pressure?")
        self.assertEqual(kwargs["assistant_message"], "Your blood pressure looks normal.")
        self.assertEqual(kwargs["message_type"], "voice")
        self.assertEqual(kwargs["audio_bytes"], b"fake-webm-bytes")
        self.assertEqual(kwargs["audio_mime_type"], "audio/webm")
        self.assertEqual(kwargs["audio_duration"], 4)

    def test_shared_voice_stream_endpoint_passes_access_key_and_saves(self):
        async def fake_stream(*args, **kwargs):
            yield SimpleNamespace(function_calls=None, text="Shared records show normal glucose.")

        save_mock = AsyncMock()
        with (
            patch.object(main, "fetch_chat_context", AsyncMock(return_value=(99, []))),
            patch.object(main, "transcribe_audio", AsyncMock(return_value="How is their glucose?")),
            patch.object(main, "gemini_stream_chunks", side_effect=fake_stream),
            patch.object(main, "save_chat_interaction", save_mock),
        ):
            res = self.client.post(
                "/chat/shared/voice/stream",
                headers={"Authorization": "Bearer test-token"},
                data={"access_key": "abc-key", "duration": "3"},
                files={"audio": ("q.m4a", b"fake-m4a-bytes", "audio/mp4")},
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Conversation-ID"), "99")
        self.assertIn("Shared records show normal glucose.", res.text)
        save_mock.assert_awaited_once()
        self.assertIn("/record_access/view/abc-key/ai/save", save_mock.call_args.kwargs["save_url"])

    def test_tts_endpoint_returns_wav_audio(self):
        fake_wav = main.pcm_to_wav(b"\x00\x00" * 20, "audio/L16;rate=24000")
        with patch.object(main, "synthesize_speech", AsyncMock(return_value=(fake_wav, "audio/wav"))) as synth_mock:
            res = self.client.post(
                "/chat/tts",
                headers={"Authorization": "Bearer test-token"},
                json={"text": "*(Fetching health records...)*\n\n**All good!**"},
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("content-type"), "audio/wav")
        self.assertEqual(res.content, fake_wav)
        synth_mock.assert_awaited_once_with("All good!", main.GEMINI_TTS_VOICE)

    def test_tts_endpoint_rejects_empty_speakable_text(self):
        res = self.client.post(
            "/chat/tts",
            headers={"Authorization": "Bearer test-token"},
            json={"text": "*(Fetching health records...)*"},
        )
        self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
