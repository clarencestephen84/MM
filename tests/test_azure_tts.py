"""Mocked-HTTP unit tests for the Azure AI Speech REST client.

No real key or network: httpx calls go through httpx.MockTransport.
Plain unittest so it runs with `python -m unittest tests.test_azure_tts`
as well as pytest.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from backend.config import settings
from backend.services import azure_tts_service as az

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 24


class AzureTTSTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.requests = []
        patches = [
            mock.patch.object(settings, "azure_speech_key", "test-key"),
            mock.patch.object(settings, "azure_speech_region", "westus2"),
            mock.patch.object(settings, "azure_speech_voice", "en-US-Bree:DragonHDLatestNeural"),
            mock.patch.object(type(settings), "vocals_dir", new_callable=mock.PropertyMock,
                              return_value=Path(self.tmp.name)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.tmp.cleanup)

    def _mock_http(self, status=200, body=WAV, json_body=None):
        def handler(request):
            self.requests.append(request)
            if json_body is not None:
                return httpx.Response(status, json=json_body)
            return httpx.Response(status, content=body)

        transport = httpx.MockTransport(handler)
        real_client = httpx.Client

        def client_factory(*args, **kwargs):
            kwargs.pop("transport", None)
            return real_client(*args, transport=transport, **kwargs)

        def get(url, **kwargs):
            with client_factory() as c:
                return c.get(url, **kwargs)

        for p in (mock.patch.object(az.httpx, "Client", client_factory),
                  mock.patch.object(az.httpx, "get", get)):
            p.start()
            self.addCleanup(p.stop)

    def test_synthesize_request_shape(self):
        self._mock_http()
        path = az.synthesize("Yo & <welcome>", quality="draft")
        self.assertEqual(Path(path).read_bytes(), WAV)
        req = self.requests[0]
        self.assertEqual(req.method, "POST")
        self.assertEqual(str(req.url), "https://westus2.tts.speech.microsoft.com/cognitiveservices/v1")
        self.assertEqual(req.headers["Ocp-Apim-Subscription-Key"], "test-key")
        self.assertEqual(req.headers["Content-Type"], "application/ssml+xml")
        self.assertEqual(req.headers["X-Microsoft-OutputFormat"], "riff-24khz-16bit-mono-pcm")
        self.assertTrue(req.headers["User-Agent"])
        body = req.content.decode()
        self.assertIn("xml:lang='en-US'", body)
        self.assertIn("name='en-US-Bree:DragonHDLatestNeural'", body)
        self.assertIn("Yo &amp; &lt;welcome&gt;", body)

    def test_render_quality_uses_48k_and_picker_key(self):
        self._mock_http()
        az.synthesize("bars", voice_key="davis", quality="render")
        req = self.requests[0]
        self.assertEqual(req.headers["X-Microsoft-OutputFormat"], "riff-48khz-16bit-mono-pcm")
        self.assertIn("name='en-US-DavisNeural'", req.content.decode())

    def test_raw_short_name_passthrough_and_cache(self):
        self._mock_http()
        p1 = az.synthesize("same", voice_key="en-GB-SoniaNeural")
        p2 = az.synthesize("same", voice_key="en-GB-SoniaNeural")
        self.assertEqual(p1, p2)
        self.assertEqual(len(self.requests), 1, "second call should hit the cache")
        self.assertIn("xml:lang='en-GB'", self.requests[0].content.decode())

    def test_error_status_raises_with_code(self):
        self._mock_http(status=401, body=b"Unauthorized")
        with self.assertRaises(RuntimeError) as cm:
            az.synthesize("x")
        self.assertIn("401", str(cm.exception))

    def test_non_wav_response_rejected(self):
        self._mock_http(body=b"<html>oops</html>")
        with self.assertRaises(RuntimeError):
            az.synthesize("x")

    def test_missing_key(self):
        with mock.patch.object(settings, "azure_speech_key", ""):
            self.assertFalse(az.is_available())
            with self.assertRaises(RuntimeError):
                az.synthesize("x")

    def test_quotes_escaped(self):
        ssml = az.build_ssml("it's \"loud\"", "en-US-JennyNeural")
        self.assertIn("it&apos;s &quot;loud&quot;", ssml)

    def test_list_voices_live_filtered(self):
        self._mock_http(json_body=[
            {"ShortName": "en-US-AvaNeural", "LocalName": "Ava", "Gender": "Female",
             "Locale": "en-US", "VoiceType": "Neural"},
            {"ShortName": "de-DE-ConradNeural", "LocalName": "Conrad", "Gender": "Male",
             "Locale": "de-DE"},
            {"ShortName": "en-US-DavisNeural", "Locale": "en-US"},  # dup of curated
        ])
        voices = az.list_voices()
        req = self.requests[0]
        self.assertEqual(str(req.url),
                         "https://westus2.tts.speech.microsoft.com/tts/cognitiveservices/voices/list")
        self.assertEqual(req.headers["Ocp-Apim-Subscription-Key"], "test-key")
        ids = [v["id"] for v in voices]
        self.assertIn("en-US-AvaNeural", ids)
        self.assertNotIn("de-DE-ConradNeural", ids)
        self.assertEqual(ids.count("en-US-DavisNeural"), 1)
        self.assertIn("en-US-Bree:DragonHDLatestNeural", ids)

    def test_list_voices_falls_back_on_error(self):
        self._mock_http(status=500, body=b"")
        voices = az.list_voices()
        self.assertEqual(len(voices), len(az.AZURE_VOICES))

    def test_list_voices_without_key_is_curated(self):
        with mock.patch.object(settings, "azure_speech_key", ""):
            voices = az.list_voices()
        self.assertEqual(self.requests, [])
        self.assertTrue(any(v["key"] == "bree" for v in voices))


class LegacySettingsTests(unittest.TestCase):
    def test_old_env_keys_ignored(self):
        from backend.config import Settings
        with mock.patch.dict("os.environ", {"REMOVED_ENGINE_API_KEY": "x"}):
            s = Settings(_env_file=None)
        self.assertEqual(s.azure_speech_voice, "en-US-Bree:DragonHDLatestNeural")


if __name__ == "__main__":
    unittest.main()
