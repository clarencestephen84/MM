"""Azure AI Speech text-to-speech for vocal generation.

Plain REST client (httpx, no Azure SDK) so MM stays portable across OSes.
This is an OPTIONAL cloud voice engine; local XTTS v2 remains the default.
Requires AZURE_SPEECH_KEY and AZURE_SPEECH_REGION (and optionally
AZURE_SPEECH_VOICE, default en-US-Bree:DragonHDLatestNeural) in .env;
see backend/config.py and .env.example. Dragon HD voices are only served in
some regions (eastus, eastus2, westus2, westeurope, southeastasia, ...).

REST surface (learn.microsoft.com → Speech service → REST text-to-speech):
  POST https://{region}.tts.speech.microsoft.com/cognitiveservices/v1
  GET  https://{region}.tts.speech.microsoft.com/tts/cognitiveservices/voices/list
Auth header: Ocp-Apim-Subscription-Key. Body: SSML.
"""

import hashlib
import logging
from typing import Optional

import httpx

from backend.config import settings

log = logging.getLogger(__name__)

TTS_PATH = "/cognitiveservices/v1"
VOICES_PATH = "/tts/cognitiveservices/voices/list"
DEFAULT_TIMEOUT = 60.0

# 24 kHz for drafts, 48 kHz (high-fidelity model) for renders. Both are
# non-streaming RIFF formats from the documented X-Microsoft-OutputFormat list.
OUTPUT_FORMAT_DRAFT = "riff-24khz-16bit-mono-pcm"
OUTPUT_FORMAT_RENDER = "riff-48khz-16bit-mono-pcm"

USER_AGENT = "MM"


# ─── Curated voice catalog (hip-hop / rap friendly) ─────────────────────────
# Keys are used by the frontend picker; `id` values are Azure voice short
# names. synthesize() also accepts a raw Azure short name directly.

AZURE_VOICES = {
    # Male voices
    "davis": {
        "id": "en-US-DavisNeural",
        "name": "Davis",
        "gender": "male",
        "desc": "Deep, authoritative",
    },
    "guy": {
        "id": "en-US-GuyNeural",
        "name": "Guy",
        "gender": "male",
        "desc": "Natural, smooth",
    },
    "jason": {
        "id": "en-US-JasonNeural",
        "name": "Jason",
        "gender": "male",
        "desc": "Young, energetic",
    },
    "tony": {
        "id": "en-US-TonyNeural",
        "name": "Tony",
        "gender": "male",
        "desc": "Casual, conversational",
    },
    "brandon": {
        "id": "en-US-BrandonNeural",
        "name": "Brandon",
        "gender": "male",
        "desc": "Warm, expressive",
    },
    # Female voices
    "bree": {
        "id": "en-US-Bree:DragonHDLatestNeural",
        "name": "Bree (Dragon HD)",
        "gender": "female",
        "desc": "High-definition LLM neural voice",
    },
    "jenny": {
        "id": "en-US-JennyNeural",
        "name": "Jenny",
        "gender": "female",
        "desc": "Warm, clear",
    },
    "aria": {
        "id": "en-US-AriaNeural",
        "name": "Aria",
        "gender": "female",
        "desc": "Expressive, versatile",
    },
    "sara": {
        "id": "en-US-SaraNeural",
        "name": "Sara",
        "gender": "female",
        "desc": "Friendly, bright",
    },
}


def is_available() -> bool:
    """Azure Speech is usable if we have a key."""
    return bool(settings.azure_speech_key)


def _base_url() -> str:
    return f"https://{settings.azure_speech_region}.tts.speech.microsoft.com"


def _tts_url() -> str:
    return _base_url() + TTS_PATH


def _voices_url() -> str:
    return _base_url() + VOICES_PATH


def _headers(output_format: str) -> dict:
    return {
        "Ocp-Apim-Subscription-Key": settings.azure_speech_key,
        "Content-Type": "application/ssml+xml",
        "X-Microsoft-OutputFormat": output_format,
        "User-Agent": USER_AGENT,
    }


def _xml_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def build_ssml(text: str, voice_id: str) -> str:
    """Wrap text in the SSML document Azure expects.

    The xml:lang locale is derived from the voice short name
    (en-US-Bree:DragonHDLatestNeural → en-US).
    """
    locale = "en-US"
    parts = voice_id.split("-")
    if len(parts) >= 2 and parts[0] and parts[1]:
        locale = f"{parts[0]}-{parts[1]}"
    return (
        "<speak version='1.0' "
        "xmlns='http://www.w3.org/2001/10/synthesis' "
        f"xml:lang='{_xml_escape(locale)}'>"
        f"<voice name='{_xml_escape(voice_id)}'>{_xml_escape(text)}</voice>"
        "</speak>"
    )


def resolve_voice(voice: Optional[str]) -> str:
    """Map a picker key (or raw Azure short name) to an Azure voice id."""
    if not voice:
        return settings.azure_speech_voice
    entry = AZURE_VOICES.get(voice)
    if entry:
        return entry["id"]
    # Already a raw Azure voice short name — pass it through.
    return voice


def _curated() -> list[dict]:
    catalog = [{"key": k, **v} for k, v in AZURE_VOICES.items()]
    default_id = settings.azure_speech_voice
    if default_id and not any(v["id"] == default_id for v in catalog):
        catalog.insert(0, {
            "key": default_id, "id": default_id, "name": default_id,
            "gender": "unknown", "desc": "Configured default (AZURE_SPEECH_VOICE)",
        })
    return catalog


def list_voices(locale_prefix: str = "en-US") -> list[dict]:
    """Return the voice catalog for the picker.

    Always starts with the curated hip-hop-friendly catalog (plus the
    configured default voice). When a key is configured, the live Azure
    voices list for the region is appended, filtered to `locale_prefix`
    (the full list is several hundred voices). Any live-list error falls back
    to the curated catalog.
    """
    catalog = _curated()
    if not is_available():
        return catalog

    try:
        r = httpx.get(
            _voices_url(),
            headers={"Ocp-Apim-Subscription-Key": settings.azure_speech_key,
                     "User-Agent": USER_AGENT},
            timeout=DEFAULT_TIMEOUT,
        )
        r.raise_for_status()
        entries = r.json()
    except (httpx.HTTPError, ValueError) as e:
        log.warning(f"Azure list_voices failed, using curated catalog: {e}")
        return catalog

    known = {v["id"] for v in catalog}
    for entry in entries if isinstance(entries, list) else []:
        short_name = entry.get("ShortName") or ""
        if not short_name or short_name in known:
            continue
        if locale_prefix and not (entry.get("Locale") or short_name).startswith(locale_prefix):
            continue
        known.add(short_name)
        catalog.append({
            "key": short_name,          # Azure short name doubles as the key
            "id": short_name,
            "name": entry.get("LocalName") or entry.get("DisplayName") or short_name,
            "gender": (entry.get("Gender") or "unknown").lower(),
            "desc": entry.get("VoiceType") or entry.get("LocaleName") or "",
        })
    return catalog


def synthesize(
    text: str,
    voice_key: Optional[str] = None,
    quality: str = "draft",
) -> str:
    """Generate vocals from text using Azure AI Speech (REST).

    `voice_key` is a picker key (e.g. "davis") or a raw Azure voice short
    name; defaults to settings.azure_speech_voice. Returns path to the
    generated WAV file. Caches by (text, voice, output format) so the same
    lyric on the same voice doesn't burn fresh credits.
    """
    if not is_available():
        raise RuntimeError("Azure Speech key not configured (AZURE_SPEECH_KEY)")

    voice_id = resolve_voice(voice_key)
    output_format = (
        OUTPUT_FORMAT_RENDER if quality == "render" else OUTPUT_FORMAT_DRAFT
    )

    # Content-addressed cache key
    digest = hashlib.md5(
        f"{text}|{voice_id}|{output_format}".encode()
    ).hexdigest()[:12]
    out_path = settings.vocals_dir / f"azure_{digest}.wav"
    if out_path.exists():
        log.info(f"Azure TTS cache hit: {out_path.name}")
        return str(out_path)

    ssml = build_ssml(text, voice_id)
    log.info(
        f"Azure TTS: voice={voice_id} format={output_format} chars={len(text)}"
    )
    with httpx.Client(timeout=DEFAULT_TIMEOUT) as client:
        r = client.post(_tts_url(), headers=_headers(output_format), content=ssml.encode("utf-8"))

    if r.status_code != 200:
        hint = {
            400: " (check the voice name; HD voices are only served in some regions)",
            401: " (check AZURE_SPEECH_KEY and that AZURE_SPEECH_REGION matches the resource)",
            429: " (rate limit or quota exceeded)",
        }.get(r.status_code, "")
        raise RuntimeError(
            f"Azure TTS failed: {r.status_code}{hint} {r.text[:200]}"
        )
    if not r.content.startswith(b"RIFF"):
        raise RuntimeError("Azure TTS returned a non-WAV response")

    # The response is a RIFF/WAVE file — write it straight to disk.
    out_path.write_bytes(r.content)

    log.info(f"Azure TTS: wrote {out_path.name} ({out_path.stat().st_size} bytes)")
    return str(out_path)
