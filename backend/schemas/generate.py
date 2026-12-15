from pydantic import BaseModel


class GenerateRequest(BaseModel):
    song_id: str
    prompt: str | None = None
    lyrics: str | None = None
    persona_id: str | None = None
    quality: str = "draft"  # "draft" = fast/rough, "render" = slow/clean
    section: str | None = None  # regenerate only this section (e.g. "hook", "verse_2")
    # Voice engine selection
    # "xtts" | "azure" | "recorded" | "described"; unknown engines fall back to XTTS
    voice_engine: str = "xtts"
    # Azure picker key ("davis", "bree") or voice short name
    # ("en-US-Bree:DragonHDLatestNeural"); None = AZURE_SPEECH_VOICE
    azure_voice: str | None = None
    voice_clip_path: str | None = None  # Path to uploaded voice recording for cloning
    voice_description: str | None = None  # Natural-language voice description
    # Style Mixers — stackable tags across era / instruments / energy
    style_tags: list[str] | None = None


class GenerateResponse(BaseModel):
    job_id: str
    song_id: str
    status: str
    quality: str = "draft"


class GenerateLyricsRequest(BaseModel):
    prompt: str
    genre: str = "hip_hop"
    mood: str = "chill"
    quality: str = "draft"
    # Style Mixers — stackable tags (era, instruments, energy) appended to the LLM prompt
    style_tags: list[str] | None = None


class RewriteRequest(BaseModel):
    song_id: str
    original_lyrics: str
    new_theme: str | None = None
    instruction: str | None = None
    section_label: str | None = None  # rewrite only this section
    quality: str = "draft"
