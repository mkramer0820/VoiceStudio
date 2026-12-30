"""Fish Audio story board: staged drafts and the pre-submit plan.

A *draft* is local JSON (text chunks, a Fish voice per chunk, output options).
Saving, editing and planning a draft never contact Fish; rendering lives in
``story_jobs`` and only runs on an explicit, confirmed request.
"""
from __future__ import annotations

import dataclasses
import json
import os
import re
import time
import uuid
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import FishConfig, load_config

ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
VOICE_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
NARRATOR_KEY = "__narrator__"  # cast_models key for lines without a character tag


class StorySettings(BaseModel):
    """Output options for one render. ``None`` falls back to Settings / env."""

    model: Optional[str] = Field(None, max_length=64)
    format: Optional[Literal["wav", "pcm", "mp3", "opus"]] = None
    sample_rate: Optional[int] = Field(None, ge=8000, le=96000)
    mp3_bitrate: Optional[Literal[64, 128, 192]] = None
    latency: Optional[Literal["normal", "balanced"]] = None
    normalize: Optional[bool] = None
    temperature: Optional[float] = Field(None, ge=0.0, le=1.0)
    top_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    chunk_length: Optional[int] = Field(None, ge=100, le=300)
    opus_bitrate: Optional[int] = Field(None, ge=-1000, le=512000)
    repetition_penalty: Optional[float] = Field(None, ge=0.5, le=2.0)
    max_new_tokens: Optional[int] = Field(None, ge=64, le=8192)
    min_chunk_length: Optional[int] = Field(None, ge=0, le=300)
    condition_on_previous_chunks: Optional[bool] = None
    early_stop_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    speed: float = Field(1.0, ge=0.5, le=2.0)
    volume: Optional[float] = Field(None, ge=-30.0, le=30.0)
    normalize_loudness: Optional[bool] = None
    language: Optional[str] = Field(None, max_length=35, pattern=r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")
    max_concurrency: Optional[int] = Field(None, ge=1, le=8)
    default_voice: Optional[str] = Field(None, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    # Off (single or unset): one Fish call per line. On (multi): lines are grouped into
    # speaker-tagged calls so Fish handles the speaker changes (S2 models).
    request_mode: Optional[Literal["single", "multi"]] = None
    minimal_request: bool = False
    pause_ms: int = Field(350, ge=0, le=5000)  # silence between chunks in the joined file
    join: bool = True


class SavedSettings(StorySettings):
    """Defaults the user saves to Settings (every field optional; ``null`` clears it)."""

    output_dir: Optional[str] = Field(None, max_length=400)


class Chunk(BaseModel):
    id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,40}$")
    text: str = Field(..., max_length=20000)
    voice: Optional[str] = Field(None, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    speaker: Optional[str] = Field(None, max_length=64)  # [Name] tag this line came from
    model: Optional[str] = Field(None, pattern=r"^[A-Za-z0-9_.-]{1,64}$")  # a Fish model for this line only (wins over the character's)
    effect: Optional[str] = Field(None, max_length=24)  # a voice effect (engines/qwen3_studio/effects.py) for this line only


class Draft(BaseModel):
    title: str = Field("Untitled story", max_length=120)
    chunks: list[Chunk] = Field(default_factory=list, max_length=3000)
    voices: dict[str, str] = Field(default_factory=dict, max_length=300)  # voice id -> display name
    cast: dict[str, str] = Field(default_factory=dict, max_length=300)  # speaker name -> voice id
    # speaker name (or NARRATOR_KEY for untagged lines) -> Fish model, e.g. the narrator on s2.1-pro and the characters on drama-3.
    # Empty = every line uses the story's model (settings.model, Settings, env).
    cast_models: dict[str, Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]] = Field(default_factory=dict, max_length=300)
    # speaker name (or NARRATOR_KEY) -> voice effect id, applied with ffmpeg to the audio Fish returns (the narrator clean, an inner voice processed).
    cast_effects: dict[str, str] = Field(default_factory=dict, max_length=300)
    settings: StorySettings = Field(default_factory=StorySettings)


class _Prosody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    speed: Optional[float] = Field(None, ge=0.5, le=2.0)
    volume: Optional[float] = Field(None, ge=-30.0, le=30.0)
    normalize_loudness: Optional[bool] = None


class _PronunciationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(..., min_length=1, max_length=256)
    value: str = Field(..., min_length=1, max_length=1024)
    type: Literal["phoneme", "alias"] = "phoneme"
    case_sensitive: bool = False


class _PronunciationDictionary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[_PronunciationItem] = Field(..., max_length=5000)


class TTSRequest(BaseModel):
    """The JSON body of ``POST /v1/tts``. ``extra="forbid"`` catches a misspelt field."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., min_length=1, max_length=20000)
    reference_id: Optional[
        Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
        | list[Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]]
    ] = None
    format: Literal["wav", "pcm", "mp3", "opus"]
    sample_rate: Optional[int] = Field(None, ge=8000, le=96000)
    mp3_bitrate: Optional[Literal[64, 128, 192]] = None
    opus_bitrate: Optional[int] = Field(None, ge=-1000, le=512000)
    latency: Optional[Literal["normal", "balanced"]] = None
    normalize: Optional[bool] = None
    temperature: Optional[float] = Field(None, ge=0.0, le=1.0)
    top_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    chunk_length: Optional[int] = Field(None, ge=100, le=300)
    repetition_penalty: Optional[float] = Field(None, ge=0.5, le=2.0)
    max_new_tokens: Optional[int] = Field(None, ge=64, le=8192)
    min_chunk_length: Optional[int] = Field(None, ge=0, le=300)
    condition_on_previous_chunks: Optional[bool] = None
    early_stop_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    prosody: Optional[_Prosody] = None
    pronunciation_dictionary: Optional[list[_PronunciationDictionary]] = Field(None, max_length=3)
    language: Optional[str] = Field(None, max_length=35, pattern=r"^[A-Za-z0-9_-]+$")


def check_request(body: dict) -> list[str]:
    """Schema problems in one request body (empty = it will be accepted by the schema)."""
    try:
        TTSRequest.model_validate(body)
    except ValidationError as exc:
        return [f"{'.'.join(str(p) for p in e['loc']) or 'body'}: {e['msg']}" for e in exc.errors()]
    return []


def model_for(chunk: "Chunk", draft: "Draft", default_model: str) -> str:
    """The Fish model one line is spoken with: its own, else its character's (the narrator's for an untagged line), else the story's."""
    return (chunk.model
            or draft.cast_models.get(chunk.speaker if chunk.speaker else NARRATOR_KEY)
            or default_model)


def spoken_and_effect(chunk: "Chunk", draft: "Draft") -> tuple[str, Optional[str]]:
    """(the text Fish should speak, the effect to put on its audio). ``{Internal}``-style tags are removed from the text (Fish never sees them;
    Fish's own ``[tags]`` are left exactly as written); the effect is the tag's, else the line's, else its character's (the narrator's for an
    untagged line), else None."""
    from engines.qwen3_studio import effects

    clean, tag, _unknown = effects.extract_tags(chunk.text)
    fx = tag or chunk.effect or draft.cast_effects.get(chunk.speaker if chunk.speaker else NARRATOR_KEY) or None
    return clean, (None if fx in (None, "", "none") else fx)


def effective_config(settings: StorySettings) -> FishConfig:
    """Saved/env defaults with this story's non-null options applied on top."""
    over = {k: v for k, v in settings.model_dump().items()
            if v is not None and k in {f.name for f in dataclasses.fields(FishConfig)}}
    over.pop("speed", None)
    return dataclasses.replace(load_config(), **over)


# ── draft store (local files; no network) ──
def _store_dir() -> str:
    from core.config import DATA_DIR

    path = os.path.join(DATA_DIR, "fish_stories")
    os.makedirs(path, exist_ok=True)
    return path


def new_draft_id() -> str:
    return uuid.uuid4().hex[:12]


def _draft_path(draft_id: str) -> str:
    if not ID_RE.match(draft_id):
        raise ValueError("invalid draft id")
    return os.path.join(_store_dir(), f"{draft_id}.json")


def save_draft(draft_id: str, draft: Draft) -> dict:
    payload = draft.model_dump()
    payload["id"] = draft_id
    payload["updated_at"] = time.time()
    tmp = _draft_path(draft_id) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    os.replace(tmp, _draft_path(draft_id))
    return payload


def load_draft(draft_id: str) -> Optional[dict]:
    try:
        with open(_draft_path(draft_id), encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def delete_draft(draft_id: str) -> bool:
    try:
        os.remove(_draft_path(draft_id))
        return True
    except FileNotFoundError:
        return False


def list_drafts() -> list[dict]:
    out = []
    for name in os.listdir(_store_dir()):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(_store_dir(), name), encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        out.append({"id": data.get("id"), "title": data.get("title", ""),
                    "chunks": len(data.get("chunks", [])), "updated_at": data.get("updated_at", 0)})
    return sorted(out, key=lambda d: d["updated_at"], reverse=True)


# ── plan: counts only, never touches the network ──
def plan(draft: Draft) -> dict:
    cfg = effective_config(draft.settings)
    default = draft.settings.default_voice or cfg.reference_id
    per_voice: dict[str, dict] = {}
    unassigned = empty = 0
    chars = nbytes = 0
    per_model: dict[str, int] = {}
    for c in draft.chunks:
        text = spoken_and_effect(c, draft)[0].strip()
        if not text:
            empty += 1
            continue
        used = model_for(c, draft, cfg.model)
        per_model[used] = per_model.get(used, 0) + 1
        chars += len(text)
        nbytes += len(text.encode("utf-8"))
        mapped = draft.cast.get(c.speaker) if c.speaker else None
        voice = c.voice or mapped or default
        if not c.voice and not mapped:
            unassigned += 1
        key = voice or "(Fish default)"
        slot = per_voice.setdefault(key, {"chunks": 0, "chars": 0})
        slot["chunks"] += 1
        slot["chars"] += len(text)
    warnings = []
    if draft.settings.request_mode == "multi" and "s1" in (per_model or {cfg.model: 1}):
        warnings.append("multi_speaker_model")
    if unassigned and not default:
        warnings.append("unassigned_no_default")
    if empty:
        warnings.append("empty_chunks")
    return {
        "chunks": len(draft.chunks) - empty, "empty": empty, "chars": chars, "bytes": nbytes,
        "unassigned": unassigned, "voices": per_voice, "warnings": warnings,
        "model": cfg.model, "models": per_model, "format": cfg.format, "sample_rate": cfg.sample_rate,
        "max_concurrency": cfg.max_concurrency, "request_mode": draft.settings.request_mode,
    }


__all__ = ["Chunk", "Draft", "StorySettings", "SavedSettings", "effective_config", "plan", "TTSRequest", "check_request",
           "save_draft", "load_draft", "delete_draft", "list_drafts", "new_draft_id"]
