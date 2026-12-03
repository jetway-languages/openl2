from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import Protocol

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from .models import AnkiAudioAsset, AnkiTTSProviderName


DEFAULT_TTS_CACHE_DIR = Path(".openl2-anki-tts-cache")

DEFAULT_MACOS_VOICES: dict[str, str] = {
    "es-mx": "Paulina",
    "es-es": "Mónica",
    "es": "Paulina",
    "fr": "Thomas",
    "de": "Anna",
    "it": "Alice",
    "en": "Samantha",
    "en-us": "Samantha",
    "en-uk": "Daniel",
    "pt-br": "Luciana",
    "pt-pt": "Joana",
    "ja-jp": "Kyoko",
    "ko-kr": "Yuna",
    "zh-cn": "Tingting",
    "zh-tw": "Meijia",
    "nl": "Xander",
    "ru": "Milena",
    "pl": "Zosia",
}

DEFAULT_EDGE_VOICES: dict[str, str] = {
    "es-mx": "es-MX-DaliaNeural",
    "es-es": "es-ES-ElviraNeural",
    "es": "es-MX-DaliaNeural",
    "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
    "it": "it-IT-ElsaNeural",
    "en": "en-US-JennyNeural",
    "en-us": "en-US-JennyNeural",
    "en-uk": "en-GB-SoniaNeural",
    "pt-br": "pt-BR-FranciscaNeural",
    "pt-pt": "pt-PT-RaquelNeural",
    "ja-jp": "ja-JP-NanamiNeural",
    "ko-kr": "ko-KR-SunHiNeural",
    "zh-cn": "zh-CN-XiaoxiaoNeural",
    "zh-tw": "zh-TW-HsiaoChenNeural",
    "nl": "nl-NL-ColetteNeural",
}


class TTSProvider(Protocol):
    provider_name: str

    def default_voice(self, language: str) -> str: ...

    def synthesize(self, text: str, *, language: str, voice: str, out_path: Path) -> Path: ...


def _normalize_lang(language: str) -> str:
    return language.strip().lower().replace("_", "-")


def _audio_filename(provider: str, language: str, voice: str, text: str, ext: str = "mp3") -> str:
    digest = sha256(f"{provider}|{language}|{voice}|{text}".encode("utf-8")).hexdigest()[:16]
    lang_slug = re.sub(r"[^a-z0-9]+", "_", _normalize_lang(language)).strip("_") or "l2"
    return f"openl2_{lang_slug}_{digest}.{ext}"


class OpenAITTSProvider:
    provider_name = "openai"

    def __init__(self, *, model: str = "gpt-4o-mini-tts", voice: str | None = None, timeout: float = 60.0) -> None:
        self.model = model
        self.voice_override = voice
        self.timeout = timeout

    def default_voice(self, language: str) -> str:
        return self.voice_override or "coral"

    def synthesize(self, text: str, *, language: str, voice: str, out_path: Path) -> Path:
        if OpenAI is None:
            raise RuntimeError("Install openl2[analysis] (or `pip install openai`) to use OpenAI TTS.")
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY in your environment to use OpenAI TTS.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        client = OpenAI(timeout=self.timeout, max_retries=1)
        response = client.audio.speech.create(
            model=self.model,
            voice=voice,
            input=text,
            response_format="mp3",
        )
        out_path.write_bytes(response.read())
        return out_path


class MacOSSayTTSProvider:
    """Zero-API-key local TTS using macOS `say` + `ffmpeg`/`lame` to produce portable MP3 files."""

    provider_name = "macos"

    def __init__(self, *, voice: str | None = None, rate: int | None = None) -> None:
        self.voice_override = voice
        self.rate = rate

    def default_voice(self, language: str) -> str:
        if self.voice_override:
            return self.voice_override
        norm = _normalize_lang(language)
        if norm in DEFAULT_MACOS_VOICES:
            return DEFAULT_MACOS_VOICES[norm]
        base = norm.split("-")[0]
        return DEFAULT_MACOS_VOICES.get(base, "Samantha")

    def synthesize(self, text: str, *, language: str, voice: str, out_path: Path) -> Path:
        if shutil.which("say") is None:
            raise RuntimeError("macOS `say` command is not available on this platform.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            aiff_path = Path(tmp) / "speech.aiff"
            cmd = ["say", "-v", voice, "-o", str(aiff_path)]
            if self.rate is not None:
                cmd.extend(["-r", str(self.rate)])
            cmd.append(text)
            subprocess.run(cmd, check=True, capture_output=True)

            if shutil.which("ffmpeg"):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(aiff_path),
                        "-codec:a",
                        "libmp3lame",
                        "-q:a",
                        "4",
                        str(out_path),
                    ],
                    check=True,
                    capture_output=True,
                )
            elif shutil.which("lame"):
                subprocess.run(
                    ["lame", "--quiet", "-V", "4", str(aiff_path), str(out_path)],
                    check=True,
                    capture_output=True,
                )
            else:
                # Fallback to M4A via built-in macOS afconvert
                m4a_path = out_path.with_suffix(".m4a")
                subprocess.run(
                    ["afconvert", "-f", "m4af", "-d", "aac", str(aiff_path), str(m4a_path)],
                    check=True,
                    capture_output=True,
                )
                return m4a_path
        return out_path


class EdgeTTSProvider:
    """Free neural TTS via the optional `edge-tts` package."""

    provider_name = "edge"

    def __init__(self, *, voice: str | None = None) -> None:
        self.voice_override = voice

    def default_voice(self, language: str) -> str:
        if self.voice_override:
            return self.voice_override
        norm = _normalize_lang(language)
        if norm in DEFAULT_EDGE_VOICES:
            return DEFAULT_EDGE_VOICES[norm]
        base = norm.split("-")[0]
        return DEFAULT_EDGE_VOICES.get(base, "en-US-JennyNeural")

    def synthesize(self, text: str, *, language: str, voice: str, out_path: Path) -> Path:
        try:
            import edge_tts  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError("Install `edge-tts` (`pip install edge-tts`) to use the edge TTS provider.") from error
        out_path.parent.mkdir(parents=True, exist_ok=True)
        communicate = edge_tts.Communicate(text, voice)
        asyncio.run(communicate.save(str(out_path)))
        return out_path


def resolve_tts_provider(
    provider: AnkiTTSProviderName | str = "none",
    *,
    voice: str | None = None,
) -> TTSProvider | None:
    normalized = (provider or "none").strip().lower()
    if normalized in {"", "none", "off"}:
        return None
    if normalized == "openai":
        return OpenAITTSProvider(voice=voice)
    if normalized == "macos":
        return MacOSSayTTSProvider(voice=voice)
    if normalized == "edge":
        return EdgeTTSProvider(voice=voice)
    raise ValueError(f"Unsupported TTS provider: {provider!r}. Choose from: none, openai, macos, edge.")


def synthesize_cached_audio(
    text: str,
    *,
    language: str,
    provider: TTSProvider,
    voice: str | None = None,
    cache_dir: Path = DEFAULT_TTS_CACHE_DIR,
) -> AnkiAudioAsset:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        raise ValueError("Cannot synthesize empty TTS text.")
    resolved_voice = voice or provider.default_voice(language)
    filename = _audio_filename(provider.provider_name, language, resolved_voice, cleaned, ext="mp3")
    target_path = cache_dir / filename
    if not target_path.is_file():
        actual_path = provider.synthesize(cleaned, language=language, voice=resolved_voice, out_path=target_path)
        target_path = actual_path
        filename = actual_path.name
    return AnkiAudioAsset(
        filename=filename,
        text=cleaned,
        language=language,
        provider=provider.provider_name,
        voice=resolved_voice,
        path=target_path,
    )
