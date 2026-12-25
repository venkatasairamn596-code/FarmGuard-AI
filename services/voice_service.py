"""Text-to-Speech (TTS) and Speech-to-Text (STT) helpers for multilingual accessibility."""

from io import BytesIO
import os

from utilities.i18n import get_tts_lang_code
from utilities.logger import get_logger

logger = get_logger("farmguard.services.voice")


def synthesize_speech(text: str, language: str = "English") -> bytes | None:
    """Convert text to MP3 audio bytes using gTTS when available."""
    cleaned = text.strip()
    if not cleaned:
        return None

    try:
        from gtts import gTTS

        tts_lang = get_tts_lang_code(language)
        buffer = BytesIO()
        tts = gTTS(text=cleaned[:1500], lang=tts_lang, slow=False)
        tts.write_to_fp(buffer)
        buffer.seek(0)
        return buffer.read()
    except Exception as exc:
        logger.warning("TTS synthesis unavailable for %s: %s", language, exc)
        return None


def transcribe_audio_bytes(
    audio_bytes: bytes,
    language: str = "English",
    api_key: str | None = None,
) -> tuple[str | None, str]:
    """Transcribe recorded audio bytes using OpenAI Whisper when configured.

    Returns (transcribed_text_or_None, status_message).
    """
    if not audio_bytes:
        return None, "No audio data received."

    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        return (
            None,
            "Speech-to-text requires OPENAI_API_KEY in .env. Please type your question below.",
        )

    try:
        from openai import OpenAI

        client = OpenAI(api_key=key)
        audio_file = BytesIO(audio_bytes)
        audio_file.name = "farmer_query.wav"
        lang_code = get_tts_lang_code(language)
        result = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            language=lang_code,
        )
        text = getattr(result, "text", "").strip()
        if not text:
            return None, "Audio was unclear; please try recording again or type your question."
        return text, "Audio transcribed successfully."
    except Exception as exc:
        logger.warning("Speech-to-text failed: %s", exc)
        return None, f"Speech-to-text unavailable ({exc}). Please type your question below."
