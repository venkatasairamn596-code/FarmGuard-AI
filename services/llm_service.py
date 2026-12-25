"""Modular IBM Granite LLM integration layer for FarmGuard AI."""

from dataclasses import dataclass

import requests

from utilities.config import Settings
from utilities.i18n import get_tts_lang_code
from utilities.logger import get_logger

logger = get_logger("farmguard.services.llm")

IBM_IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"


_TRANSLATION_CACHE: dict[tuple[str, str], str] = {}


def translate_to_english(text: str) -> tuple[str, bool]:
    """Translate a non-English (Hindi/Tamil/Telugu) query to English for RAG retrieval."""
    cleaned = text.strip()
    if not cleaned:
        return "", True
    if all(ord(ch) < 128 for ch in cleaned):
        return cleaned, True

    cache_key = ("to_en", cleaned)
    if cache_key in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[cache_key], True

    try:
        from deep_translator import GoogleTranslator

        translated = GoogleTranslator(source="auto", target="en").translate(cleaned[:1000])
        if translated:
            _TRANSLATION_CACHE[cache_key] = str(translated)
            return str(translated), True
    except Exception as exc:
        logger.warning("Query translation to English failed (%s); trying MyMemory.", exc)

    try:
        from deep_translator import MyMemoryTranslator

        # Detect script range for source language hint
        if any("\u0B80" <= c <= "\u0BFF" for c in cleaned):
            src = "ta-IN"
        elif any("\u0C00" <= c <= "\u0C7F" for c in cleaned):
            src = "te-IN"
        else:
            src = "hi-IN"
        translated = MyMemoryTranslator(source=src, target="en-GB").translate(cleaned[:450])
        if translated:
            _TRANSLATION_CACHE[cache_key] = str(translated)
            return str(translated), True
    except Exception as exc:
        logger.warning("MyMemory query translation failed: %s", exc)

    return cleaned, False


def translate_advisory_text(text: str, target_language: str) -> tuple[str, bool]:
    """Translate an English advisory into Hindi, Tamil, or Telugu with fallback providers.

    Tries GoogleTranslator first, then MyMemoryTranslator if rate-limited.
    Returns (translated_or_original_text, translation_succeeded).
    """
    cleaned = text.strip()
    if target_language == "English" or not cleaned:
        return text, True

    cache_key = (target_language, cleaned)
    if cache_key in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[cache_key], True

    lang_code = get_tts_lang_code(target_language)

    try:
        from deep_translator import GoogleTranslator

        translated = GoogleTranslator(source="en", target=lang_code).translate(cleaned[:4500])
        if translated:
            _TRANSLATION_CACHE[cache_key] = str(translated)
            return str(translated), True
    except Exception as exc:
        logger.warning("GoogleTranslator failed for %s (%s); trying MyMemory fallback.", target_language, exc)

    try:
        from deep_translator import MyMemoryTranslator

        # MyMemoryTranslator expects RFC3066/ISO codes and <=500 chars per request
        mm_target = {"hi": "hi-IN", "ta": "ta-IN", "te": "te-IN"}.get(lang_code, lang_code)
        translator = MyMemoryTranslator(source="en-GB", target=mm_target)
        chunks: list[str] = []
        for line in cleaned.split("\n"):
            s = line.strip()
            if not s:
                chunks.append("")
                continue
            chunks.append(str(translator.translate(s[:450])))
        result = "\n".join(chunks)
        if result.strip():
            _TRANSLATION_CACHE[cache_key] = result
            return result, True
    except Exception as exc:
        logger.warning("MyMemoryTranslator fallback failed for %s: %s", target_language, exc)

    return text, False


@dataclass
class LLMResponse:
    """Structured response from the LLM service."""

    text: str
    mode: str  # "ibm_granite" | "demonstration"
    model_id: str
    error_note: str | None = None


def _get_ibm_iam_token(api_key: str) -> str:
    """Exchange an IBM Cloud API key for a short-lived IAM bearer token."""
    resp = requests.post(
        IBM_IAM_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": api_key,
        },
        timeout=15,
    )
    resp.raise_for_status()
    token = resp.json().get("access_token")
    if not token:
        raise ValueError("IAM token response did not include an access_token.")
    return str(token)


def generate_granite_response(
    prompt: str,
    settings: Settings,
    fallback_text: str,
    max_new_tokens: int = 450,
) -> LLMResponse:
    """Generate a response using IBM Granite on watsonx.ai when configured, else demo fallback."""
    if not settings.has_granite_credentials:
        return LLMResponse(
            text=fallback_text,
            mode="demonstration",
            model_id="local-evidence-synthesis",
            error_note="IBM watsonx.ai credentials are not configured.",
        )

    assert settings.ibm_watsonx_api_key is not None
    assert settings.ibm_watsonx_project_id is not None

    try:
        token = _get_ibm_iam_token(settings.ibm_watsonx_api_key)
        endpoint = (
            f"{settings.ibm_watsonx_url.rstrip('/')}/ml/v1/text/generation?version=2024-05-31"
        )
        payload = {
            "input": prompt,
            "parameters": {
                "decoding_method": "greedy",
                "max_new_tokens": max_new_tokens,
                "repetition_penalty": 1.05,
            },
            "model_id": settings.ibm_granite_model_id,
            "project_id": settings.ibm_watsonx_project_id,
        }
        resp = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        generated = results[0].get("generated_text", "").strip() if results else ""
        if not generated:
            raise ValueError("IBM Granite returned an empty generation.")

        return LLMResponse(
            text=generated,
            mode="ibm_granite",
            model_id=settings.ibm_granite_model_id,
        )
    except Exception as exc:
        logger.warning("IBM Granite call failed; using structured fallback: %s", exc)
        return LLMResponse(
            text=fallback_text,
            mode="demonstration",
            model_id="local-evidence-synthesis",
            error_note=f"IBM Granite unavailable ({exc}); showing evidence-grounded fallback.",
        )
