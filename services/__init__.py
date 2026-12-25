"""External API, LLM, weather, and voice service integrations."""

from services.llm_service import LLMResponse, generate_granite_response
from services.voice_service import synthesize_speech, transcribe_audio_bytes
from services.weather_service import WeatherReport, get_weather_intelligence

__all__ = [
    "LLMResponse",
    "generate_granite_response",
    "WeatherReport",
    "get_weather_intelligence",
    "synthesize_speech",
    "transcribe_audio_bytes",
]
