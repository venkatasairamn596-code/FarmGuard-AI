"""Application configuration loaded from environment variables and Streamlit secrets."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional before dependencies are installed
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent.parent


def _get_config_value(key: str, default: str = "") -> str:
    """Read configuration from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val

    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass

    return default


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for FarmGuard AI."""

    app_name: str
    environment: str
    log_level: str
    database_path: Path
    faiss_index_dir: Path
    datasets_dir: Path
    ibm_watsonx_api_key: str | None
    ibm_watsonx_project_id: str | None
    ibm_watsonx_url: str
    ibm_granite_model_id: str
    weather_api_key: str | None

    @property
    def has_granite_credentials(self) -> bool:
        """Return True when IBM Granite / watsonx credentials are configured."""
        return bool(self.ibm_watsonx_api_key and self.ibm_watsonx_project_id)

    @property
    def has_weather_credentials(self) -> bool:
        """Return True when a weather API key is configured."""
        return bool(self.weather_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load environment variables from .env (if present) or st.secrets and return Settings."""
    if load_dotenv is not None:
        env_file = BASE_DIR / ".env"
        if env_file.exists():
            load_dotenv(dotenv_path=env_file)

    return Settings(
        app_name=_get_config_value("APP_NAME", "FarmGuard AI"),
        environment=_get_config_value("APP_ENV", "development"),
        log_level=_get_config_value("LOG_LEVEL", "INFO"),
        database_path=BASE_DIR / _get_config_value("DATABASE_PATH", "database/farmguard.db"),
        faiss_index_dir=BASE_DIR / _get_config_value("FAISS_INDEX_DIR", "rag/faiss_index"),
        datasets_dir=BASE_DIR / _get_config_value("DATASETS_DIR", "datasets"),
        ibm_watsonx_api_key=_get_config_value("IBM_WATSONX_API_KEY") or None,
        ibm_watsonx_project_id=_get_config_value("IBM_WATSONX_PROJECT_ID") or None,
        ibm_watsonx_url=_get_config_value("IBM_WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
        ibm_granite_model_id=_get_config_value("IBM_GRANITE_MODEL_ID", "ibm/granite-3-8b-instruct"),
        weather_api_key=_get_config_value("WEATHER_API_KEY") or None,
    )
