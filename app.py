"""Main Streamlit entry point for FarmGuard AI."""

from pathlib import Path

import streamlit as st

from database import init_database
from ui.pages import (
    render_assistant_page,
    render_crop_disease_page,
    render_dashboard,
    render_farmrisk_page,
    render_knowledge_hub,
    render_settings_page,
    render_soil_page,
    render_weather_page,
)
from utilities import BASE_DIR, FarmGuardError, Settings, get_logger, get_settings

PAGES = [
    "Dashboard",
    "Crop Disease Detection",
    "Weather Intelligence",
    "Soil Health Monitoring",
    "AI Agricultural Assistant",
    "FarmRisk Analysis",
    "Agricultural Knowledge Hub",
    "Settings",
]


def _load_custom_css() -> None:
    css_path: Path = BASE_DIR / "assets" / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def initialize_app() -> Settings:
    """Load configuration, configure logging, and initialize SQLite schema."""
    settings = get_settings()
    logger = get_logger("farmguard.app", log_level=settings.log_level)
    logger.info("Initializing %s (%s)", settings.app_name, settings.environment)
    init_database(settings.database_path)
    return settings


def main() -> None:
    """Run the FarmGuard AI Streamlit application."""
    st.set_page_config(
        page_title="FarmGuard AI — Smart Agriculture Platform",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _load_custom_css()

    try:
        settings = initialize_app()
    except FarmGuardError as exc:
        st.error(f"Application initialization failed: {exc}")
        st.stop()
    except Exception as exc:  # pragma: no cover - defensive top-level boundary
        logger = get_logger("farmguard.app")
        logger.exception("Unexpected startup error: %s", exc)
        st.error("An unexpected startup error occurred. Check logs/farmguard.log for details.")
        st.stop()

    with st.sidebar:
        st.markdown("## 🌱 FarmGuard AI")
        st.caption("Hack Uttar Pradesh 2026 | AgriTech & Climate Resilience")
        selected_page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption(
            f"LLM: {'IBM Granite' if settings.has_granite_credentials else 'Demo Synthesis'}\n\n"
            f"Weather: {'OpenWeatherMap' if settings.has_weather_credentials else 'Open-Meteo Live'}"
        )

    page_handlers = {
        "Dashboard": render_dashboard,
        "Crop Disease Detection": render_crop_disease_page,
        "Weather Intelligence": render_weather_page,
        "Soil Health Monitoring": render_soil_page,
        "AI Agricultural Assistant": render_assistant_page,
        "FarmRisk Analysis": render_farmrisk_page,
        "Agricultural Knowledge Hub": render_knowledge_hub,
        "Settings": render_settings_page,
    }
    page_handlers[selected_page](settings)


if __name__ == "__main__":
    main()
