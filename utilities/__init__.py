"""Shared utilities for configuration, logging, validation, i18n, and error handling."""

from utilities.config import BASE_DIR, Settings, get_settings
from utilities.exceptions import (
    ConfigurationError,
    DatabaseError,
    FarmGuardError,
    ModelInferenceError,
    RAGError,
    ServiceError,
)
from utilities.i18n import SUPPORTED_LANGUAGES, get_tts_lang_code, get_ui_text
from utilities.logger import get_logger
from utilities.validators import (
    ValidationError,
    validate_image_upload,
    validate_location_name,
    validate_soil_inputs,
)

__all__ = [
    "BASE_DIR",
    "Settings",
    "get_settings",
    "get_logger",
    "FarmGuardError",
    "ConfigurationError",
    "DatabaseError",
    "ModelInferenceError",
    "RAGError",
    "ServiceError",
    "ValidationError",
    "validate_image_upload",
    "validate_soil_inputs",
    "validate_location_name",
    "SUPPORTED_LANGUAGES",
    "get_ui_text",
    "get_tts_lang_code",
]
