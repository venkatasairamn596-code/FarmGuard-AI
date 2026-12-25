"""Input and file upload validation helpers for FarmGuard AI."""

from pathlib import Path

from utilities.exceptions import FarmGuardError

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


class ValidationError(FarmGuardError):
    """Raised when user input or uploaded file validation fails."""


def validate_image_upload(filename: str, data: bytes) -> None:
    """Validate uploaded leaf image extension, non-empty payload, and size."""
    if not filename:
        raise ValidationError("Uploaded file must have a valid filename.")

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValidationError(
            f"Unsupported image format '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}."
        )

    if not data:
        raise ValidationError("Uploaded image file is empty.")

    if len(data) > MAX_IMAGE_SIZE_BYTES:
        size_mb = len(data) / (1024 * 1024)
        raise ValidationError(
            f"Image size ({size_mb:.2f} MB) exceeds maximum allowed size of 10 MB."
        )


def validate_soil_inputs(
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    ph: float,
    moisture_pct: float,
    temperature_c: float,
) -> None:
    """Validate physical bounds for soil monitoring parameters."""
    if not (0.0 <= nitrogen <= 1000.0):
        raise ValidationError("Nitrogen (N) must be between 0 and 1000 kg/ha.")
    if not (0.0 <= phosphorus <= 1000.0):
        raise ValidationError("Phosphorus (P) must be between 0 and 1000 kg/ha.")
    if not (0.0 <= potassium <= 1500.0):
        raise ValidationError("Potassium (K) must be between 0 and 1500 kg/ha.")
    if not (0.0 <= ph <= 14.0):
        raise ValidationError("Soil pH must be between 0.0 and 14.0.")
    if not (0.0 <= moisture_pct <= 100.0):
        raise ValidationError("Soil moisture must be between 0% and 100%.")
    if not (-10.0 <= temperature_c <= 65.0):
        raise ValidationError("Soil temperature must be between -10°C and 65°C.")


def validate_location_name(location: str) -> str:
    """Sanitize and validate a location query string."""
    cleaned = location.strip()
    if len(cleaned) < 2:
        raise ValidationError("Please enter a valid location name (at least 2 characters).")
    if len(cleaned) > 100:
        raise ValidationError("Location name is too long (maximum 100 characters).")
    return cleaned
