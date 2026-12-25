"""Custom exception hierarchy for FarmGuard AI."""


class FarmGuardError(Exception):
    """Base exception for all FarmGuard AI application errors."""


class ConfigurationError(FarmGuardError):
    """Raised when required configuration or environment variables are missing or invalid."""


class DatabaseError(FarmGuardError):
    """Raised when a SQLite database operation fails."""


class ModelInferenceError(FarmGuardError):
    """Raised when a TensorFlow or OpenCV model operation fails."""


class ServiceError(FarmGuardError):
    """Raised when an external service (e.g., IBM Granite LLM, weather API) fails."""


class RAGError(FarmGuardError):
    """Raised when FAISS indexing or retrieval fails."""
