import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application configuration loaded from environment variables."""

    # Server
    HOST: str = os.getenv("AI_SERVICE_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("AI_SERVICE_PORT", "8000"))

    # Gemini API
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Backend
    BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:5000")

    # Request Settings
    REQUEST_TIMEOUT: int = int(os.getenv("REQUEST_TIMEOUT", "30"))
    MAX_IMAGE_SIZE_MB: int = int(os.getenv("MAX_IMAGE_SIZE_MB", "10"))

    # Default Generation Settings
    DEFAULT_LANGUAGE: str = os.getenv("DEFAULT_LANGUAGE", "vi")
    DEFAULT_TONE: str = os.getenv("DEFAULT_TONE", "chill")
    DEFAULT_LENGTH: str = os.getenv("DEFAULT_LENGTH", "medium")
    DEFAULT_NUM_CAPTIONS: int = int(os.getenv("DEFAULT_NUM_CAPTIONS", "3"))


settings = Settings()
