"""
config.py
============================================================
Centralized application settings, loaded from environment
variables (via .env locally, or Render's dashboard in prod).

WHY THIS FILE EXISTS:
Without this, you'd scatter os.getenv("SOME_KEY") calls all
over the codebase, with no validation and no single source of
truth for what config the app expects. pydantic-settings gives
us a typed, validated settings object — if a required variable
is missing, the app fails fast at startup with a clear error,
instead of failing mysteriously mid-request later.
============================================================
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- LLM provider keys (optional at this stage — used from Step 6) ---
    openai_api_key: str = ""
    google_api_key: str = ""

    # --- CORS ---
    # Raw comma-separated string from the .env file. We turn this into
    # an actual Python list via the property below, since environment
    # variables are always strings, never native lists.
    allowed_origins: str = "http://localhost:8000"

    # --- App environment: "development" or "production" ---
    environment: str = "development"

    # Tells pydantic-settings to load values from a .env file
    # sitting in the project root, and to ignore casing differences
    # (OPENAI_API_KEY in .env maps to openai_api_key here).
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """
        Converts the comma-separated ALLOWED_ORIGINS string into a
        clean Python list, e.g.
        "https://a.com, https://b.com" -> ["https://a.com", "https://b.com"]
        Strips whitespace so a stray space after a comma doesn't
        silently break CORS matching.
        """
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


# Single shared instance — imported everywhere else in the app
# instead of each file creating its own Settings().
settings = Settings()