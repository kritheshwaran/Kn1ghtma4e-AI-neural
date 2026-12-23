"""Environment-based settings.

Values are read from environment variables or from a ".env" file located in
the directory the server is started from (the ``backend/`` folder).
"""

from functools import lru_cache
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Kn1ghtma4e AI"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False
    api_prefix: str = "/api"

    # Comma-separated string so it is easy to set in a .env file.
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Optional. The backend must start without a database.
    database_url: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
