"""
SalesGenieAI - Application Configuration
Loads all settings from environment variables via .env file.
"""

import os
from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import List


class Settings(BaseSettings):
    """Central configuration class for SalesGenieAI."""

    # Application
    app_name: str = "SalesGenieAI"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    secret_key: str = "changeme"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # Google Gemini AI
    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-pro"

    # Firebase
    firebase_project_id: str = ""
    firebase_database_url: str = ""
    google_application_credentials: str = "firebase-service-account.json"
    firebase_storage_bucket: str = ""

    # Email
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_from_name: str = "SalesGenieAI"
    email_from: str = ""

    # WhatsApp
    whatsapp_api_url: str = "https://graph.facebook.com/v18.0"
    whatsapp_phone_number_id: str = ""
    whatsapp_access_token: str = ""
    whatsapp_verify_token: str = ""

    # ML
    models_dir: str = "backend/ml/models"

    # CORS
    allowed_origins: str = "http://localhost:3000,http://localhost:8080,http://127.0.0.1:5500"

    @property
    def allowed_origins_list(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",")]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance — call once, reuse everywhere."""
    return Settings()


settings = get_settings()
