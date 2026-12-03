from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "Music Charts API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Database
    DATABASE_URL: str
    
    # Redis & Celery
    REDIS_URL: str
    CELERY_BROKER_URL: str
    CELERY_RESULT_BACKEND: str
    
    # Security
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3300",
        "http://127.0.0.1:3300",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]
    PUBLIC_APP_URL: str = "http://localhost:3300"
    SESSION_DAYS: int = 30
    SMTP_HOST: str = "localhost"
    SMTP_PORT: int = 1025
    SMTP_STARTTLS: bool = False
    SMTP_USERNAME: str | None = None
    SMTP_PASSWORD: str | None = None
    MAIL_FROM: str = "Mooncharts <cuentas@mooncharts.local>"
    MAX_AUDIO_UPLOAD_MB: int = 100
    
    # AWS S3
    AWS_ACCESS_KEY_ID: str | None = None
    AWS_SECRET_ACCESS_KEY: str | None = None
    AWS_REGION: str | None = None
    S3_BUCKET_NAME: str | None = None

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=True)

settings = Settings()
