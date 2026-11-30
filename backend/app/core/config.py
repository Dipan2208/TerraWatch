
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Load environment variables from the project root
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:

    PROJECT_NAME: str = os.getenv(
        "PROJECT_NAME",
        "TerraWatch",
    )

    API_VERSION: str = os.getenv(
        "API_VERSION",
        "1.0.0",
    )

    TIMEZONE: str = os.getenv(
        "TIMEZONE",
        "Asia/Kolkata",
    )

    LIVE_PAST_DAYS: int = int(
        os.getenv("LIVE_PAST_DAYS", "32")
    )

    LIVE_REQUEST_DELAY_SECONDS: float = float(
        os.getenv("LIVE_REQUEST_DELAY_SECONDS", "1")
    )

    MAX_BATCH_SIZE: int = int(
        os.getenv("MAX_BATCH_SIZE", "100")
    )

    DATABASE_URL: str = os.getenv(
    	"DATABASE_URL",
    	"",
    )

    CORS_ORIGINS: tuple = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173",
        ).split(",")
        if origin.strip()
    )


settings = Settings()
