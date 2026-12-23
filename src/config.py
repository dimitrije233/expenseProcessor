"""Settings, loaded from the environment and an optional .env file."""
import json
import os
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ("meal", "transport", "accommodation", "equipment", "software", "services", "other")


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal KEY=VALUE loader. Real environment variables take precedence."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Config:
    api_key: str = field(default="", repr=False)  # never printed
    model: str = "gemini-flash-lite-latest"
    requests_per_minute: int = 10
    max_retries: int = 5
    timeout_seconds: float = 60
    tolerance: Decimal = Decimal("0.01")
    meal_limit: Decimal = Decimal("30")
    client_meal_limit: Decimal = Decimal("80")
    night_limit: Decimal = Decimal("120")
    auto_limit: Decimal = Decimal("200")
    exchange_rates: dict = field(default_factory=dict)  # currency -> EUR per 1 unit

    @classmethod
    def from_env(cls, rates_path: Path = ROOT / "exchange_rates.json") -> "Config":
        load_dotenv()
        env = os.environ.get
        rates = {}
        if rates_path.is_file():
            raw = json.loads(rates_path.read_text(encoding="utf-8"))
            rates = {k.upper(): Decimal(str(v)) for k, v in raw.items()}
        config = cls(
            api_key=env("GEMINI_API_KEY", ""),
            model=env("GEMINI_MODEL", cls.model),
            requests_per_minute=int(env("REQUESTS_PER_MINUTE", "10")),
            max_retries=int(env("MAX_RETRIES", "5")),
            timeout_seconds=float(env("API_TIMEOUT_SECONDS", "60")),
            tolerance=Decimal(env("AMOUNT_TOLERANCE_EUR", "0.01")),
            exchange_rates=rates,
        )
        if config.requests_per_minute < 1 or config.max_retries < 0:
            raise ValueError("REQUESTS_PER_MINUTE must be >= 1 and MAX_RETRIES >= 0")
        return config
