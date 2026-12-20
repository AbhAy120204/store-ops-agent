from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from agent_ops.constants import (
    DEFAULT_AGENT_API_PORT,
    DEFAULT_DB_PATH,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_STORE_API_URL,
    MAX_INVESTIGATION_STEPS,
    MAX_PRICE_CHANGE_PCT,
    MAX_RESTOCK_TOTAL_USD,
    MAX_REVISION_LOOPS,
    PRICE_VERIFY_RETRIES,
    STATUS_POLL_INTERVAL_SECONDS,
    STATUS_POLL_TIMEOUT_SECONDS,
)

load_dotenv()


@dataclass(frozen=True)
class AgentSettings:
    """Runtime settings for the Store Operations Agent service."""

    gemini_api_key: str
    gemini_model: str
    store_api_url: str
    agent_api_port: int
    db_path: Path
    max_investigation_steps: int = MAX_INVESTIGATION_STEPS
    max_revision_loops: int = MAX_REVISION_LOOPS
    status_poll_timeout_seconds: float = STATUS_POLL_TIMEOUT_SECONDS
    status_poll_interval_seconds: float = STATUS_POLL_INTERVAL_SECONDS
    price_verify_retries: int = PRICE_VERIFY_RETRIES
    max_restock_total_usd: float = MAX_RESTOCK_TOTAL_USD
    max_price_change_pct: float = MAX_PRICE_CHANGE_PCT

    @classmethod
    def from_env(cls, db_path: str | Path | None = None) -> AgentSettings:
        """Load configuration from environment variables and .env."""
        resolved_db = Path(
            db_path if db_path is not None else os.environ.get("AGENT_DB_PATH", DEFAULT_DB_PATH)
        )
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            gemini_model=os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip(),
            store_api_url=os.environ.get("STORE_API_URL", DEFAULT_STORE_API_URL).rstrip("/"),
            agent_api_port=int(os.environ.get("AGENT_API_PORT", str(DEFAULT_AGENT_API_PORT))),
            db_path=resolved_db,
        )
