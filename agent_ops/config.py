from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AgentSettings:
    """Runtime settings for the Store Operations Agent service."""

    gemini_api_key: str
    gemini_model: str
    store_api_url: str
    agent_api_port: int
    db_path: Path
    max_investigation_steps: int = 16
    max_revision_loops: int = 3
    status_poll_timeout_seconds: float = 5.0
    status_poll_interval_seconds: float = 0.4
    price_verify_retries: int = 2
    max_restock_total_usd: float = 5000.0
    max_price_change_pct: float = 0.30

    @classmethod
    def from_env(cls, db_path: str | Path | None = None) -> AgentSettings:
        """Load configuration from environment variables and .env."""
        resolved_db = Path(
            db_path if db_path is not None else os.environ.get("AGENT_DB_PATH", "agent_runs.db")
        )
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            store_api_url=os.environ.get("STORE_API_URL", "http://127.0.0.1:8100").rstrip("/"),
            agent_api_port=int(os.environ.get("AGENT_API_PORT", "8200")),
            db_path=resolved_db,
        )
