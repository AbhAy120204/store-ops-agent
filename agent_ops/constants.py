from __future__ import annotations

"""Centralized tunable constants for the Store Operations Agent.

Edit values here to adjust defaults (ports, model settings, policy caps,
SQLite sandbox budgets, retry/polling timing, and grounding tolerances)
without hunting through implementation modules.
"""

# --- Runtime & Server Defaults ---
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_STORE_API_URL = "http://127.0.0.1:8100"
DEFAULT_AGENT_API_PORT = 8200
DEFAULT_DB_PATH = "agent_runs.db"

# --- Agent Loop & HITL Limits ---
MAX_INVESTIGATION_STEPS = 16
MAX_REVISION_LOOPS = 3

# --- Deterministic Policy Limits ---
MAX_PRICE_CHANGE_PCT = 0.30
MAX_RESTOCK_TOTAL_USD = 5000.0
POLICY_FLOAT_EPSILON = 1e-9

# --- Gemini LLM Provider Settings ---
GEMINI_TEMPERATURE = 0.1
GEMINI_MAX_RETRIES = 3
GEMINI_BASE_BACKOFF_SECONDS = 1.5
GEMINI_MAX_BACKOFF_SECONDS = 8.0
GEMINI_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

# --- Store HTTP Client Resilience & Read-Back ---
STORE_HTTP_TIMEOUT_SECONDS = 10.0
STORE_MAX_RATE_LIMIT_RETRIES = 6
STORE_MAX_BACKOFF_SECONDS = 4.0
STORE_TRANSPORT_MAX_BACKOFF_SECONDS = 2.0
STATUS_POLL_TIMEOUT_SECONDS = 5.0
STATUS_POLL_INTERVAL_SECONDS = 0.4
PRICE_VERIFY_RETRIES = 2

# --- Read-Only SQLite Analysis Sandbox ---
SQL_QUERY_TIMEOUT_SECONDS = 1.5
SQL_MAX_ROWS = 200
SQL_PROGRESS_HANDLER_STEPS = 5000

# --- Persistence, Tracing & Grounding ---
SQLITE_BUSY_TIMEOUT_MS = 5000
TRACE_TEXT_PREVIEW_CHARS = 300
TRACE_ROWS_PREVIEW_COUNT = 5
TRACE_LIST_SAMPLE_COUNT = 2
GROUNDING_FLOAT_TOLERANCE = 0.15
GROUNDING_TRIVIAL_NUMBERS = frozenset({0.0, 1.0, 2.0, 3.0, 30.0, 5000.0})
