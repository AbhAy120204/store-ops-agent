from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_ops.constants import SQLITE_BUSY_TIMEOUT_MS
from agent_ops.models import (
    FinalReport,
    ProposedAction,
    RunStage,
    RunStatus,
    RunSummaryResponse,
    TraceEvent,
    TraceEventType,
)


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_wal_sqlite(db_path: str | Path) -> sqlite3.Connection:
    """Open a thread-safe SQLite connection in WAL mode for concurrent API/graph access."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    return conn


class RunStore:
    """Durable SQLite store for run state, ordered trace events, and evidence ledger."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._conn = open_wal_sqlite(self.db_path)
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    request TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    revision_count INTEGER NOT NULL DEFAULT 0,
                    diagnosis_summary TEXT,
                    proposed_actions_json TEXT NOT NULL DEFAULT '[]',
                    report_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trace_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    node TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    latency_ms REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_trace_run_seq ON trace_events(run_id, seq);
                CREATE TABLE IF NOT EXISTS evidence_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    source_tool TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evidence_run ON evidence_ledger(run_id);
                """
            )
            self._conn.commit()

    def create_run(self, run_id: str, request: str) -> None:
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (run_id, request, status, stage, created_at, updated_at)
                VALUES (?, ?, 'running', 'investigating', ?, ?)
                """,
                (run_id, request, now, now),
            )
            self._conn.commit()

    def update_run_status(
        self,
        run_id: str,
        status: RunStatus,
        stage: RunStage,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE runs
                SET status = ?, stage = ?, error = COALESCE(?, error), updated_at = ?
                WHERE run_id = ?
                """,
                (status, stage, error, _utc_now(), run_id),
            )
            self._conn.commit()

    def save_proposals(
        self,
        run_id: str,
        diagnosis_summary: str,
        proposed_actions: list[ProposedAction],
        revision_count: int,
    ) -> None:
        payload = json.dumps([a.model_dump() for a in proposed_actions])
        with self._lock:
            self._conn.execute(
                """
                UPDATE runs
                SET diagnosis_summary = ?, proposed_actions_json = ?,
                    revision_count = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (diagnosis_summary, payload, revision_count, _utc_now(), run_id),
            )
            self._conn.commit()

    def save_report(self, run_id: str, report: FinalReport) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE runs
                SET status = ?, stage = 'finished', report_json = ?, updated_at = ?
                WHERE run_id = ?
                """,
                (report.overall_status, report.model_dump_json(), _utc_now(), run_id),
            )
            self._conn.commit()

    def get_run(self, run_id: str) -> RunSummaryResponse | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        actions = [ProposedAction(**item) for item in json.loads(row["proposed_actions_json"])]
        return RunSummaryResponse(
            run_id=row["run_id"],
            request=row["request"],
            status=row["status"],
            stage=row["stage"],
            revision_count=row["revision_count"],
            proposed_actions=actions,
            diagnosis_summary=row["diagnosis_summary"],
            error=row["error"],
        )

    def get_report(self, run_id: str) -> FinalReport | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT report_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None or not row["report_json"]:
            return None
        return FinalReport.model_validate_json(row["report_json"])

    def append_event(
        self,
        run_id: str,
        event_type: TraceEventType,
        node: str,
        payload: dict[str, Any] | None = None,
        metrics: dict[str, float | int | None] | None = None,
    ) -> TraceEvent:
        m = metrics or {}
        now = _utc_now()
        encoded_payload = json.dumps(payload or {}, default=str)
        with self._lock:
            cur = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM trace_events WHERE run_id = ?",
                (run_id,),
            )
            next_seq = int(cur.fetchone()["max_seq"]) + 1
            self._conn.execute(
                """
                INSERT INTO trace_events
                (run_id, seq, timestamp, event_type, node, payload_json,
                 latency_ms, input_tokens, output_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    next_seq,
                    now,
                    event_type,
                    node,
                    encoded_payload,
                    m.get("latency_ms"),
                    m.get("input_tokens"),
                    m.get("output_tokens"),
                ),
            )
            self._conn.commit()
        return TraceEvent(
            seq=next_seq,
            timestamp=now,
            event_type=event_type,
            node=node,
            payload=payload or {},
            latency_ms=float(m["latency_ms"]) if m.get("latency_ms") is not None else None,
            input_tokens=int(m["input_tokens"]) if m.get("input_tokens") is not None else None,
            output_tokens=int(m["output_tokens"]) if m.get("output_tokens") is not None else None,
        )

    def list_events(self, run_id: str) -> list[TraceEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM trace_events WHERE run_id = ? ORDER BY seq ASC", (run_id,)
            ).fetchall()
        return [
            TraceEvent(
                seq=r["seq"],
                timestamp=r["timestamp"],
                event_type=r["event_type"],
                node=r["node"],
                payload=json.loads(r["payload_json"]),
                latency_ms=r["latency_ms"],
                input_tokens=r["input_tokens"],
                output_tokens=r["output_tokens"],
            )
            for r in rows
        ]

    def record_evidence(self, run_id: str, source_tool: str, payload: Any) -> None:
        encoded = json.dumps(payload, default=str)
        with self._lock:
            self._conn.execute(
                "INSERT INTO evidence_ledger (run_id, source_tool, payload_json) VALUES (?, ?, ?)",
                (run_id, source_tool, encoded),
            )
            self._conn.commit()

    def list_evidence(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_tool, payload_json FROM evidence_ledger WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [{"source": r["source_tool"], "data": json.loads(r["payload_json"])} for r in rows]

    def get_token_totals(self, run_id: str) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(input_tokens), 0) AS in_tok,
                       COALESCE(SUM(output_tokens), 0) AS out_tok
                FROM trace_events WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        in_tok = int(row["in_tok"])
        out_tok = int(row["out_tok"])
        return {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}
