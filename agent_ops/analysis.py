from __future__ import annotations

import sqlite3
import time
from typing import Any

from agent_ops.constants import (
    SQL_MAX_ROWS,
    SQL_PROGRESS_HANDLER_STEPS,
    SQL_QUERY_TIMEOUT_SECONDS,
)
from agent_ops.store_client import StoreClient

_ALLOWED_SQL_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)

SCHEMA_DESCRIPTION = """
Tables available in read-only SQLite:
- products(id TEXT, name TEXT, category TEXT, price REAL, unit_cost REAL, stock INTEGER, status TEXT, supplier_max_restock INTEGER)
- metrics(date TEXT, product_id TEXT, page_views INTEGER, add_to_carts INTEGER, orders INTEGER, revenue REAL)
- change_history(id TEXT, timestamp TEXT, product_id TEXT, actor TEXT, field TEXT, old_value TEXT, new_value TEXT, note TEXT)
- restock_orders(id TEXT, product_id TEXT, quantity INTEGER, unit_cost REAL, total_cost REAL, status TEXT, created_at TEXT, reason TEXT)
""".strip()


def _read_only_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    _ = (arg1, arg2, db_name, trigger_name)
    if action in _ALLOWED_SQL_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class StoreAnalysisSandbox:
    """In-memory read-only SQLite sandbox loaded from a store snapshot."""

    def __init__(
        self,
        products: list[dict[str, Any]],
        metrics: list[dict[str, Any]],
        change_history: list[dict[str, Any]],
        restock_orders: list[dict[str, Any]],
        query_timeout_seconds: float = SQL_QUERY_TIMEOUT_SECONDS,
        max_rows: int = SQL_MAX_ROWS,
    ) -> None:
        self._timeout = query_timeout_seconds
        self._max_rows = max_rows
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._load_snapshot(products, metrics, change_history, restock_orders)
        # Lock the connection to read-only after loading the snapshot.
        self._conn.execute("PRAGMA query_only = ON")
        self._conn.set_authorizer(_read_only_authorizer)

    @classmethod
    def from_store_client(
        cls,
        client: StoreClient,
        query_timeout_seconds: float = SQL_QUERY_TIMEOUT_SECONDS,
        max_rows: int = SQL_MAX_ROWS,
    ) -> StoreAnalysisSandbox:
        """Fetch current store data and materialize a read-only SQLite snapshot."""
        return cls(
            products=client.list_products(),
            metrics=client.list_metrics(),
            change_history=client.list_change_history(),
            restock_orders=client.list_restock_orders(),
            query_timeout_seconds=query_timeout_seconds,
            max_rows=max_rows,
        )

    def close(self) -> None:
        self._conn.close()

    def _load_snapshot(
        self,
        products: list[dict[str, Any]],
        metrics: list[dict[str, Any]],
        change_history: list[dict[str, Any]],
        restock_orders: list[dict[str, Any]],
    ) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE products (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                price REAL NOT NULL,
                unit_cost REAL NOT NULL,
                stock INTEGER NOT NULL,
                status TEXT NOT NULL,
                supplier_max_restock INTEGER NOT NULL
            );
            CREATE TABLE metrics (
                date TEXT NOT NULL,
                product_id TEXT NOT NULL,
                page_views INTEGER NOT NULL,
                add_to_carts INTEGER NOT NULL,
                orders INTEGER NOT NULL,
                revenue REAL NOT NULL
            );
            CREATE INDEX idx_metrics_product_date ON metrics(product_id, date);
            CREATE TABLE change_history (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                product_id TEXT NOT NULL,
                actor TEXT NOT NULL,
                field TEXT NOT NULL,
                old_value TEXT NOT NULL,
                new_value TEXT NOT NULL,
                note TEXT NOT NULL
            );
            CREATE TABLE restock_orders (
                id TEXT PRIMARY KEY,
                product_id TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit_cost REAL NOT NULL,
                total_cost REAL NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                reason TEXT NOT NULL
            );
            """
        )
        cur.executemany(
            """
            INSERT INTO products
            (id, name, category, price, unit_cost, stock, status, supplier_max_restock)
            VALUES (:id, :name, :category, :price, :unit_cost, :stock, :status, :supplier_max_restock)
            """,
            products,
        )
        cur.executemany(
            """
            INSERT INTO metrics
            (date, product_id, page_views, add_to_carts, orders, revenue)
            VALUES (:date, :product_id, :page_views, :add_to_carts, :orders, :revenue)
            """,
            metrics,
        )
        cur.executemany(
            """
            INSERT INTO change_history
            (id, timestamp, product_id, actor, field, old_value, new_value, note)
            VALUES (:id, :timestamp, :product_id, :actor, :field, :old_value, :new_value, :note)
            """,
            change_history,
        )
        cur.executemany(
            """
            INSERT INTO restock_orders
            (id, product_id, quantity, unit_cost, total_cost, status, created_at, reason)
            VALUES (:id, :product_id, :quantity, :unit_cost, :total_cost, :status, :created_at, :reason)
            """,
            restock_orders,
        )
        self._conn.commit()

    def run_query(self, sql: str) -> dict[str, Any]:
        """Execute a single read-only SELECT/WITH query with timeout and row limit."""
        stripped = sql.strip()
        if not stripped:
            return {"ok": False, "error": "SQL query must not be empty."}
        head = stripped.lstrip("(").split(None, 1)[0].upper()
        if head not in {"SELECT", "WITH"}:
            return {
                "ok": False,
                "error": f"Only read-only SELECT or WITH queries are permitted (got {head}).",
            }

        # Abort runaway queries (e.g. cartesian joins) once the wall-clock deadline expires.
        deadline = time.monotonic() + self._timeout
        self._conn.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0, SQL_PROGRESS_HANDLER_STEPS
        )
        try:
            cursor = self._conn.execute(stripped)
            raw_rows = cursor.fetchmany(self._max_rows + 1)
            truncated = len(raw_rows) > self._max_rows
            rows = [dict(r) for r in raw_rows[: self._max_rows]]
            return {
                "ok": True,
                "row_count": len(rows),
                "truncated": truncated,
                "rows": rows,
            }
        except sqlite3.OperationalError as exc:
            return {"ok": False, "error": f"SQL query rejected or timed out: {exc}"}
        except sqlite3.DatabaseError as exc:
            return {"ok": False, "error": f"SQL execution error: {exc}"}
        finally:
            self._conn.set_progress_handler(None, 0)
