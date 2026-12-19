from __future__ import annotations

from agent_ops.analysis import StoreAnalysisSandbox
from store_api.seed import (
    build_seed_change_history,
    build_seed_metrics,
    build_seed_products,
    build_seed_restock_orders,
)


def _sandbox(timeout: float = 1.5, max_rows: int = 200) -> StoreAnalysisSandbox:
    return StoreAnalysisSandbox(
        products=[p.model_dump() for p in build_seed_products().values()],
        metrics=[m.model_dump() for m in build_seed_metrics()],
        change_history=[c.model_dump() for c in build_seed_change_history()],
        restock_orders=[r.model_dump() for r in build_seed_restock_orders()],
        query_timeout_seconds=timeout,
        max_rows=max_rows,
    )


def test_sql_aggregation_returns_exact_store_numbers() -> None:
    sb = _sandbox()
    try:
        res = sb.run_query(
            """
            SELECT
                ROUND(SUM(CASE WHEN date <= '2026-11-19' THEN revenue ELSE 0 END) / 19.0, 2)
                    AS baseline_daily_rev,
                ROUND(SUM(CASE WHEN date >= '2026-11-21' THEN revenue ELSE 0 END) / 10.0, 2)
                    AS recent_daily_rev
            FROM metrics
            """
        )
        assert res["ok"] is True
        row = res["rows"][0]
        drop_pct = (row["baseline_daily_rev"] - row["recent_daily_rev"]) / row["baseline_daily_rev"]
        assert 0.17 <= drop_pct <= 0.28
    finally:
        sb.close()


def test_sandbox_blocks_mutations_and_multi_statements() -> None:
    sb = _sandbox()
    try:
        for bad_sql in (
            "DROP TABLE products",
            "DELETE FROM products WHERE id = 'SKU-001'",
            "INSERT INTO products VALUES ('X','X','a',1,1,1,'active',1)",
            "UPDATE products SET price = 1.0",
            "PRAGMA table_info(products)",
            "ATTACH DATABASE ':memory:' AS extra",
            "SELECT * FROM products; DROP TABLE products",
            "/* trick */ DELETE FROM metrics",
        ):
            res = sb.run_query(bad_sql)
            assert res["ok"] is False, f"Expected failure for: {bad_sql}"
    finally:
        sb.close()


def test_sandbox_row_cap_and_timeout() -> None:
    sb = _sandbox(timeout=0.02, max_rows=5)
    try:
        capped = sb.run_query("SELECT id, price FROM products ORDER BY id")
        assert capped["ok"] is True
        assert capped["row_count"] == 5
        assert capped["truncated"] is True

        heavy = sb.run_query(
            "SELECT COUNT(*) AS c FROM metrics a CROSS JOIN metrics b CROSS JOIN metrics c"
        )
        assert heavy["ok"] is False
    finally:
        sb.close()
