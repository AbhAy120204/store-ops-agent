from __future__ import annotations

from fastapi.testclient import TestClient

from agent_ops.store_client import StoreClient
from store_api.app import create_app
from store_api.models import FaultConfig


def test_rate_limit_retries_and_first_write_recovery() -> None:
    app = create_app(
        FaultConfig(
            rate_limit_every=3,
            silent_price_fail_mode="first_write",
            status_lag_seconds=0.0,
        )
    )
    http = TestClient(app)
    client = StoreClient(client=http, sleep_fn=lambda _s: None)

    products = client.list_products()
    assert len(products) == 20

    outcome = client.update_price_verified("SKU-001", 99.00, "revert bot hike")
    assert outcome.succeeded is True
    assert outcome.readback_verified is True
    assert outcome.attempts == 2
    assert outcome.before_state is not None and outcome.before_state["price"] == 139.00
    assert outcome.after_state is not None and outcome.after_state["price"] == 99.00


def test_always_silent_price_fail_reports_failure() -> None:
    app = create_app(
        FaultConfig(
            rate_limit_every=0,
            silent_price_fail_mode="always",
            status_lag_seconds=0.0,
        )
    )
    client = StoreClient(client=TestClient(app), sleep_fn=lambda _s: None, price_verify_retries=2)
    outcome = client.update_price_verified("SKU-001", 99.00, "revert")
    assert outcome.succeeded is False
    assert outcome.readback_verified is False
    assert outcome.attempts == 3
    assert outcome.after_state is not None and outcome.after_state["price"] == 139.00
    assert outcome.error is not None


def test_status_lag_polling_and_restock_validation() -> None:
    now = [10.0]

    def fake_sleep(dt: float) -> None:
        now[0] += dt

    app = create_app(
        FaultConfig(rate_limit_every=0, silent_price_fail_mode="off", status_lag_seconds=2.0),
        clock=lambda: now[0],
    )
    client = StoreClient(
        client=TestClient(app),
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
        status_poll_timeout_seconds=4.0,
        status_poll_interval_seconds=0.5,
    )

    status_out = client.update_status_verified("SKU-014", "active", "unhide top seller")
    assert status_out.succeeded is True
    assert status_out.readback_verified is True
    assert status_out.attempts >= 4
    assert status_out.after_state is not None and status_out.after_state["status"] == "active"

    bad_restock = client.create_restock_order_verified("SKU-008", 9999, "too big")
    assert bad_restock.succeeded is False
    assert bad_restock.readback_verified is False
    assert bad_restock.error is not None and "422" in bad_restock.error
