from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from agent_ops.constants import (
    DEFAULT_STORE_API_URL,
    PRICE_VERIFY_RETRIES,
    STATUS_POLL_INTERVAL_SECONDS,
    STATUS_POLL_TIMEOUT_SECONDS,
    STORE_HTTP_TIMEOUT_SECONDS,
    STORE_MAX_BACKOFF_SECONDS,
    STORE_MAX_RATE_LIMIT_RETRIES,
    STORE_TRANSPORT_MAX_BACKOFF_SECONDS,
)


class StoreApiError(RuntimeError):
    """Raised when the store API returns an unrecoverable HTTP error."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Store API error {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class WriteOutcome:
    """Result of executing a store write plus read-back verification."""

    succeeded: bool
    readback_verified: bool
    before_state: dict[str, Any] | None
    after_state: dict[str, Any] | None
    attempts: int
    error: str | None = None


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text or response.reason_phrase
    if isinstance(data, dict) and "detail" in data:
        return str(data["detail"])
    return str(data)


class StoreClient:
    """Resilient HTTP client for store_api with 429 retries and read-back verification."""

    def __init__(
        self,
        base_url: str = DEFAULT_STORE_API_URL,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        status_poll_timeout_seconds: float = STATUS_POLL_TIMEOUT_SECONDS,
        status_poll_interval_seconds: float = STATUS_POLL_INTERVAL_SECONDS,
        price_verify_retries: int = PRICE_VERIFY_RETRIES,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=base_url, timeout=STORE_HTTP_TIMEOUT_SECONDS
        )
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._status_poll_timeout = status_poll_timeout_seconds
        self._status_poll_interval = status_poll_interval_seconds
        self._price_verify_retries = price_verify_retries

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        max_rate_limit_retries: int = STORE_MAX_RATE_LIMIT_RETRIES,
    ) -> Any:
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        for attempt in range(max_rate_limit_retries + 1):
            try:
                response = self._client.request(
                    method, path, params=clean_params or None, json=json_body
                )
            except httpx.HTTPError as exc:
                if attempt == max_rate_limit_retries:
                    raise StoreApiError(503, f"Transport error calling {path}: {exc}") from exc
                self._sleep(min(0.25 * (2**attempt), STORE_TRANSPORT_MAX_BACKOFF_SECONDS))
                continue

            # Honor store_api 429 rate-limit headers with bounded exponential backoff.
            if response.status_code == 429 and attempt < max_rate_limit_retries:
                retry_after = float(response.headers.get("Retry-After", "1"))
                backoff = max(retry_after, 0.25 * (2**attempt))
                self._sleep(min(backoff, STORE_MAX_BACKOFF_SECONDS))
                continue

            if response.status_code >= 400:
                raise StoreApiError(response.status_code, _extract_error_detail(response))

            return response.json()

        raise StoreApiError(429, f"Exceeded max 429 retries for {method} {path}")

    def list_products(
        self, category: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        return self._request("GET", "/products", params={"category": category, "status": status})

    def get_product(self, product_id: str) -> dict[str, Any]:
        return self._request("GET", f"/products/{product_id}")

    def get_product_or_none(self, product_id: str) -> dict[str, Any] | None:
        """Fetch a product by ID, returning None if missing or unreachable."""
        if not product_id:
            return None
        try:
            return self.get_product(product_id)
        except StoreApiError:
            return None

    def list_metrics(
        self,
        product_id: str | None = None,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/metrics",
            params={
                "product_id": product_id,
                "category": category,
                "start_date": start_date,
                "end_date": end_date,
            },
        )

    def list_change_history(
        self, product_id: str | None = None, since: str | None = None
    ) -> list[dict[str, Any]]:
        return self._request(
            "GET", "/change-history", params={"product_id": product_id, "since": since}
        )

    def list_restock_orders(
        self, product_id: str | None = None, status: str | None = None
    ) -> list[dict[str, Any]]:
        return self._request(
            "GET", "/restock-orders", params={"product_id": product_id, "status": status}
        )

    def update_price_verified(self, product_id: str, price: float, reason: str) -> WriteOutcome:
        target_price = round(float(price), 2)
        try:
            before = self.get_product(product_id)
        except StoreApiError as exc:
            return WriteOutcome(False, False, None, None, 0, str(exc))

        last_after: dict[str, Any] | None = None
        total_attempts = self._price_verify_retries + 1
        for attempt in range(1, total_attempts + 1):
            try:
                self._request(
                    "PATCH",
                    f"/products/{product_id}/price",
                    json_body={"price": target_price, "reason": reason},
                )
                last_after = self.get_product(product_id)
            except StoreApiError as exc:
                return WriteOutcome(False, False, before, last_after, attempt, str(exc))

            if round(float(last_after["price"]), 2) == target_price:
                return WriteOutcome(True, True, before, last_after, attempt, None)

        actual = last_after["price"] if last_after else "unknown"
        return WriteOutcome(
            succeeded=False,
            readback_verified=False,
            before_state=before,
            after_state=last_after,
            attempts=total_attempts,
            error=(
                f"Silent price write failure for {product_id}: requested {target_price:.2f}, "
                f"read back {actual} after {total_attempts} attempts."
            ),
        )

    def update_status_verified(self, product_id: str, status: str, reason: str) -> WriteOutcome:
        try:
            before = self.get_product(product_id)
            self._request(
                "PATCH",
                f"/products/{product_id}/status",
                json_body={"status": status, "reason": reason},
            )
        except StoreApiError as exc:
            return WriteOutcome(False, False, None, None, 1, str(exc))

        deadline = self._clock() + self._status_poll_timeout
        polls = 0
        latest: dict[str, Any] | None = None
        while True:
            polls += 1
            try:
                latest = self.get_product(product_id)
            except StoreApiError as exc:
                return WriteOutcome(False, False, before, latest, polls, str(exc))

            if latest.get("status") == status:
                return WriteOutcome(True, True, before, latest, polls, None)

            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            self._sleep(min(self._status_poll_interval, remaining))

        actual = latest.get("status") if latest else "unknown"
        return WriteOutcome(
            succeeded=False,
            readback_verified=False,
            before_state=before,
            after_state=latest,
            attempts=polls,
            error=(
                f"Status propagation timeout for {product_id}: expected '{status}', "
                f"read back '{actual}'."
            ),
        )

    def create_restock_order_verified(
        self, product_id: str, quantity: int, reason: str
    ) -> WriteOutcome:
        try:
            before = self.get_product(product_id)
            created = self._request(
                "POST",
                "/restock-orders",
                json_body={"product_id": product_id, "quantity": quantity, "reason": reason},
            )
            orders = self.list_restock_orders(product_id=product_id, status="open")
        except StoreApiError as exc:
            return WriteOutcome(False, False, None, None, 1, str(exc))

        matching = [
            o
            for o in orders
            if o.get("id") == created.get("id") and o.get("quantity") == quantity
        ]
        if not matching:
            return WriteOutcome(
                succeeded=False,
                readback_verified=False,
                before_state=before,
                after_state={"created": created, "open_orders": orders},
                attempts=1,
                error=f"Restock order {created.get('id')} not found on read-back.",
            )

        return WriteOutcome(
            succeeded=True,
            readback_verified=True,
            before_state=before,
            after_state={"order": matching[0]},
            attempts=1,
            error=None,
        )
