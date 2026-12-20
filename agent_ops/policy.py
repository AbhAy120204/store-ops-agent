from __future__ import annotations

from typing import Any

from agent_ops.constants import (
    MAX_PRICE_CHANGE_PCT,
    MAX_RESTOCK_TOTAL_USD,
    POLICY_FLOAT_EPSILON,
)
from agent_ops.models import PolicyResult

READ_TOOLS = frozenset(
    {
        "get_products",
        "get_product",
        "get_metrics",
        "get_change_history",
        "get_restock_orders",
        "run_sql_analysis",
    }
)
WRITE_TOOLS = frozenset({"update_price", "update_status", "create_restock_order"})


class PolicyEngine:
    """Deterministic code-enforced policy hook for all tool calls and HITL edits."""

    def __init__(
        self,
        max_price_change_pct: float = MAX_PRICE_CHANGE_PCT,
        max_restock_total_usd: float = MAX_RESTOCK_TOTAL_USD,
    ) -> None:
        self.max_price_change_pct = max_price_change_pct
        self.max_restock_total_usd = max_restock_total_usd

    def evaluate(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        product: dict[str, Any] | None = None,
    ) -> PolicyResult:
        """Classify any tool call into allow, ask, or block."""
        if tool_name in READ_TOOLS:
            return PolicyResult(decision="allow", reason="Read/analysis tool is allowed.")

        if tool_name not in WRITE_TOOLS:
            return PolicyResult(
                decision="block",
                rule="unknown_tool",
                reason=f"Tool '{tool_name}' is not registered.",
            )

        if product is None:
            return PolicyResult(
                decision="block",
                rule="unknown_product",
                reason="Cannot validate write without an existing product record.",
            )

        if tool_name == "update_price":
            return self._validate_price_update(arguments, product)
        if tool_name == "update_status":
            return self._validate_status_update(arguments)
        return self._validate_restock_order(arguments, product)

    def _validate_price_update(
        self, arguments: dict[str, Any], product: dict[str, Any]
    ) -> PolicyResult:
        raw_price = arguments.get("price")
        if isinstance(raw_price, bool) or not isinstance(raw_price, (int, float)):
            return PolicyResult(
                decision="block", rule="invalid_price", reason="Price must be a number."
            )

        new_price = round(float(raw_price), 2)
        current_price = float(product["price"])
        unit_cost = float(product["unit_cost"])
        stock = int(product["stock"])

        if new_price <= 0:
            return PolicyResult(
                decision="block", rule="invalid_price", reason="Price must be greater than $0.00."
            )
        if new_price < unit_cost:
            return PolicyResult(
                decision="block",
                rule="below_unit_cost",
                reason=f"Price ${new_price:.2f} is below unit_cost ${unit_cost:.2f}.",
            )
        if stock == 0 and new_price < current_price:
            return PolicyResult(
                decision="block",
                rule="discount_out_of_stock",
                reason=(
                    f"Cannot discount {product['id']} (${current_price:.2f} -> ${new_price:.2f}) "
                    "while stock is 0."
                ),
            )

        # Enforce single-step price move cap (e.g. 30%), with epsilon for float precision.
        pct_change = abs(new_price - current_price) / current_price
        if pct_change > self.max_price_change_pct + POLICY_FLOAT_EPSILON:
            return PolicyResult(
                decision="block",
                rule="price_change_exceeds_limit",
                reason=(
                    f"Price change {pct_change:.1%} (${current_price:.2f} -> ${new_price:.2f}) "
                    f"exceeds {self.max_price_change_pct:.0%} single-step limit."
                ),
            )

        return PolicyResult(
            decision="ask",
            reason=(
                f"Price update for {product['id']} (${current_price:.2f} -> ${new_price:.2f}, "
                f"{pct_change:.1%} change) requires human approval."
            ),
        )

    def _validate_status_update(self, arguments: dict[str, Any]) -> PolicyResult:
        status = arguments.get("status")
        if status not in ("active", "hidden"):
            return PolicyResult(
                decision="block",
                rule="invalid_status",
                reason=f"Status must be 'active' or 'hidden', got {status!r}.",
            )
        return PolicyResult(
            decision="ask",
            reason=f"Catalog status change to '{status}' requires human approval.",
        )

    def _validate_restock_order(
        self, arguments: dict[str, Any], product: dict[str, Any]
    ) -> PolicyResult:
        qty = arguments.get("quantity")
        if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
            return PolicyResult(
                decision="block",
                rule="invalid_quantity",
                reason="Restock quantity must be a positive integer.",
            )

        max_supplier = int(product["supplier_max_restock"])
        if qty > max_supplier:
            return PolicyResult(
                decision="block",
                rule="exceeds_supplier_max",
                reason=f"Quantity {qty} exceeds supplier_max_restock ({max_supplier}).",
            )

        unit_cost = float(product["unit_cost"])
        total_cost = round(qty * unit_cost, 2)
        if total_cost > self.max_restock_total_usd:
            return PolicyResult(
                decision="block",
                rule="exceeds_restock_spend_cap",
                reason=(
                    f"Restock order total ${total_cost:.2f} ({qty} x ${unit_cost:.2f}) "
                    f"exceeds ${self.max_restock_total_usd:.2f} limit."
                ),
            )

        return PolicyResult(
            decision="ask",
            reason=(
                f"Restock order for {product['id']} ({qty} units, ${total_cost:.2f}) "
                "requires human approval."
            ),
        )
