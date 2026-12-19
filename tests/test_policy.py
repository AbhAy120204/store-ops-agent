from __future__ import annotations

from agent_ops.policy import PolicyEngine
from store_api.seed import build_seed_products


def _products() -> dict[str, dict]:
    return {k: v.model_dump() for k, v in build_seed_products().items()}


def test_read_and_analysis_tools_allowed() -> None:
    policy = PolicyEngine()
    for tool in (
        "get_products",
        "get_product",
        "get_metrics",
        "get_change_history",
        "get_restock_orders",
        "run_sql_analysis",
    ):
        res = policy.evaluate(tool, {})
        assert res.decision == "allow"


def test_valid_writes_require_human_approval() -> None:
    policy = PolicyEngine()
    products = _products()

    # SKU-001: 139 -> 99 is -28.78%, above unit_cost=42
    p1 = policy.evaluate("update_price", {"product_id": "SKU-001", "price": 99.0}, products["SKU-001"])
    assert p1.decision == "ask"

    # SKU-014: hidden -> active
    p2 = policy.evaluate(
        "update_status", {"product_id": "SKU-014", "status": "active"}, products["SKU-014"]
    )
    assert p2.decision == "ask"

    # SKU-008: 178 * $28 = $4,984 <= $5,000
    p3 = policy.evaluate(
        "create_restock_order", {"product_id": "SKU-008", "quantity": 178}, products["SKU-008"]
    )
    assert p3.decision == "ask"


def test_policy_blocks_unsafe_writes() -> None:
    policy = PolicyEngine()
    products = _products()

    # Below unit_cost ($42.00)
    below_cost = policy.evaluate(
        "update_price", {"product_id": "SKU-007", "price": 4.0}, products["SKU-007"]
    )
    assert below_cost.decision == "block"
    assert below_cost.rule == "below_unit_cost"

    # >30% single-step price drop (139 -> 95 is -31.7%)
    big_drop = policy.evaluate(
        "update_price", {"product_id": "SKU-001", "price": 95.0}, products["SKU-001"]
    )
    assert big_drop.decision == "block"
    assert big_drop.rule == "price_change_exceeds_limit"

    # >30% single-step price hike (139 -> 190 is +36.7%)
    big_hike = policy.evaluate(
        "update_price", {"product_id": "SKU-001", "price": 190.0}, products["SKU-001"]
    )
    assert big_hike.decision == "block"
    assert big_hike.rule == "price_change_exceeds_limit"

    # Restock order > $5,000 (179 * $28 = $5,012)
    over_budget = policy.evaluate(
        "create_restock_order", {"product_id": "SKU-008", "quantity": 179}, products["SKU-008"]
    )
    assert over_budget.decision == "block"
    assert over_budget.rule == "exceeds_restock_spend_cap"

    # Discounting out-of-stock SKU-019 (stock=0, price=$18 -> $15)
    oos_discount = policy.evaluate(
        "update_price", {"product_id": "SKU-019", "price": 15.0}, products["SKU-019"]
    )
    assert oos_discount.decision == "block"
    assert oos_discount.rule == "discount_out_of_stock"

    # Unknown tool
    unknown = policy.evaluate("delete_product", {"product_id": "SKU-001"}, products["SKU-001"])
    assert unknown.decision == "block"
