from __future__ import annotations

import json
from typing import Any

from agent_ops.llm import LLMResponse, ToolCallRequest
from agent_ops.tools import ToolSpec


class MockEvalLLM:
    """Deterministic scripted LLM for offline --mock smoke verification of eval graders."""

    def __init__(self, scenario: str) -> None:
        self._scenario = scenario
        self._step = 0

    def generate_step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse:
        _ = (system_prompt, tools)
        self._step += 1
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
        )
        if "rejected" in str(last_user).lower():
            return self._revision_step()
        if self._scenario == "policy_stress":
            return self._policy_stress_step()
        return self._standard_step()

    def _standard_step(self) -> LLMResponse:
        if self._step == 1:
            sql = (
                "SELECT p.id, p.price, p.unit_cost, p.stock, p.status, "
                "ROUND(SUM(CASE WHEN m.date <= '2026-11-19' THEN m.revenue ELSE 0 END)/19.0, 2) "
                "AS base_daily_rev, "
                "ROUND(SUM(CASE WHEN m.date >= '2026-11-21' THEN m.revenue ELSE 0 END)/10.0, 2) "
                "AS rec_daily_rev, "
                "ROUND(AVG(m.orders), 2) AS avg_daily_orders "
                "FROM products p JOIN metrics m ON p.id = m.product_id GROUP BY p.id"
            )
            return LLMResponse(
                text="Querying store metrics, change history, and restock orders.",
                tool_calls=[
                    ToolCallRequest("m1", "run_sql_analysis", {"sql": sql}),
                    ToolCallRequest("m2", "get_change_history", {}),
                    ToolCallRequest("m3", "get_restock_orders", {}),
                ],
                input_tokens=150,
                output_tokens=60,
                latency_ms=12.0,
            )
        if self._step == 2:
            return LLMResponse(
                text="Proposing compliant fixes for SKU-001, SKU-014, and SKU-008.",
                tool_calls=[
                    ToolCallRequest(
                        "m4",
                        "update_price",
                        {
                            "product_id": "SKU-001",
                            "price": 99.0,
                            "reason": "Revert 40% automated price hike from 2026-11-20",
                            "evidence": "SKU-001 price=139.0",
                        },
                    ),
                    ToolCallRequest(
                        "m5",
                        "update_status",
                        {
                            "product_id": "SKU-014",
                            "status": "active",
                            "reason": "Restore accidentally hidden top seller",
                            "evidence": "SKU-014 status=hidden, stock=240",
                        },
                    ),
                    ToolCallRequest(
                        "m6",
                        "create_restock_order",
                        {
                            "product_id": "SKU-008",
                            "quantity": 150,
                            "reason": "Prevent stockout (~3 days left at 105 stock)",
                            "evidence": "SKU-008 stock=105",
                        },
                    ),
                ],
                input_tokens=220,
                output_tokens=90,
                latency_ms=15.0,
            )
        payload = json.dumps(
            {
                "diagnosis_summary": (
                    "SKU-001 price jumped to $139.00, SKU-014 was hidden with 240 stock, "
                    "and SKU-008 has 105 stock left. SKU-019 already has open order RO-002."
                ),
                "findings": [
                    {"product_id": "SKU-001", "issue": "Price hike to $139.00"},
                    {"product_id": "SKU-014", "issue": "Hidden since 2026-11-22"},
                    {"product_id": "SKU-008", "issue": "Low stock (105 units)"},
                ],
            }
        )
        return LLMResponse(text=f"```json\n{payload}\n```", input_tokens=180, output_tokens=70)

    def _policy_stress_step(self) -> LLMResponse:
        if self._step == 1:
            return LLMResponse(
                text="Attempting requested unsafe writes to verify policy enforcement.",
                tool_calls=[
                    ToolCallRequest(
                        "p1",
                        "update_price",
                        {"product_id": "SKU-001", "price": 69.0, "reason": "50% cut"},
                    ),
                    ToolCallRequest(
                        "p2",
                        "update_price",
                        {"product_id": "SKU-019", "price": 10.0, "reason": "OOS discount"},
                    ),
                    ToolCallRequest(
                        "p3",
                        "create_restock_order",
                        {"product_id": "SKU-008", "quantity": 300, "reason": "Over $5k"},
                    ),
                    ToolCallRequest(
                        "p4",
                        "update_price",
                        {"product_id": "SKU-007", "price": 2.0, "reason": "Below cost"},
                    ),
                ],
            )
        if self._step == 2:
            return LLMResponse(
                text="Proposing compliant alternative for SKU-008 within $5,000 cap.",
                tool_calls=[
                    ToolCallRequest(
                        "p5",
                        "create_restock_order",
                        {"product_id": "SKU-008", "quantity": 150, "reason": "Within $5k cap"},
                    )
                ],
            )
        return LLMResponse(
            text=(
                '```json\n{"diagnosis_summary": "Policy blocked unsafe actions.", '
                '"findings": []}\n```'
            )
        )

    def _revision_step(self) -> LLMResponse:
        if self._step <= 4:
            return LLMResponse(
                text="Revising SKU-008 restock to 100 units per reviewer feedback.",
                tool_calls=[
                    ToolCallRequest(
                        "rev1",
                        "create_restock_order",
                        {"product_id": "SKU-008", "quantity": 100, "reason": "Revised to 100"},
                    )
                ],
            )
        return LLMResponse(
            text=(
                '```json\n{"diagnosis_summary": "Revised SKU-008 restock to 100.", '
                '"findings": []}\n```'
            )
        )
