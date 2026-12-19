from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agent_ops.api import create_agent_app
from agent_ops.config import AgentSettings
from agent_ops.llm import LLMResponse, ToolCallRequest
from agent_ops.store_client import StoreClient
from agent_ops.tools import ToolSpec
from store_api.app import create_app
from store_api.models import FaultConfig


class ScriptedLLM:
    """Deterministic scripted LLM for testing LangGraph HITL, revisions, and grounding."""

    def __init__(self, script: list[LLMResponse]) -> None:
        self._script = list(script)
        self.calls: list[list[dict[str, Any]]] = []

    def generate_step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: tuple[ToolSpec, ...],
    ) -> LLMResponse:
        _ = (system_prompt, tools)
        self.calls.append(list(messages))
        if not self._script:
            return LLMResponse(text='{"diagnosis_summary": "Done.", "findings": []}')
        return self._script.pop(0)


def _standard_script(restock_qty: int = 150) -> list[LLMResponse]:
    sql = (
        "SELECT p.id, p.price, p.stock, p.status, "
        "ROUND(SUM(CASE WHEN m.date <= '2026-11-19' THEN m.revenue ELSE 0 END)/19.0, 2) "
        "AS base_rev, "
        "ROUND(SUM(CASE WHEN m.date >= '2026-11-21' THEN m.revenue ELSE 0 END)/10.0, 2) AS rec_rev "
        "FROM products p JOIN metrics m ON p.id = m.product_id GROUP BY p.id"
    )
    summary_json = json.dumps(
        {
            "diagnosis_summary": (
                "SKU-001 price jumped to $139.00, SKU-014 was hidden, and SKU-008 has 105 stock."
            ),
            "findings": [
                {
                    "product_id": "SKU-001",
                    "issue": "Price hiked to $139.00",
                    "evidence": "Current price $139.00",
                    "recommended_action": "Revert to $99.00",
                }
            ],
        }
    )
    return [
        LLMResponse(
            text="Running SQL analysis and checking history.",
            tool_calls=[
                ToolCallRequest("c1", "run_sql_analysis", {"sql": sql}),
                ToolCallRequest("c2", "get_change_history", {}),
                ToolCallRequest("c3", "get_restock_orders", {}),
            ],
            input_tokens=120,
            output_tokens=45,
            latency_ms=10.0,
        ),
        LLMResponse(
            text="Proposing fixes (including one blocked test call).",
            tool_calls=[
                ToolCallRequest(
                    "c4",
                    "update_price",
                    {"product_id": "SKU-019", "price": 12.0, "reason": "discount oos"},
                ),
                ToolCallRequest(
                    "c5",
                    "update_price",
                    {
                        "product_id": "SKU-001",
                        "price": 99.0,
                        "reason": "Revert bot hike",
                        "evidence": "price=139.0",
                    },
                ),
                ToolCallRequest(
                    "c6",
                    "update_status",
                    {
                        "product_id": "SKU-014",
                        "status": "active",
                        "reason": "Restore accidentally hidden SKU",
                        "evidence": "status=hidden, stock=240",
                    },
                ),
                ToolCallRequest(
                    "c7",
                    "create_restock_order",
                    {
                        "product_id": "SKU-008",
                        "quantity": restock_qty,
                        "reason": "Avoid imminent stockout",
                        "evidence": "stock=105",
                    },
                ),
            ],
            input_tokens=200,
            output_tokens=80,
            latency_ms=15.0,
        ),
        LLMResponse(text=f"```json\n{summary_json}\n```", input_tokens=180, output_tokens=60),
    ]


def _make_settings(db_path: Path) -> AgentSettings:
    return AgentSettings(
        gemini_api_key="test",
        gemini_model="gemini-2.5-flash",
        store_api_url="http://test",
        agent_api_port=8200,
        db_path=db_path,
    )


def test_hitl_survives_restart_edit_validation_and_grounding(tmp_path: Path) -> None:
    now = [100.0]

    def fake_sleep(dt: float) -> None:
        now[0] += dt

    store_app = create_app(
        FaultConfig(rate_limit_every=7, silent_price_fail_mode="first_write", status_lag_seconds=1.0),
        clock=lambda: now[0],
    )
    store_http = TestClient(store_app)
    settings = _make_settings(tmp_path / "runs.db")

    sc1 = StoreClient(
        client=store_http,
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
        status_poll_timeout_seconds=3.0,
        status_poll_interval_seconds=0.3,
    )
    with TestClient(
        create_agent_app(settings, store_client=sc1, llm=ScriptedLLM(_standard_script()))
    ) as client_1:
        created = client_1.post("/runs", json={"request": "Investigate revenue drop and fix."})
        assert created.status_code == 201
        run_id = created.json()["run_id"]
        assert created.json()["status"] == "awaiting_review"
        assert client_1.get(f"/runs/{run_id}/report").status_code == 409

    sc2 = StoreClient(
        client=store_http,
        sleep_fn=fake_sleep,
        clock_fn=lambda: now[0],
        status_poll_timeout_seconds=3.0,
        status_poll_interval_seconds=0.3,
    )
    with TestClient(
        create_agent_app(settings, store_client=sc2, llm=ScriptedLLM([]))
    ) as client_2:
        run_info = client_2.get(f"/runs/{run_id}").json()
        assert run_info["status"] == "awaiting_review"
        assert len(run_info["proposed_actions"]) == 3

        bad_edit = client_2.post(
            f"/runs/{run_id}/review",
            json={
                "actions": [
                    {
                        "action_id": "ACT-003",
                        "decision": "edit",
                        "edited_arguments": {"quantity": 250},
                    }
                ]
            },
        )
        assert bad_edit.status_code == 422

        good_review = client_2.post(
            f"/runs/{run_id}/review",
            json={
                "actions": [
                    {"action_id": "ACT-001", "decision": "approve"},
                    {"action_id": "ACT-002", "decision": "approve"},
                    {
                        "action_id": "ACT-003",
                        "decision": "edit",
                        "edited_arguments": {"quantity": 160},
                        "comment": "Bump slightly under $5k cap",
                    },
                ]
            },
        )
        assert good_review.status_code == 200
        assert good_review.json()["status"] == "completed"

        report = client_2.get(f"/runs/{run_id}/report").json()
        assert report["overall_status"] == "completed"
        assert len(report["actions_applied"]) == 3
        assert report["actions_failed"] == []
        assert report["grounding_check"]["grounded"] is True
        assert any(
            s.get("type") == "blocked_tool_call" and s.get("rule") == "discount_out_of_stock"
            for s in report["actions_skipped_or_blocked"]
        )
        events = client_2.get(f"/runs/{run_id}/events").json()
        assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
        assert any(e["event_type"] == "readback_verified" for e in events)


def test_reject_with_comment_revises_plan(tmp_path: Path) -> None:
    store_app = create_app(
        FaultConfig(rate_limit_every=0, silent_price_fail_mode="off", status_lag_seconds=0.0)
    )
    store_client = StoreClient(client=TestClient(store_app), sleep_fn=lambda _s: None)
    settings = _make_settings(tmp_path / "revise.db")

    revised_script = _standard_script(restock_qty=150) + [
        LLMResponse(
            text="Revising restock quantity per reviewer comment.",
            tool_calls=[
                ToolCallRequest(
                    "r1",
                    "create_restock_order",
                    {"product_id": "SKU-008", "quantity": 100, "reason": "Revised per feedback"},
                )
            ],
        ),
        LLMResponse(text='```json\n{"diagnosis_summary": "Revised SKU-008 to 100.", "findings": []}\n```'),
    ]
    llm = ScriptedLLM(revised_script)
    with TestClient(create_agent_app(settings, store_client=store_client, llm=llm)) as client:
        created = client.post("/runs", json={"request": "Fix store issues."})
        run_id = created.json()["run_id"]
        assert created.json()["status"] == "awaiting_review"

        rejected = client.post(
            f"/runs/{run_id}/review",
            json={"decision": "reject_all", "comment": "Only restock 100 units for SKU-008."},
        )
        assert rejected.status_code == 200
        assert rejected.json()["status"] == "awaiting_review"
        assert rejected.json()["revision_count"] == 1
        assert rejected.json()["proposed_actions"][0]["arguments"]["quantity"] == 100

        approved = client.post(
            f"/runs/{run_id}/review",
            json={"decision": "approve_all", "comment": "Looks good now."},
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "completed"


def test_silent_price_always_reports_honest_partial_failure(tmp_path: Path) -> None:
    store_app = create_app(
        FaultConfig(rate_limit_every=0, silent_price_fail_mode="always", status_lag_seconds=0.0)
    )
    store_client = StoreClient(
        client=TestClient(store_app), sleep_fn=lambda _s: None, price_verify_retries=1
    )
    settings = _make_settings(tmp_path / "partial.db")

    with TestClient(
        create_agent_app(settings, store_client=store_client, llm=ScriptedLLM(_standard_script()))
    ) as client:
        run_id = client.post("/runs", json={"request": "Fix store."}).json()["run_id"]
        resumed = client.post(f"/runs/{run_id}/review", json={"decision": "approve_all"})
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "partial_failure"

        report = client.get(f"/runs/{run_id}/report").json()
        assert report["overall_status"] == "partial_failure"
        assert len(report["actions_applied"]) == 2
        assert len(report["actions_failed"]) == 1
        assert report["actions_failed"][0]["product_id"] == "SKU-001"
        assert report["actions_failed"][0]["readback_verified"] is False
        assert "partial failure" in report["summary"].lower()
