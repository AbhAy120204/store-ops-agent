from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException

from agent_ops.config import AgentSettings
from agent_ops.graph import StoreOpsGraphRunner
from agent_ops.llm import GeminiProvider, LLMProvider
from agent_ops.models import (
    CreateRunRequest,
    CreateRunResponse,
    FinalReport,
    ProposedAction,
    ReviewRequest,
    RunSummaryResponse,
    TraceEvent,
)
from agent_ops.persistence import RunStore
from agent_ops.policy import PolicyEngine
from agent_ops.store_client import StoreApiError, StoreClient


class _LazyGeminiProvider:
    """Delays Gemini API key validation until an LLM call is actually executed."""

    def __init__(self, settings: AgentSettings) -> None:
        self._settings = settings
        self._inner: GeminiProvider | None = None

    def generate_step(self, system_prompt: str, messages: list[dict[str, Any]], tools: Any) -> Any:
        if self._inner is None:
            self._inner = GeminiProvider(
                api_key=self._settings.gemini_api_key,
                model=self._settings.gemini_model,
            )
        return self._inner.generate_step(system_prompt, messages, tools)


def create_agent_app(
    settings: AgentSettings | None = None,
    store_client: StoreClient | None = None,
    llm: LLMProvider | None = None,
) -> FastAPI:
    """Build the FastAPI service for the Store Operations Agent."""
    cfg = settings or AgentSettings.from_env()
    owns_client = store_client is None
    client = store_client or StoreClient(
        base_url=cfg.store_api_url,
        status_poll_timeout_seconds=cfg.status_poll_timeout_seconds,
        status_poll_interval_seconds=cfg.status_poll_interval_seconds,
        price_verify_retries=cfg.price_verify_retries,
    )
    run_store = RunStore(cfg.db_path)
    policy = PolicyEngine(
        max_price_change_pct=cfg.max_price_change_pct,
        max_restock_total_usd=cfg.max_restock_total_usd,
    )
    provider: LLMProvider = llm or _LazyGeminiProvider(cfg)
    runner = StoreOpsGraphRunner(cfg, client, provider, run_store, policy=policy)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            runner.close()
            run_store.close()
            if owns_client:
                client.close()

    app = FastAPI(
        title="Store Operations Agent Service",
        version="0.1.0",
        description="LangGraph + Gemini + Read-Only SQLite Store Operations Agent with HITL.",
        lifespan=lifespan,
    )
    app.state.run_store = run_store
    app.state.runner = runner
    app.state.policy = policy
    app.state.store_client = client

    _register_routes(app)
    return app


def _register_routes(app: FastAPI) -> None:
    _register_run_lifecycle_routes(app)
    _register_review_and_report_routes(app)


def _register_run_lifecycle_routes(app: FastAPI) -> None:
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/runs", response_model=CreateRunResponse, status_code=201)
    def create_run(body: CreateRunRequest) -> CreateRunResponse:
        run_store: RunStore = app.state.run_store
        runner: StoreOpsGraphRunner = app.state.runner
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        run_store.create_run(run_id, body.request)
        _run_with_error_capture(
            run_store, run_id, "api", lambda: runner.start_run(run_id, body.request)
        )

        summary = run_store.get_run(run_id)
        if summary is None:
            raise HTTPException(status_code=500, detail="Run record disappeared.")
        return CreateRunResponse(run_id=run_id, status=summary.status, stage=summary.stage)

    @app.get("/runs/{run_id}", response_model=RunSummaryResponse)
    def get_run(run_id: str) -> RunSummaryResponse:
        run_store: RunStore = app.state.run_store
        summary = run_store.get_run(run_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return summary

    @app.get("/runs/{run_id}/events", response_model=list[TraceEvent])
    def get_run_events(run_id: str) -> list[TraceEvent]:
        run_store: RunStore = app.state.run_store
        if run_store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run_store.list_events(run_id)


def _register_review_and_report_routes(app: FastAPI) -> None:

    @app.post("/runs/{run_id}/review", response_model=RunSummaryResponse)
    def review_run(run_id: str, body: ReviewRequest) -> RunSummaryResponse:
        run_store: RunStore = app.state.run_store
        runner: StoreOpsGraphRunner = app.state.runner
        summary = run_store.get_run(run_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        if summary.status != "awaiting_review":
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is in status '{summary.status}', not 'awaiting_review'.",
            )

        _validate_review_edits(app, run_id, summary.proposed_actions, body)
        _run_with_error_capture(
            run_store, run_id, "api_review", lambda: runner.resume_review(run_id, body)
        )

        updated = run_store.get_run(run_id)
        if updated is None:
            raise HTTPException(status_code=500, detail="Run record disappeared.")
        return updated

    @app.get("/runs/{run_id}/report", response_model=FinalReport)
    def get_run_report(run_id: str) -> FinalReport:
        run_store: RunStore = app.state.run_store
        summary = run_store.get_run(run_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        if summary.status in ("running", "awaiting_review"):
            raise HTTPException(
                status_code=409,
                detail=f"Report unavailable while run status is '{summary.status}'.",
            )
        report = run_store.get_report(run_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Report not found for run '{run_id}'.")
        return report


def _validate_review_edits(
    app: FastAPI,
    run_id: str,
    actions: list[ProposedAction],
    body: ReviewRequest,
) -> None:
    if not body.actions:
        return
    policy: PolicyEngine = app.state.policy
    client: StoreClient = app.state.store_client
    run_store: RunStore = app.state.run_store
    by_id = {a.id: a for a in actions}
    for decision in body.actions:
        action = by_id.get(decision.action_id)
        if action is None:
            raise HTTPException(status_code=422, detail=f"Unknown action_id '{decision.action_id}'.")
        if decision.decision != "edit":
            continue
        merged = {**action.arguments, **(decision.edited_arguments or {})}
        product = client.get_product_or_none(action.product_id)
        policy_res = policy.evaluate(action.tool_name, merged, product=product)
        run_store.append_event(
            run_id,
            "policy_decision",
            "api_review_edit",
            {"action_id": action.id, "arguments": merged, **policy_res.model_dump()},
        )
        if policy_res.decision == "block":
            raise HTTPException(status_code=422, detail=policy_res.reason)


def _run_with_error_capture(
    run_store: RunStore,
    run_id: str,
    node: str,
    fn: Callable[[], None],
) -> None:
    """Execute a graph step and persist clean failure state if an expected runtime error occurs."""
    try:
        fn()
    except (StoreApiError, ValueError, RuntimeError, OSError) as exc:
        run_store.append_event(run_id, "error", node, {"error": str(exc)})
        run_store.update_run_status(run_id, "failed", "finished", error=str(exc))


def run() -> None:
    """Start the Store Operations Agent FastAPI server."""
    settings = AgentSettings.from_env()
    uvicorn.run(create_agent_app(settings), host="127.0.0.1", port=settings.agent_api_port)
