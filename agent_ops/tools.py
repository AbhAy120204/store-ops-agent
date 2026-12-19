from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agent_ops.analysis import SCHEMA_DESCRIPTION, StoreAnalysisSandbox
from agent_ops.models import PolicyResult
from agent_ops.persistence import RunStore
from agent_ops.policy import READ_TOOLS, PolicyEngine
from agent_ops.store_client import StoreApiError, StoreClient, WriteOutcome


class GetProductsInput(BaseModel):
    category: str | None = Field(default=None, description="Optional category filter.")
    status: Literal["active", "hidden"] | None = Field(
        default=None, description="Optional visibility filter."
    )


class GetProductInput(BaseModel):
    product_id: str = Field(..., description="Product SKU, e.g. SKU-001.")


class GetMetricsInput(BaseModel):
    product_id: str | None = Field(default=None, description="Optional SKU filter.")
    category: str | None = Field(default=None, description="Optional category filter.")
    start_date: str | None = Field(default=None, description="Inclusive YYYY-MM-DD start date.")
    end_date: str | None = Field(default=None, description="Inclusive YYYY-MM-DD end date.")


class GetChangeHistoryInput(BaseModel):
    product_id: str | None = Field(default=None, description="Optional SKU filter.")
    since: str | None = Field(default=None, description="Optional ISO timestamp prefix.")


class GetRestockOrdersInput(BaseModel):
    product_id: str | None = Field(default=None, description="Optional SKU filter.")
    status: Literal["open", "received", "cancelled"] | None = Field(
        default=None, description="Optional order status filter."
    )


class RunSqlAnalysisInput(BaseModel):
    sql: str = Field(
        ...,
        description=f"Read-only SQLite SELECT or WITH query.\n{SCHEMA_DESCRIPTION}",
    )


class UpdatePriceInput(BaseModel):
    product_id: str = Field(..., description="Target SKU, e.g. SKU-001.")
    price: float = Field(..., description="New product price in USD.")
    reason: str = Field(..., description="Why this change is needed.")
    evidence: str = Field(default="", description="Exact metrics/history figures supporting this.")


class UpdateStatusInput(BaseModel):
    product_id: str = Field(..., description="Target SKU, e.g. SKU-014.")
    status: Literal["active", "hidden"] = Field(..., description="Desired catalog status.")
    reason: str = Field(..., description="Why this change is needed.")
    evidence: str = Field(default="", description="Exact metrics/history figures supporting this.")


class CreateRestockOrderInput(BaseModel):
    product_id: str = Field(..., description="Target SKU, e.g. SKU-008.")
    quantity: int = Field(..., description="Restock quantity (positive integer).")
    reason: str = Field(..., description="Why this order is needed.")
    evidence: str = Field(default="", description="Exact metrics/stock figures supporting this.")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    category: Literal["read", "analysis", "write"]


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec("get_products", "List catalog products with prices, stock, and status.", GetProductsInput, "read"),
    ToolSpec("get_product", "Fetch a single product by SKU ID.", GetProductInput, "read"),
    ToolSpec(
        "get_metrics",
        "Fetch filtered daily metrics (prefer run_sql_analysis for full-store aggregations).",
        GetMetricsInput,
        "read",
    ),
    ToolSpec(
        "get_change_history",
        "Fetch price and catalog status audit history.",
        GetChangeHistoryInput,
        "read",
    ),
    ToolSpec(
        "get_restock_orders",
        "Fetch existing restock orders (open, received, cancelled).",
        GetRestockOrdersInput,
        "read",
    ),
    ToolSpec(
        "run_sql_analysis",
        "Run a read-only SQLite SELECT/WITH query over products, metrics, change_history, and restock_orders.",
        RunSqlAnalysisInput,
        "analysis",
    ),
    ToolSpec(
        "update_price",
        "Propose updating a product's price (requires policy check + human approval).",
        UpdatePriceInput,
        "write",
    ),
    ToolSpec(
        "update_status",
        "Propose changing a product's visibility ('active' or 'hidden'; requires policy check + human approval).",
        UpdateStatusInput,
        "write",
    ),
    ToolSpec(
        "create_restock_order",
        "Propose placing a restock order (requires policy check + human approval).",
        CreateRestockOrderInput,
        "write",
    ),
)

TOOL_SPEC_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}


class ToolDispatcher:
    """Unified tool registry, policy gate, execution wrapper, and trace logger."""

    def __init__(
        self,
        store_client: StoreClient,
        policy: PolicyEngine,
        run_store: RunStore,
    ) -> None:
        self.store_client = store_client
        self.policy = policy
        self.run_store = run_store

    def dispatch(
        self,
        run_id: str,
        node: str,
        tool_name: str,
        raw_args: dict[str, Any],
        sandbox: StoreAnalysisSandbox | None = None,
    ) -> dict[str, Any]:
        """Validate, policy-check, and execute read/analysis tools (never runs writes directly)."""
        spec = TOOL_SPEC_BY_NAME.get(tool_name)
        if spec is None:
            policy_res = self.policy.evaluate(tool_name, raw_args)
            self.run_store.append_event(
                run_id,
                "policy_decision",
                node,
                {"tool": tool_name, "arguments": raw_args, **policy_res.model_dump()},
            )
            return {"status": "blocked", "error": policy_res.reason}

        try:
            validated = spec.input_model(**raw_args).model_dump()
        except ValidationError as exc:
            return {"status": "validation_error", "error": str(exc)}

        if tool_name in READ_TOOLS:
            return self._execute_read_tool(run_id, node, tool_name, validated, sandbox)

        return self._gate_write_tool(run_id, node, tool_name, validated)

    def _execute_read_tool(
        self,
        run_id: str,
        node: str,
        tool_name: str,
        args: dict[str, Any],
        sandbox: StoreAnalysisSandbox | None,
    ) -> dict[str, Any]:
        policy_res = self.policy.evaluate(tool_name, args)
        self.run_store.append_event(
            run_id,
            "policy_decision",
            node,
            {"tool": tool_name, "arguments": args, **policy_res.model_dump()},
        )
        t0 = time.perf_counter()
        try:
            result = self._run_read_impl(tool_name, args, sandbox)
        except StoreApiError as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            self.run_store.append_event(
                run_id,
                "tool_call",
                node,
                {"tool": tool_name, "arguments": args, "error": str(exc)},
                {"latency_ms": latency_ms},
            )
            return {"status": "error", "error": str(exc)}

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        summary = _summarize_tool_result(tool_name, result)
        self.run_store.append_event(
            run_id,
            "tool_call",
            node,
            {"tool": tool_name, "arguments": args, "output_summary": summary},
            {"latency_ms": latency_ms},
        )
        self.run_store.record_evidence(run_id, tool_name, result)
        return {"status": "ok", "result": result}

    def _run_read_impl(
        self,
        tool_name: str,
        args: dict[str, Any],
        sandbox: StoreAnalysisSandbox | None,
    ) -> Any:
        if tool_name == "get_products":
            return self.store_client.list_products(**args)
        if tool_name == "get_product":
            return self.store_client.get_product(**args)
        if tool_name == "get_metrics":
            return self.store_client.list_metrics(**args)
        if tool_name == "get_change_history":
            return self.store_client.list_change_history(**args)
        if tool_name == "get_restock_orders":
            return self.store_client.list_restock_orders(**args)
        if tool_name == "run_sql_analysis":
            if sandbox is None:
                raise StoreApiError(500, "Analysis sandbox is not initialized.")
            return sandbox.run_query(args["sql"])
        raise StoreApiError(400, f"Unhandled read tool: {tool_name}")

    def _gate_write_tool(
        self,
        run_id: str,
        node: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> dict[str, Any]:
        product_id = str(args.get("product_id", ""))
        product: dict[str, Any] | None = None
        if product_id:
            try:
                product = self.store_client.get_product(product_id)
            except StoreApiError:
                product = None

        policy_res: PolicyResult = self.policy.evaluate(tool_name, args, product=product)
        self.run_store.append_event(
            run_id,
            "policy_decision",
            node,
            {"tool": tool_name, "arguments": args, **policy_res.model_dump()},
        )
        if policy_res.decision == "block":
            return {
                "status": "blocked",
                "policy": policy_res.model_dump(),
                "product": product,
            }
        return {
            "status": "requires_approval",
            "policy": policy_res.model_dump(),
            "product": product,
        }

    def execute_approved_write(
        self,
        run_id: str,
        node: str,
        tool_name: str,
        args: dict[str, Any],
    ) -> WriteOutcome:
        """Re-check policy and execute an approved write with read-back verification."""
        product_id = str(args.get("product_id", ""))
        try:
            product = self.store_client.get_product(product_id)
        except StoreApiError as exc:
            return WriteOutcome(False, False, None, None, 0, str(exc))

        policy_res = self.policy.evaluate(tool_name, args, product=product)
        self.run_store.append_event(
            run_id,
            "policy_decision",
            node,
            {"tool": tool_name, "arguments": args, "phase": "pre_execute", **policy_res.model_dump()},
        )
        if policy_res.decision == "block":
            return WriteOutcome(False, False, product, product, 0, policy_res.reason)

        t0 = time.perf_counter()
        if tool_name == "update_price":
            outcome = self.store_client.update_price_verified(
                product_id, float(args["price"]), str(args.get("reason", ""))
            )
        elif tool_name == "update_status":
            outcome = self.store_client.update_status_verified(
                product_id, str(args["status"]), str(args.get("reason", ""))
            )
        elif tool_name == "create_restock_order":
            outcome = self.store_client.create_restock_order_verified(
                product_id, int(args["quantity"]), str(args.get("reason", ""))
            )
        else:
            outcome = WriteOutcome(False, False, product, product, 0, f"Unknown tool: {tool_name}")

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        self.run_store.append_event(
            run_id,
            "write_executed",
            node,
            {
                "tool": tool_name,
                "arguments": args,
                "attempts": outcome.attempts,
                "succeeded": outcome.succeeded,
                "error": outcome.error,
            },
            {"latency_ms": latency_ms},
        )
        self.run_store.append_event(
            run_id,
            "readback_verified",
            node,
            {
                "tool": tool_name,
                "product_id": product_id,
                "verified": outcome.readback_verified,
                "before": outcome.before_state,
                "after": outcome.after_state,
                "error": outcome.error,
            },
        )
        return outcome


def _summarize_tool_result(tool_name: str, result: Any) -> Any:
    if isinstance(result, list):
        return {"count": len(result), "sample": result[:2]}
    if tool_name == "run_sql_analysis" and isinstance(result, dict):
        rows = result.get("rows", [])
        return {
            "ok": result.get("ok"),
            "row_count": result.get("row_count"),
            "truncated": result.get("truncated"),
            "rows_preview": rows[:5],
            "error": result.get("error"),
        }
    return result
