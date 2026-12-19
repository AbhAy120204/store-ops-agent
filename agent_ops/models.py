from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

PolicyDecisionKind = Literal["allow", "ask", "block"]
RunStatus = Literal["running", "awaiting_review", "completed", "partial_failure", "failed"]
RunStage = Literal[
    "investigating",
    "proposing",
    "awaiting_review",
    "executing",
    "reporting",
    "finished",
]
WriteToolName = Literal["update_price", "update_status", "create_restock_order"]
ApprovalStatus = Literal["pending", "approved", "edited", "rejected", "blocked"]
ExecutionStatus = Literal["pending", "succeeded", "failed", "skipped"]
TraceEventType = Literal[
    "run_started",
    "llm_call",
    "tool_call",
    "policy_decision",
    "review_requested",
    "review_received",
    "write_executed",
    "readback_verified",
    "run_finished",
    "error",
]


class PolicyResult(BaseModel):
    decision: PolicyDecisionKind
    reason: str
    rule: str | None = None


class ProposedAction(BaseModel):
    id: str
    tool_name: WriteToolName
    product_id: str
    arguments: dict[str, Any]
    evidence: str
    reasoning: str
    policy_decision: PolicyDecisionKind = "ask"
    policy_reason: str = ""
    approval_status: ApprovalStatus = "pending"
    review_comment: str | None = None
    execution_status: ExecutionStatus = "pending"
    readback_verified: bool = False
    before_state: dict[str, Any] | None = None
    after_state: dict[str, Any] | None = None
    error: str | None = None


class CreateRunRequest(BaseModel):
    request: str = Field(..., min_length=3, description="Natural-language store ops task.")


class CreateRunResponse(BaseModel):
    run_id: str
    status: RunStatus
    stage: RunStage


class ReviewActionDecision(BaseModel):
    action_id: str
    decision: Literal["approve", "edit", "reject"]
    edited_arguments: dict[str, Any] | None = None
    comment: str | None = None


class ReviewRequest(BaseModel):
    decision: Literal["approve_all", "reject_all"] | None = None
    comment: str | None = None
    actions: list[ReviewActionDecision] | None = None


class RunSummaryResponse(BaseModel):
    run_id: str
    request: str
    status: RunStatus
    stage: RunStage
    revision_count: int
    proposed_actions: list[ProposedAction]
    diagnosis_summary: str | None = None
    error: str | None = None


class TraceEvent(BaseModel):
    seq: int
    timestamp: str
    event_type: TraceEventType
    node: str
    payload: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class FinalReport(BaseModel):
    run_id: str
    request: str
    overall_status: Literal["completed", "partial_failure", "failed"]
    summary: str
    findings: list[dict[str, Any]] = Field(default_factory=list)
    actions_applied: list[dict[str, Any]] = Field(default_factory=list)
    actions_failed: list[dict[str, Any]] = Field(default_factory=list)
    actions_skipped_or_blocked: list[dict[str, Any]] = Field(default_factory=list)
    grounding_check: dict[str, Any] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
