from __future__ import annotations

import json
import sqlite3
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent_ops.analysis import StoreAnalysisSandbox
from agent_ops.config import AgentSettings
from agent_ops.grounding import verify_report_grounding
from agent_ops.llm import LLMProvider
from agent_ops.models import FinalReport, ProposedAction, ReviewRequest
from agent_ops.persistence import RunStore
from agent_ops.policy import PolicyEngine
from agent_ops.prompts import SYSTEM_PROMPT, parse_diagnosis_output
from agent_ops.store_client import StoreApiError, StoreClient
from agent_ops.tools import TOOL_SPECS, ToolDispatcher


class AgentGraphState(TypedDict):
    run_id: str
    request: str
    messages: list[dict[str, Any]]
    diagnosis_summary: str
    findings: list[dict[str, Any]]
    proposed_actions: list[dict[str, Any]]
    blocked_attempts: list[dict[str, Any]]
    revision_count: int
    needs_revision: bool
    report: dict[str, Any] | None


class StoreOpsGraphRunner:
    """LangGraph orchestrator with durable SqliteSaver HITL and deterministic policy gates."""

    def __init__(
        self,
        settings: AgentSettings,
        store_client: StoreClient,
        llm: LLMProvider,
        run_store: RunStore,
        policy: PolicyEngine | None = None,
    ) -> None:
        self.settings = settings
        self.store_client = store_client
        self.llm = llm
        self.run_store = run_store
        self.policy = policy or PolicyEngine(
            max_price_change_pct=settings.max_price_change_pct,
            max_restock_total_usd=settings.max_restock_total_usd,
        )
        self.dispatcher = ToolDispatcher(store_client, self.policy, run_store)
        self._ckpt_conn = sqlite3.connect(str(settings.db_path), check_same_thread=False)
        self._ckpt_conn.execute("PRAGMA journal_mode=WAL")
        self._ckpt_conn.execute("PRAGMA busy_timeout=5000")
        self._checkpointer = SqliteSaver(self._ckpt_conn)
        self.graph = self._build_graph()

    def close(self) -> None:
        self._ckpt_conn.close()

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentGraphState)
        builder.add_node("investigate_and_propose", self._node_investigate_and_propose)
        builder.add_node("prepare_review", self._node_prepare_review)
        builder.add_node("human_review", self._node_human_review)
        builder.add_node("execute_and_verify", self._node_execute_and_verify)
        builder.add_node("build_report", self._node_build_report)

        builder.add_edge(START, "investigate_and_propose")
        builder.add_conditional_edges(
            "investigate_and_propose",
            _route_after_propose,
            {"prepare_review": "prepare_review", "build_report": "build_report"},
        )
        builder.add_edge("prepare_review", "human_review")
        builder.add_conditional_edges(
            "human_review",
            _route_after_review,
            {
                "investigate_and_propose": "investigate_and_propose",
                "execute_and_verify": "execute_and_verify",
            },
        )
        builder.add_edge("execute_and_verify", "build_report")
        builder.add_edge("build_report", END)
        return builder.compile(checkpointer=self._checkpointer)

    def start_run(self, run_id: str, request: str) -> None:
        """Execute graph until HITL interrupt or completion."""
        self.run_store.append_event(
            run_id, "run_started", "start", {"request": request}
        )
        initial_state: AgentGraphState = {
            "run_id": run_id,
            "request": request,
            "messages": [{"role": "user", "content": request}],
            "diagnosis_summary": "",
            "findings": [],
            "proposed_actions": [],
            "blocked_attempts": [],
            "revision_count": 0,
            "needs_revision": False,
            "report": None,
        }
        config = {"configurable": {"thread_id": run_id}}
        self.graph.invoke(initial_state, config=config)

    def resume_review(self, run_id: str, review: ReviewRequest) -> None:
        """Resume a paused run from durable checkpointer with human review decisions."""
        config = {"configurable": {"thread_id": run_id}}
        self.graph.invoke(Command(resume=review.model_dump()), config=config)

    def _node_investigate_and_propose(self, state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        self.run_store.update_run_status(run_id, "running", "investigating")
        messages = list(state["messages"])
        proposed: list[ProposedAction] = []
        blocked = list(state["blocked_attempts"])
        final_text = ""

        sandbox = StoreAnalysisSandbox.from_store_client(self.store_client)
        try:
            for step in range(self.settings.max_investigation_steps):
                llm_resp = self.llm.generate_step(SYSTEM_PROMPT, messages, TOOL_SPECS)
                self.run_store.append_event(
                    run_id,
                    "llm_call",
                    "investigate_and_propose",
                    {
                        "step": step + 1,
                        "text_preview": llm_resp.text[:300],
                        "tool_calls": [tc.name for tc in llm_resp.tool_calls],
                    },
                    {
                        "latency_ms": llm_resp.latency_ms,
                        "input_tokens": llm_resp.input_tokens,
                        "output_tokens": llm_resp.output_tokens,
                    },
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_resp.text,
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in llm_resp.tool_calls
                        ],
                        "raw_content": llm_resp.raw_content,
                    }
                )
                if not llm_resp.tool_calls:
                    final_text = llm_resp.text
                    break

                for tc in llm_resp.tool_calls:
                    tool_result = self._handle_tool_call(
                        run_id, tc.name, tc.arguments, sandbox, proposed, blocked
                    )
                    messages.append({"role": "tool", "name": tc.name, "result": tool_result})
            if not final_text:
                final_resp = self.llm.generate_step(SYSTEM_PROMPT, messages, ())
                self.run_store.append_event(
                    run_id,
                    "llm_call",
                    "investigate_and_propose",
                    {"step": "final_summary", "text_preview": final_resp.text[:300]},
                    {
                        "latency_ms": final_resp.latency_ms,
                        "input_tokens": final_resp.input_tokens,
                        "output_tokens": final_resp.output_tokens,
                    },
                )
                final_text = final_resp.text
        finally:
            sandbox.close()

        summary, findings = parse_diagnosis_output(final_text)
        self.run_store.update_run_status(run_id, "running", "proposing")
        self.run_store.save_proposals(run_id, summary, proposed, state["revision_count"])
        return {
            "messages": messages,
            "diagnosis_summary": summary,
            "findings": findings,
            "proposed_actions": [a.model_dump() for a in proposed],
            "blocked_attempts": blocked,
            "needs_revision": False,
        }

    def _handle_tool_call(
        self,
        run_id: str,
        tool_name: str,
        raw_args: dict[str, Any],
        sandbox: StoreAnalysisSandbox,
        proposed: list[ProposedAction],
        blocked: list[dict[str, Any]],
    ) -> dict[str, Any]:
        dispatched = self.dispatcher.dispatch(
            run_id, "investigate_and_propose", tool_name, raw_args, sandbox
        )
        status = dispatched.get("status")
        if status == "requires_approval":
            action = _build_proposed_action(tool_name, raw_args, dispatched, len(proposed) + 1)
            _upsert_proposed_action(proposed, action)
            return {
                "status": "queued_for_human_approval",
                "action_id": action.id,
                "policy": dispatched["policy"],
            }
        if status == "blocked":
            blocked.append({"tool": tool_name, "arguments": raw_args, **dispatched["policy"]})
        return dispatched

    def _node_prepare_review(self, state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        self.run_store.update_run_status(run_id, "awaiting_review", "awaiting_review")
        self.run_store.append_event(
            run_id,
            "review_requested",
            "prepare_review",
            {"proposed_actions": state["proposed_actions"]},
        )
        return {}

    def _node_human_review(self, state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        review_raw = interrupt(
            {"run_id": run_id, "proposed_actions": state["proposed_actions"]}
        )
        review = ReviewRequest.model_validate(review_raw)
        self.run_store.append_event(
            run_id, "review_received", "human_review", review.model_dump()
        )
        actions = [ProposedAction(**a) for a in state["proposed_actions"]]
        rejected_notes = self._apply_review_decisions(actions, review)
        rev_count = state["revision_count"]
        messages = list(state["messages"])

        if rejected_notes and rev_count < self.settings.max_revision_loops:
            feedback = (
                "Human reviewer rejected part or all of the plan and requested revision.\n"
                f"Feedback: {'; '.join(rejected_notes)}\n"
                "Please revise your investigation/proposals and propose the updated set of "
                "compliant write actions."
            )
            messages.append({"role": "user", "content": feedback})
            self.run_store.save_proposals(
                run_id, state["diagnosis_summary"], actions, rev_count + 1
            )
            return {
                "messages": messages,
                "proposed_actions": [a.model_dump() for a in actions],
                "revision_count": rev_count + 1,
                "needs_revision": True,
            }

        self.run_store.save_proposals(run_id, state["diagnosis_summary"], actions, rev_count)
        return {
            "proposed_actions": [a.model_dump() for a in actions],
            "needs_revision": False,
        }

    def _apply_review_decisions(
        self, actions: list[ProposedAction], review: ReviewRequest
    ) -> list[str]:
        if review.decision == "approve_all":
            for act in actions:
                act.approval_status = "approved"
                act.review_comment = review.comment
            return []
        if review.decision == "reject_all":
            for act in actions:
                act.approval_status = "rejected"
                act.review_comment = review.comment
            return [review.comment or "All proposed actions rejected."]

        by_id = {item.action_id: item for item in (review.actions or [])}
        rejected_notes: list[str] = []
        for act in actions:
            item = by_id.get(act.id)
            if item is not None:
                note = self._apply_single_decision(act, item)
                if note is not None:
                    rejected_notes.append(note)
        return rejected_notes

    def _apply_single_decision(self, act: ProposedAction, item: Any) -> str | None:
        act.review_comment = item.comment
        if item.decision == "approve":
            act.approval_status = "approved"
            return None
        if item.decision == "edit":
            merged = {**act.arguments, **(item.edited_arguments or {})}
            product = self._safe_get_product(act.product_id)
            policy_res = self.policy.evaluate(act.tool_name, merged, product=product)
            if policy_res.decision == "block":
                act.approval_status = "blocked"
                act.policy_decision = "block"
                act.policy_reason = policy_res.reason
            else:
                act.arguments = merged
                act.approval_status = "edited"
                act.policy_reason = policy_res.reason
            return None
        if item.decision == "reject":
            act.approval_status = "rejected"
            return f"{act.id}: {item.comment or 'Rejected'}"
        return None

    def _safe_get_product(self, product_id: str) -> dict[str, Any] | None:
        try:
            return self.store_client.get_product(product_id)
        except StoreApiError:
            return None

    def _node_execute_and_verify(self, state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        self.run_store.update_run_status(run_id, "running", "executing")
        actions = [ProposedAction(**a) for a in state["proposed_actions"]]
        for act in actions:
            if act.approval_status not in ("approved", "edited"):
                act.execution_status = "skipped"
                continue
            outcome = self.dispatcher.execute_approved_write(
                run_id, "execute_and_verify", act.tool_name, act.arguments
            )
            act.before_state = outcome.before_state
            act.after_state = outcome.after_state
            act.readback_verified = outcome.readback_verified
            act.error = outcome.error
            act.execution_status = (
                "succeeded" if (outcome.succeeded and outcome.readback_verified) else "failed"
            )

        self.run_store.save_proposals(
            run_id, state["diagnosis_summary"], actions, state["revision_count"]
        )
        return {"proposed_actions": [a.model_dump() for a in actions]}

    def _node_build_report(self, state: AgentGraphState) -> dict[str, Any]:
        run_id = state["run_id"]
        self.run_store.update_run_status(run_id, "running", "reporting")
        actions = [ProposedAction(**a) for a in state["proposed_actions"]]
        applied = [
            _action_summary(a)
            for a in actions
            if a.execution_status == "succeeded" and a.readback_verified
        ]
        failed = [_action_summary(a) for a in actions if a.execution_status == "failed"]
        skipped = [
            _action_summary(a)
            for a in actions
            if a.execution_status == "skipped" or a.approval_status in ("rejected", "blocked")
        ]
        for blk in state["blocked_attempts"]:
            skipped.append({"type": "blocked_tool_call", **blk})

        overall = _determine_overall_status(actions, applied, failed)
        extra_objs = (
            [a.before_state for a in actions if a.before_state]
            + [a.after_state for a in actions if a.after_state]
            + [a.arguments for a in actions]
        )
        texts_to_check = [state["diagnosis_summary"]] + [
            json.dumps(f) for f in state["findings"]
        ]
        grounding = verify_report_grounding(
            texts_to_check,
            self.run_store.list_evidence(run_id),
            extra_verified_objects=extra_objs,
        )
        summary = _format_final_summary(state["diagnosis_summary"], overall, applied, failed)
        report = FinalReport(
            run_id=run_id,
            request=state["request"],
            overall_status=overall,
            summary=summary,
            findings=state["findings"],
            actions_applied=applied,
            actions_failed=failed,
            actions_skipped_or_blocked=skipped,
            grounding_check=grounding,
            token_usage=self.run_store.get_token_totals(run_id),
        )
        self.run_store.save_report(run_id, report)
        self.run_store.append_event(
            run_id,
            "run_finished",
            "build_report",
            {
                "overall_status": overall,
                "applied_count": len(applied),
                "failed_count": len(failed),
                "grounding_check": grounding,
            },
        )
        return {"report": report.model_dump()}


def _route_after_propose(state: AgentGraphState) -> str:
    return "prepare_review" if state["proposed_actions"] else "build_report"


def _route_after_review(state: AgentGraphState) -> str:
    return "investigate_and_propose" if state["needs_revision"] else "execute_and_verify"


def _build_proposed_action(
    tool_name: str,
    raw_args: dict[str, Any],
    dispatched: dict[str, Any],
    index: int,
) -> ProposedAction:
    policy_info = dispatched["policy"]
    evidence = str(raw_args.get("evidence") or raw_args.get("reason") or "")
    reasoning = str(raw_args.get("reason") or policy_info.get("reason") or "")
    clean_args = {k: v for k, v in raw_args.items() if k != "evidence"}
    return ProposedAction(
        id=f"ACT-{index:03d}",
        tool_name=tool_name,  # type: ignore[arg-type]
        product_id=str(raw_args.get("product_id", "")),
        arguments=clean_args,
        evidence=evidence,
        reasoning=reasoning,
        policy_decision="ask",
        policy_reason=str(policy_info.get("reason", "")),
    )


def _upsert_proposed_action(proposed: list[ProposedAction], action: ProposedAction) -> None:
    for idx, existing in enumerate(proposed):
        if existing.tool_name == action.tool_name and existing.product_id == action.product_id:
            action.id = existing.id
            proposed[idx] = action
            return
    proposed.append(action)


def _action_summary(action: ProposedAction) -> dict[str, Any]:
    return {
        "id": action.id,
        "tool_name": action.tool_name,
        "product_id": action.product_id,
        "arguments": action.arguments,
        "approval_status": action.approval_status,
        "execution_status": action.execution_status,
        "readback_verified": action.readback_verified,
        "before_state": action.before_state,
        "after_state": action.after_state,
        "error": action.error,
    }


def _determine_overall_status(
    actions: list[ProposedAction],
    applied: list[dict[str, Any]],
    failed: list[dict[str, Any]],
) -> str:
    if failed:
        return "partial_failure" if applied else "failed"
    approved_or_edited = [a for a in actions if a.approval_status in ("approved", "edited")]
    if approved_or_edited and len(applied) < len(approved_or_edited):
        return "partial_failure"
    return "completed"


def _format_final_summary(
    diagnosis_summary: str,
    overall: str,
    applied: list[dict[str, Any]],
    failed: list[dict[str, Any]],
) -> str:
    if overall == "completed":
        status_line = f"Run completed: {len(applied)} change(s) applied and read-back verified."
    elif overall == "partial_failure":
        status_line = (
            f"Run ended with partial failure: {len(applied)} change(s) verified, "
            f"{len(failed)} change(s) failed verification."
        )
    else:
        status_line = f"Run failed: {len(failed)} approved change(s) failed to apply/verify."
    return f"{status_line}\n\nDiagnosis: {diagnosis_summary}"
