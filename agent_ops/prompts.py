from __future__ import annotations

import json
import re
from typing import Any

SYSTEM_PROMPT = """You are a Store Operations AI Agent managing an e-commerce store.

Rules you MUST follow:
1. Investigate ALL 20 products thoroughly in 1-3 comprehensive `run_sql_analysis` queries
   (do NOT use `LIMIT 1` or stop after finding a single SKU!). Always check:
   - Every product's baseline (`<= '2026-11-19'`) vs recent (`>= '2026-11-21'`) revenue, orders,
     and conversion rate (do not filter `change_history` or `restock_orders` to a subset — read
     all rows from `change_history` and `restock_orders` to catch every price hike, hidden SKU,
     or existing open order).
   - Every active product's inventory runway (`ROUND(stock / NULLIF(avg_daily_orders, 0), 2)`
     days remaining) and `restock_orders`: any active SKU with `< 7` days of stock remaining
     and no existing `open` restock order is an imminent stockout risk that MUST be fixed with
     `create_restock_order` (respecting the `$5,000` spend cap and `supplier_max_restock`).
2. Every number you cite in `diagnosis_summary` and `findings` MUST appear verbatim in your
   SQL or tool outputs. Compute all percentages, differences, and daily averages inside SQL
   using `ROUND(..., 2)`. NEVER use approximate numbers (like `~16,200`) or mental math.
3. For EVERY actionable issue you find (bad price hike, accidentally hidden top seller, or
   imminent stockout with no open restock order), you MUST call the corresponding write tool
   (`update_price`, `update_status`, `create_restock_order`). Calling a write tool does NOT
   execute immediately — it passes through a deterministic policy check and queues the proposal
   for human approval.
   If a write tool call is blocked by policy (e.g. >30% price change, below unit_cost,
   discounting out-of-stock SKUs, or restock > $5,000), respect the rule and propose a
   compliant alternative if appropriate.
4. Once all investigation and write tool proposals are complete, end with a JSON block:
   ```json
   {
     "diagnosis_summary": "Concise summary citing exact SQL/tool numbers",
     "findings": [
       {"product_id": "SKU-...", "issue": "...", "evidence": "...", "recommended_action": "..."}
     ]
   }
   ```
"""

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_diagnosis_output(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract diagnosis_summary and findings from the model's final text."""
    stripped = text.strip()
    if not stripped:
        return ("Investigation completed.", [])

    candidate = stripped
    match = _JSON_BLOCK_RE.search(stripped)
    if match:
        candidate = match.group(1)

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return (stripped, [])

    if not isinstance(parsed, dict):
        return (stripped, [])

    summary = str(parsed.get("diagnosis_summary") or stripped)
    raw_findings = parsed.get("findings")
    findings = [f for f in raw_findings if isinstance(f, dict)] if isinstance(raw_findings, list) else []
    return (summary, findings)
