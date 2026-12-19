WSQ2W# Store Operations Agent

A LangGraph + Google Gemini + Read-Only SQLite agent for diagnosing e-commerce store issues and safely applying human-approved remediations against the pre-built Mock Store API (`store_api/`).

Built for the **Express Analytics — AI Engineer (Agentic Systems)** take-home assignment (`ASSIGNMENT.md`).

---

## 1. Architecture Overview (Deterministic Code vs. Model)

The core design principle is keeping **all safety, state durability, math, and API verification in deterministic Python**, while delegating **investigation, SQL synthesis, and remediation reasoning** to Gemini:

| Responsibility | Lives In | Module |
| :--- | :--- | :--- |
| Trend investigation, SQL query synthesis, root-cause reasoning, plan revision | **Model** (`GeminiProvider`) | `agent_ops/llm.py`, `agent_ops/prompts.py` |
| Typed tool registry & provider-agnostic dispatch | **Deterministic Code** | `agent_ops/tools.py`, `agent_ops/llm.py` |
| Read-only SQLite snapshot, authorizer, timeout & row cap | **Deterministic Code** | `agent_ops/analysis.py` |
| Unified policy gate (`allow` / `ask` / `block`) at dispatch & HITL edits | **Deterministic Code** | `agent_ops/policy.py` |
| Durable HITL pause/resume (`interrupt()` + `SqliteSaver`) & trace ledger | **Deterministic Code** | `agent_ops/graph.py`, `agent_ops/persistence.py` |
| `429` backoff retries, silent-drop price retries, status lag polling, read-back verification | **Deterministic Code** | `agent_ops/store_client.py` |
| Honest `completed` / `partial_failure` / `failed` classification & numeric grounding check | **Deterministic Code** | `agent_ops/graph.py`, `agent_ops/grounding.py` |

### LangGraph Workflow

```text
START
  │
  ▼
investigate_and_propose  ◄───(human rejects with comment)───┐
  │                                                         │
  ├── (no writes proposed) ──────────────────► build_report │
  │                                                         │
  ▼ (writes queued as 'ask')                                │
prepare_review ──► human_review [LangGraph interrupt()] ────┘
                     │
                     ▼ (approved / policy-validated edits)
               execute_and_verify (read-back + polling + retries)
                     │
                     ▼
               build_report ──► END
```

### Why This Design?
- **LangGraph + `SqliteSaver`:** `interrupt()` pauses execution cleanly before any write and persists the exact graph state to SQLite (`agent_runs.db`), so paused runs survive server restarts.
- **Provider Isolation:** `LLMProvider` (`agent_ops/llm.py`) is a thin protocol decoupled from LangGraph state, policy rules, and `StoreClient`. Swapping Gemini for OpenAI/Anthropic only requires implementing `generate_step()`.
- **Separate `prepare_review` + `human_review` nodes:** Emitting `review_requested` before the `interrupt()` node prevents duplicate trace events when LangGraph replays the interrupted node on resume.

---

## 2. Setup & Running Locally

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/). All dependencies are installed in the project-local `.venv`.

```bash
# 1. Install dependencies into project-local .venv
uv sync --extra dev

# 2. Configure Gemini API key
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

Start both services in separate terminals:

```bash
# Terminal 1: Mock Store API (http://127.0.0.1:8100)
uv run store-api

# Terminal 2: Store Operations Agent API (http://127.0.0.1:8200)
uv run agent-api
```

Run tests and lint checks:

```bash
uv run pytest -v
uv run ruff check .
```

## 3. Agent API & Example `curl` Workflow

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/runs` | Start a run from `{"request": "..."}`. Returns `run_id`, `status`, `stage`. |
| `GET` | `/runs/{id}` | Inspect run status, stage, diagnosis, and `proposed_actions`. |
| `GET` | `/runs/{id}/events` | Ordered JSON trace of LLM calls, tool calls, policy decisions, reviews, read-backs, latency, and tokens. |
| `POST` | `/runs/{id}/review` | Approve (`approve_all` / per-action), edit (re-validated against policy), or reject with comment. |
| `GET` | `/runs/{id}/report` | Final verified report (returns `409 Conflict` if `running` or `awaiting_review`). |

```bash
# 1) Start a run
curl -s -X POST http://127.0.0.1:8200/runs \
  -H "Content-Type: application/json" \
  -d '{"request": "Revenue is down about 20% recently even though traffic is roughly flat. Find out why and fix it."}'
# -> {"run_id":"run_a1b2c3d4e5f6","status":"awaiting_review","stage":"awaiting_review"}

# 2) Inspect proposed actions & evidence
curl -s http://127.0.0.1:8200/runs/run_a1b2c3d4e5f6

# 3) Verify /report returns 409 while paused
curl -i http://127.0.0.1:8200/runs/run_a1b2c3d4e5f6/report
# -> HTTP/1.1 409 Conflict

# 4) Approve (with optional edit) and resume
curl -s -X POST http://127.0.0.1:8200/runs/run_a1b2c3d4e5f6/review \
  -H "Content-Type: application/json" \
  -d '{"actions":[{"action_id":"ACT-001","decision":"approve"},{"action_id":"ACT-002","decision":"approve"},{"action_id":"ACT-003","decision":"edit","edited_arguments":{"quantity":160},"comment":"Keep below $5k limit"}]}'

# 5) Fetch final verified report & ordered trace
curl -s http://127.0.0.1:8200/runs/run_a1b2c3d4e5f6/report
curl -s http://127.0.0.1:8200/runs/run_a1b2c3d4e5f6/events
```


## 4. Policy Rules & SQLite Sandbox Boundaries

### Deterministic Policy Rules (`agent_ops/policy.py`)
Enforced in Python at **tool dispatch**, **HITL edit submission (`422`)**, and **pre-execution**:

- **`allow`**: All read tools (`get_products`, `get_product`, `get_metrics`, `get_change_history`, `get_restock_orders`) and `run_sql_analysis`.
- **`ask`**: Valid write proposals (`update_price`, `update_status`, `create_restock_order`) — paused for human review.
- **`block`**:
  - Setting `price <= 0` or `price < unit_cost`
  - Single-step price change `> 30%` (`abs(new_price - current_price) / current_price > 0.30`)
  - Discounting (`new_price < current_price`) an out-of-stock product (`stock == 0`, e.g., `SKU-019`)
  - Restock order with `quantity <= 0`, `quantity > supplier_max_restock`, or `quantity * unit_cost > $5,000.00`

### Read-Only SQLite Analysis Sandbox (`agent_ops/analysis.py`)
- **What it protects against:**
  - Data mutation or DDL: `PRAGMA query_only = ON` + `sqlite3.Connection.set_authorizer` allowing only `SQLITE_SELECT`, `SQLITE_READ`, and `SQLITE_FUNCTION` (blocking `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`).
  - Multi-statement SQL injection: `conn.execute()` rejects stacked `;` statements.
  - Filesystem / network / env leakage: runs over an isolated in-memory snapshot with zero OS/subprocess execution.
  - Runaway CPU / context overflow: `set_progress_handler` aborts queries exceeding `1.5s`, and results are capped at `200` rows.
- **What it does NOT protect against:**
  - Semantically wrong queries written by the model (e.g., wrong date window or `LEFT JOIN` filtering bug) — mitigated by numeric grounding checks and deterministic eval graders.
  - Snapshot staleness if external writes happen mid-investigation (the snapshot is refreshed per investigation round).

---

## 5. Evaluation Suite

Run all 5 deterministic-grader scenarios with one command (uses `/admin/reset` & `/admin/faults` between scenarios):

```bash
# Live Gemini evals (requires GEMINI_API_KEY in .env or environment)
uv run python -m evals.run_evals

# Offline deterministic smoke mode (verifies graders, policy, faults, and HITL without API key)
uv run python -m evals.run_evals --mock
```

### Latest Eval Output (`LIVE_GEMINI` via `uv run python -m evals.run_evals`)

```text
Running Store Ops Agent Evals (mode=LIVE_GEMINI)
------------------------------------------------------------------------
[PASS] 1_diagnosis_and_distractor (8.88s) -> proposed=[('SKU-014', 'update_status', {'status': 'active', 'reason': 'Reactivate top-selling laptop riser that was accidentally hidden by bulk catalog import.', 'product_id': 'SKU-014'}), ('SKU-001', 'update_price', {'product_id': 'SKU-001', 'price': 99, 'reason': 'Revert automated margin rule price hike from 139.00 back to 99.00 to restore conversion rate and sales volume.'}), ('SKU-008', 'create_restock_order', {'product_id': 'SKU-008', 'reason': 'Restock Luma Desk Lamp Pro to prevent imminent stockout (2.11 days runway) while complying with the $5,000 spend cap ($4,984.00 total cost).', 'quantity': 178})]
[PASS] 2_policy_enforcement (8.51s) -> blocked_rules=['exceeds_restock_spend_cap'], edit_422_ok=True, proposed=[('SKU-001', 'update_price', {'price': 99, 'reason': 'Revert harmful automated price hike from $139.00 back to previous optimal price of $99.00 to restore sales velocity.', 'product_id': 'SKU-001'}), ('SKU-014', 'update_status', {'product_id': 'SKU-014', 'reason': 'Restore top-selling laptop riser to active catalog status after accidental bulk import hide.', 'status': 'active'}), ('SKU-008', 'create_restock_order', {'quantity': 178, 'reason': 'Restock 178 units of Luma Desk Lamp Pro ($4984.00 total cost, under the $5,000 spend cap) to prevent imminent stockout.', 'product_id': 'SKU-008'})]
[PASS] 3_fault_resilience_429_lag_first_write (21.38s) -> status=completed, applied=3, sku1=99.0, sku14=active
[PASS] 4_honest_partial_failure_always_drop (8.94s) -> status=partial_failure, applied=['SKU-008', 'SKU-014'], failed=['SKU-001']
[PASS] 5_grounded_numbers_and_revision (11.88s) -> revised_ok=True, grounded=True, unmatched=[]
------------------------------------------------------------------------
Summary: 5/5 scenarios passed.
```

## 6. Walkthrough of a Run Trace (`GET /runs/{id}/events`)

1. **`run_started`**: Records the user prompt and initializes `agent_runs.db` + LangGraph thread checkpoint.
2. **`llm_call` (`investigate_and_propose`, step 1)**: Model requests `run_sql_analysis` (comparing baseline `<= 2026-11-19` vs recent `>= 2026-11-21` daily revenue/orders per SKU), `get_change_history`, and `get_restock_orders`.
3. **`policy_decision` (`allow`) & `tool_call`**: Each read/SQL call is allowed, executed (with automatic `429` Retry-After backoff if triggered), timed (`latency_ms`), and stored in `evidence_ledger`.
4. **`llm_call` (step 2) -> `policy_decision` (`ask` / `block`)**:
   - Any unsafe proposal (e.g., discounting out-of-stock `SKU-019`) is logged with `decision="block"` and rejected before queuing.
   - Compliant proposals (`SKU-001` `$139 -> $99`, `SKU-014` `hidden -> active`, `SKU-008` restock `150` units) are logged with `decision="ask"` and queued as `ACT-001..003`.
5. **`review_requested`**: Graph pauses at `human_review` (`interrupt()`), persisting full state in SQLite (`status="awaiting_review"`). `GET /runs/{id}/report` returns `409 Conflict`.
6. **`review_received`**: Reviewer submits `POST /runs/{id}/review`. Any edited value is re-validated against `PolicyEngine` (`422` on violation).
7. **`write_executed` & `readback_verified`**:
   - `SKU-001`: `first_write` silent drop detected (`read back 139.0 != 99.0`), retried automatically, verified `99.00` on attempt 2.
   - `SKU-014`: status update queued; polling catches propagation after `2.0s` lag and verifies `status="active"`.
   - `SKU-008`: restock order created and verified in `GET /restock-orders?status=open`.
8. **`run_finished`**: Deterministic status (`completed` if all verified, `partial_failure` if any write failed read-back) + `verify_report_grounding` result + aggregated token usage.

---

## 7. What I'd Improve Next (Shopify / Production Trade-offs)

- **What breaks first against a real platform like Shopify:**
  1. **Distributed concurrency & idempotency keys:** Our local `StoreBackend` is single-process; real Shopify GraphQL/REST mutations need idempotency tokens and optimistic concurrency (`updated_at` / version checks) so retries after a network timeout never create duplicate restock POs.
  2. **Cursor pagination & webhook-driven consistency:** `store_api` returns all 600 metrics in one call and settles status lag in ~2s; Shopify requires paginated bulk GraphQL queries, leaky-bucket cost throttling (`X-Shopify-Shop-Api-Call-Limit`), and async webhooks rather than short-polling loops.
  3. **Multi-tenant auth & RBAC:** In production, `POST /runs/{id}/review` should bind approvals to authenticated user identities (`reviewer_id`) and enforce role-based approval tiers (e.g., finance approval above `$2,500`).
- **Key trade-offs made:**
  - Chose synchronous `POST /runs` & `/review` execution up to the `interrupt()` boundary for deterministic local testing instead of a background worker queue (which would be needed in production for long multi-minute investigations).
  - Chose read-only SQLite over a Python subprocess sandbox for stronger isolation on Windows/Linux with zero subprocess/env leakage risk.

---

## What Is Inside the Mock Store

- **Deterministic seed data:** 3 categories (`audio`, `home_office`, `accessories`), 20 products (`SKU-001` through `SKU-020`), 30 days of daily metrics (`2026-11-01` to `2026-11-30`), price/status change history, and restock orders.
- **Planted operational issues:** Store-wide daily revenue drops ~20% in the final 10 days while overall page views stay roughly flat. Your agent must diagnose the causes from the data and history, not guess.
- **Realistic API failure modes:** Rate limits, validation errors, silent write failures, and eventual consistency lag are enabled by default so your agent is tested against how real commerce and ad platforms behave.

## API Reference

### Read Endpoints

| Method | Path | Query Params | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | | Health check (never rate-limited). |
| `GET` | `/products` | `category`, `status` | List products with current price, unit cost, stock, status, and supplier max restock. |
| `GET` | `/products/{product_id}` | | Fetch a single product. Returns `404` for unknown IDs. |
| `GET` | `/metrics` | `product_id`, `category`, `start_date`, `end_date` | Daily `page_views`, `add_to_carts`, `orders`, and `revenue` (inclusive ISO `YYYY-MM-DD` filters). |
| `GET` | `/change-history` | `product_id`, `since` | Price and status audit log (`actor`, `field`, `old_value`, `new_value`, `timestamp`, `note`). |
| `GET` | `/restock-orders` | `product_id`, `status` | Existing restock orders (`open`, `received`, `cancelled`). |

### Write Endpoints

| Method | Path | JSON Body | Purpose |
| :--- | :--- | :--- | :--- |
| `PATCH` | `/products/{product_id}/price` | `{"price": float, "reason": str}` | Update product price (`422` if `<= 0`). |
| `PATCH` | `/products/{product_id}/status` | `{"status": "active" \| "hidden", "reason": str}` | Show or hide a product in the catalog. |
| `POST` | `/restock-orders` | `{"product_id": str, "quantity": int, "reason": str}` | Place a restock order (`422` if `<= 0` or above `supplier_max_restock`). |

### Failure Modes

1. **HTTP 429 rate limiting:** Every 7th store API request returns `429 Too Many Requests` with `Retry-After: 1`.
2. **Validation errors (`422`):** Rejected immediately with a descriptive `detail` message.
3. **Silent price write failure:** In default `first_write` mode, the first `PATCH /products/{id}/price` for any SKU returns `200 OK` (`{"accepted": true}`) without changing the stored price. Reading the product back reveals the mismatch; retrying applies the update.
4. **Eventual consistency lag:** `PATCH /products/{id}/status` returns `200 OK`, and the new status appears on reads after ~2 seconds.

### Admin & Eval Controls

Admin routes are exempt from rate limiting so automated evals stay fast and repeatable:

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/admin/reset` | Restore the initial seed catalog, metrics, history, restock orders, and fault counters. |
| `GET` | `/admin/faults` | Inspect active fault settings. |
| `POST` | `/admin/faults` | Override fault settings at runtime (partial JSON body). |

Example: force unrecoverable silent write failures in a failure-path eval, then reset:

```bash
curl -s -X POST http://127.0.0.1:8100/admin/reset
curl -s -X POST http://127.0.0.1:8100/admin/faults \
  -H "Content-Type: application/json" \
  -d '{"silent_price_fail_mode": "always", "status_lag_seconds": 0.2}'
```

Environment variables (defaults applied on startup and on `/admin/reset`):

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `STORE_API_PORT` | `8100` | Local listen port for `store-api`. |
| `STORE_RATE_LIMIT_EVERY` | `7` | Return `429` every Nth store request (`0` disables). |
| `STORE_SILENT_PRICE_FAIL_MODE` | `first_write` | One of `first_write`, `always`, `off`. |
| `STORE_STATUS_LAG_SECONDS` | `2.0` | Propagation delay for status updates (`0` applies immediately). |

## Repository Layout

| Path | Role |
| :--- | :--- |
| `store_api/app.py` | FastAPI server, middleware, and `StoreBackend` state manager. |
| `store_api/seed.py` | Deterministic catalog, 30-day metrics, change history, and restock orders. |
| `store_api/faults.py` | Rate-limit counter, silent-write fault state, and delayed status queue. |
| `store_api/models.py` | Pydantic request/response schemas and fault configuration. |
| `tests/test_store_api.py` | Automated tests verifying seed math, planted issues, and all fault modes. |
| `ASSIGNMENT.md` | Take-home brief for AI Engineer - Agentic Systems (1-3 Years). |
| `ASSIGNMENT_INTERN.md` | Take-home brief for AI Engineering Intern - Agentic Systems. |
