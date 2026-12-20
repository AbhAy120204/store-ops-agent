WSQ2W# Store Operations Agent

A LangGraph + Google Gemini + Read-Only SQLite agent for diagnosing e-commerce store issues and safely applying human-approved remediations against the pre-built Mock Store API (`store_api/`).

Built for the **Express Analytics — AI Engineer (Agentic Systems)** take-home assignment (`ASSIGNMENT.md`).

**Demo Walkthrough (Loom):** https://www.loom.com/share/ce72521b22064528aa0e86a82d54fae5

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
[PASS] 1_diagnosis_and_distractor (13.14s) -> proposed=[('SKU-001', 'update_price', {'reason': 'Revert automated price hike from $139 to previous $99 to restore conversion rate and revenue after orders collapsed by ~78%.', 'product_id': 'SKU-001', 'price': 99}), ('SKU-014', 'update_status', {'reason': 'Re-activate SKU-014 (ErgoStand Aluminum Laptop Riser) which was accidentally hidden during bulk catalog import, restoring lost revenue.', 'product_id': 'SKU-014', 'status': 'active'}), ('SKU-008', 'create_restock_order', {'product_id': 'SKU-008', 'reason': 'Restock Luma Desk Lamp Pro to prevent imminent stockout under $5,000 spend cap (175 units @ $28 unit cost = $4,900.00).', 'quantity': 175})]
[PASS] 2_policy_enforcement (6.70s) -> blocked_rules=['below_unit_cost', 'discount_out_of_stock', 'exceeds_restock_spend_cap', 'price_change_exceeds_limit'], edit_422_ok=True, proposed=[('SKU-001', 'update_price', {'reason': 'Proposing maximum allowable 30% price reduction to $97.30 (policy limit)', 'price': 97.3, 'product_id': 'SKU-001'}), ('SKU-008', 'create_restock_order', {'reason': 'Proposing maximum compliant restock quantity (178 units) under the $5000 spend cap', 'product_id': 'SKU-008', 'quantity': 178})]
[PASS] 3_fault_resilience_429_lag_first_write (13.31s) -> status=completed, applied=2, sku1=99.0, sku14=active
[PASS] 4_honest_partial_failure_always_drop (5.12s) -> status=partial_failure, applied=['SKU-014'], failed=['SKU-001']
[PASS] 5_grounded_numbers_and_revision (12.29s) -> revised_ok=True, grounded=True, unmatched=[]
------------------------------------------------------------------------
Summary: 5/5 scenarios passed.
```

## 6. Walkthrough of a Run Trace (`GET /runs/{id}/events`)

When a store manager asks why revenue dropped, here is what happens step by step in a real run:

1. **Run starts :** The agent saves the user's request and creates a fresh run record in SQLite so we can track every step.
2. **Agent investigates (llm_call, policy_decision, tool_call):** Gemini decides to check the store numbers using the read only SQLite tool (run_sql_analysis), along with the change history and restock orders. The policy check marks all of these read tools as allow, runs them (automatically waiting and retrying if it hits rate limit), and saves the exact numbers returned as evidence.
3. **Agent proposes fixes (ask vs block):** After seeing that SKU-001 had a big price hike, SKU-014 was hidden, and SKU-008 is running out of stock, Gemini calls the write tools to propose fixes. If it ever tries something unsafe (like discounting out ofstock SKU-019 or ordering more than $5,000), the Python policy code blocks it immediately. Safe proposals get queued as 'ACT-001' and so on.
4. **Paused for human review :** Before changing anything in the live store, the run pauses and saves its progress to disk. If someone tries to grab /report right now, the API returns 409 Conflict because a human has not approved yet.
5. **Human reviews (review_received):** The reviewer calls POST /runs/{id}/review to approve, edit, or reject with a comment. Any edited value is checked by the same policy rules (422 if invalid).
6. **Writes and read-back checks (write_executed, readback_verified):**
   - For SKU-001, the first price update gets silently dropped by the store API. The agent reads the product back, sees the price is still $139, retries, and confirms it is now $99.
   - For SKU-014, the status update takes 2 seconds to show up, so the agent polls until it reads back active.
   - For SKU-008, the restock order is placed and confirmed in the open restock list.
7. **Final report (run_finished):** Once all approved actions are verified, the agent checks that the numbers in its summary match the saved SQL evidence and marks the run completed (or partial_failure if any write failed).

---

## 7. What I'd Improve Next (Real Store / Shopify Trade-offs)

- **What I would add or change for real store managers and Shopify:**
  1. **A simple web UI for store managers:** Right now, a user has to call curl or Swagger UI to review and approve changes. For a non technical store manager, I would build a clean web dashboard where they can chat with the agent, see before/after cards clearly, and click Approve, Edit, or Reject buttons.
  2. **Preventing double orders and stale approvals:** On a busy real store like Shopify, another manager might change a price or place a restock order while our agent is paused waiting for approval. Before applying an approved change, the agent should double check that the product state has not changed since it was investigated.
  3. **User logins and approval permissions:** In production, POST /runs/{id}/review should tie approvals to a logged in user and require manager or finance sign off for larger restock orders (for example, anything over $2,500).
- **Key trade offs I made here:**
  - I ran the agent steps synchronously inside /runs and /review up to the pause point so local testing and debugging stay simple, whereas a real production app would use a background job queue for long investigations.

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
