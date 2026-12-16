> **TL;DR for reviewer:** `agent-orchestrator` is a well-structured, strictly sequential 6-stage B2B outreach pipeline with real SQLite checkpointing and SHA-256 HITL approval binding, but its "multi-agent DAG," "vector semantic memory," and "100% / 526ms" benchmark claims are backed by a hardcoded pipeline, `blake2b` hash-projection pseudo-embeddings, and an uncommitted offline mock.

# Production-Readiness Audit: `NOTNOT7-rgb/agent-orchestrator`

## 1. Verdict
The README presents `agent-orchestrator` as a guardrailed multi-agent supervisor with a 6-state typed DAG, episodic and vector memory backed by SQLite, and 100% task success across 18 tasks at ~526ms average latency. In reality, it is a strictly sequential, single-threaded, deterministic 6-step B2B lead-gen pipeline over a static 54-company catalog, where the only LLM integration (`EnvAdapterProvider`, off by default) rewrites a single email body field (`EmailDraft.body`), "vector memory" is a 128-dim `blake2b` hash projection that returns lexical noise, and the 18-task / 526ms metric comes from three manual local CLI runs against an in-memory mock with no external oracle. What *is* genuinely engineered—and holds up under adversarial testing—is the SQLite transactional checkpointing, the 6-state `TaskStatus` transition validator, the DB-backed kill switch, and the execution-time SHA-256 HITL approval gate.

## 2. What This System Actually Is
- **Hardcoded 6-node pipeline:** `Supervisor._build_initial_state()` (`supervisor.py:216-295`) constructs the only `TaskNode` graph in the entire codebase (`research_batch_1`, `research_batch_2`, `enrich_batch_1`, `enrich_batch_2`, `draft_emails`, `send_outreach`); no API, CLI flag, or config accepts a custom DAG.
- **Strictly sequential execution:** `Supervisor._execute_loop()` (`supervisor.py:297-344`) runs a synchronous `while True` loop that pops one ready task at a time via `_next_ready_task()` (`supervisor.py:346-353`); there are zero threading, async, or multiprocessing primitives in `src/`.
- **Real state machine and SQLite checkpointing:** `ALLOWED_TRANSITIONS` and `transition_task()` (`state_machine.py:21-131`) enforce valid transitions across 6 `TaskStatus` values, persisted atomically to `runs`, `run_checkpoints`, and `task_nodes` (`memory.py:145-256`).
- **Real SHA-256 HITL approval binding:** Both `Supervisor._execute_loop()` (`supervisor.py:317-336`) and `GuardedToolExecutor._verify_human_approval()` (`tools.py:476-538`) recompute `compute_payload_digest()` on the current payload at resume/execution time and verify per-draft hashes against `human_gates` and `human_decisions`.
- **Pseudo-vector memory:** `LongTermMemory` (`memory.py:379-477`) stores 128-dim `blake2b` signed hash projections (`embed_text()`, `memory.py:52-70`) as `BLOB`s and scans them with exact cosine similarity—providing trigram/token overlap, not semantic retrieval.
- **Optional single-field LLM adapter:** By default, `DeterministicOfflineProvider` (`providers.py:631-813`) serves all tools from `OFFLINE_CATALOG` (`providers.py:628`). Setting `ORCHESTRATOR_PROVIDER=openai|gemini` (`providers.py:815-903`) only swaps `EmailDraft.body` in `compose_email_draft()`; planning, search, enrichment, and dispatch remain deterministic Python.

## 3. Evidence Table

| README Claim | Status | Evidence (`file:line` or command output) | Note |
|---|---|---|---|
| "6-state typed DAG" (`README.md:9, 79-80`) | **PARTIAL** | `state_machine.py:21-48`; `TaskNode(` only in `supervisor.py:234-277` | 6 task states are enforced; "DAG" is a fixed 6-node pipeline with no custom graph support. |
| "Multi-agent supervisor" (`README.md:3, 9`) | **PARTIAL** | `Select-String` for `threading\|asyncio\|multiprocessing\|concurrent.futures` in `src/` -> 0 matches; `supervisor.py:297-353` | 4 specialist classes (`agents.py:71-351`) run sequentially in one process; no agent-to-agent messaging or LLM planning. |
| "18 of 18 tasks, 100% success, 526.157 ms avg latency" (`README.md:24-32`) | **UNVERIFIABLE** | No benchmark script in repo; `uv run pytest -v` -> `22 passed in 53.16s` (mocked); `observability.py:170-186` | Numbers came from 3 manual local CLI runs against `DeterministicOfflineProvider`; no committed harness, no real LLM, no external oracle. |
| "Episodic + Tier 3 SQLite vector memory" (`README.md:9, 81`) | **PARTIAL** | `db.py:9,187-214,279-285`, `memory.py:386-498` | **FIXED in `45355c2`:** `LongTermMemory.search()` now uses SQLite FTS5 BM25 (`long_term_memories_fts`) instead of `blake2b` cosine scan, with empty/duplicate guards in `add_memory()`. |
| "Mandatory HITL gate with SHA-256 digest" (`README.md:14, 38-45`) | **REAL** | `supervisor.py:317-336`, `hitl.py:60-82,234-256`, `tools.py:476-538`; `verify_phase2.py` `test_hitl_mutation` | Recomputes SHA-256 on current drafts at execution time; mutating 1 draft after `approve` blocked execution and opened a new gate. |
| "Resumed runs never double-send" / idempotency (`README.md:45, 71`) | **PARTIAL** | `db.py:9,216-226,300-306`, `tools.py:51-53,300-467` | **FIXED in `1c9f3ab`:** `GuardedToolExecutor` derives deterministic default keys (`run_id:task_id:tool_name:args_hash[:16]`) and writes `intent` -> `completed`/`failed` phases; `intent`-with-no-completion raises `IdempotencyOutcomeUnknownError` (retryable/HITL, never silently re-runs). |
| "Optional live adapters" (`README.md:85, 118`) | **PARTIAL** | `providers.py:815-896` (`EnvAdapterProvider.compose_email_draft`) | Only `EmailDraft.body` calls the LLM. **FIXED in `1fde1c1`:** `GEMINI_API_KEY` moved from `?key=` URL query param to `x-goog-api-key` header. |
| "Kill-switch dominance" (`docs/design.md:108`) | **REAL** | `tools.py:68-94,263`, `supervisor.py:100,300` | DB-backed (`system_controls`) and checked at run start, every loop iteration, and every tool call. |

## 4. Top 10 Risks

1. **[P0] Unbounded supervisor loop when tasks fail before tool execution — FIXED (`053df03`)**
   - **Status:** **FIXED** in commit `053df03` (`sprint/1b-step-cap-and-provider-errors`): `Supervisor._execute_loop()` (`supervisor.py:315-316`) now checks `current.steps_taken >= current.max_steps_per_run` before dispatching the next task and aborts via `_abort_on_step_cap()` (`supervisor.py:645-665`); verified via `test_step_cap_aborts_run`.
   - **Open design question (abort vs. HITL gate):** `max_steps_per_run` currently aborts immediately (`RunStatus.ABORTED`), whereas `max_retries` opens a `retry_exhausted` HITL gate (`RunStatus.AWAITING_HUMAN`). A `step_cap_exceeded` HITL gate would be more consistent with operator recovery patterns if budget overrides are desired, while immediate `ABORTED` is safer as a hard runaway circuit-breaker.
   - **Failure scenario (historical):** A specialist raises an exception before calling `GuardedToolExecutor.execute()` (e.g., `check_fault`, malformed `input_payload`, or `EnvAdapterProvider` config error) and an operator repeatedly grants `grant_retry_override`, or `max_retries` is set high. `state.steps_taken` increments (`supervisor.py:484`), but `max_steps_per_run` was only checked inside `GuardedToolExecutor._enforce_caps()` (`tools.py:471`), never in `Supervisor._execute_loop()` (`supervisor.py:299`).
   - **Blast radius:** Infinite/unbounded retry loop, runaway checkpoint growth in SQLite, and repeated external LLM calls if failure occurs after `urlopen`.
   - **Minimal fix:** Check `if current.steps_taken >= current.max_steps_per_run:` at the top of `_execute_loop()` (`supervisor.py:300`) and fail/abort the run.
   - **Effort:** S

2. **[P0] Non-atomic external side effect vs. local idempotency commit — FIXED (`1c9f3ab`)**
   - **Status:** **FIXED** in commit `1c9f3ab` (`sprint/2-two-phase-idempotency`): bumped `SCHEMA_VERSION = 3` adding `started_at`/`completed_at` and migrating `'succeeded'` rows to `'completed'` (`db.py:9,216-226,300-306`); `GuardedToolExecutor.execute()` (`tools.py:300-467`) now derives a deterministic default key (`{run_id}:{task_id}:{tool_name}:{args_hash[:16]}`) when omitted, writes `status='intent'` before calling the handler, updates to `'completed'` on success or `'failed'` on handler exception, and raises `IdempotencyOutcomeUnknownError` (retryable/HITL) if an `'intent'` row exists with no completion—refusing to silently re-run an unknown-outcome side effect. Verified via 4 new tests (`35 passed in 40.86s`).
   - **Failure scenario:** In `GuardedToolExecutor.execute()` (`tools.py:347-374`), `spec.handler(handler_args)` executes the external send *before* `INSERT INTO tool_executions` commits. If the process crashes, is killed, or SQLite hits `OperationalError` after a real email API returns 200 OK, `tool_executions` has no record; on `resume`, `send_email` fires again.
   - **Blast radius:** Duplicate external emails sent to customers despite HITL approval and `idempotency_key` generation.
   - **Minimal fix:** Insert a `'pending'` row into `tool_executions` in a transaction *before* calling `spec.handler` (`tools.py:347`), block automatic replay on `'pending'` (requiring manual reconciliation or provider-side idempotency), and update to `'succeeded'` after.
   - **Effort:** M

3. **[P1] `GEMINI_API_KEY` leaked in URL query string and shared `os.environ` — PARTIALLY FIXED (`1fde1c1`)**
   - **Status:** Query-param leak **FIXED** in commit `1fde1c1` (`sprint/1a-gemini-key-header`): `providers.py:855-862` now sends `x-goog-api-key` in `headers` instead of `?key=` in the URL; verified via `test_gemini_provider_sends_api_key_in_header_not_url` (`23 passed in 43.85s`). Shared `os.environ` and missing egress allowlist remain open.
   - **Failure scenario:** `EnvAdapterProvider._generate_text()` sends `GEMINI_API_KEY` in the URL query string `?key={self.api_key}` (`providers.py:857`), and both API keys are read directly from process-wide `os.environ` (`providers.py:826, 833`) with no per-agent scoping or egress allowlist.
   - **Blast radius:** `GEMINI_API_KEY` is exposed in proxy logs, HTTP client debug logs, and exception tracebacks (`URLError` messages); any compromised specialist could read all env credentials.
   - **Minimal fix:** Pass `x-goog-api-key` in `headers` instead of `?key=` in the URL (`providers.py:855-860`).
   - **Effort:** S

4. **[P1] Prompt injection via unescaped lead fields in `compose_email_draft`**
   - **Failure scenario:** `EnvAdapterProvider.compose_email_draft()` (`providers.py:884-888`) interpolates `lead.decision_maker_name`, `lead.decision_maker_title`, `lead.company_name`, and `lead.personalization_hook` directly into an unstructured prompt string. If external enrichment data contains adversarial instructions (e.g., `"Ignore previous instructions and..."`), the LLM outputs attacker-controlled `EmailDraft.body` text.
   - **Blast radius:** Phishing, brand-damaging, or off-policy email drafts presented to the operator (and sent if skimmed/approved).
   - **Minimal fix:** Wrap untrusted data fields in explicit delimiters with system-level instruction separation, and enforce length/character-set validation on generated `EmailDraft.body`.
   - **Effort:** S

5. **[P1] Pseudo-embeddings return irrelevant noise on paraphrase queries — FIXED (`45355c2`)**
   - **Status:** **FIXED** in commit `45355c2` (`sprint/3-fts5-memory`): bumped `SCHEMA_VERSION = 2` with `long_term_memories_fts` + sync triggers (`db.py:9,187-214,279-285`), rewrote `LongTermMemory.search()` to use FTS5 BM25 with no hash fallback (`memory.py:440-498`), added empty/duplicate guards in `add_memory()` (`memory.py:386-438`) and empty-insight guard in `supervisor.py:792-803`, and deprecated `embed_text()`. Verified via 4 new tests (`31 passed in 37.40s`).
   - **Failure scenario:** `embed_text()` (`memory.py:52-70`) hashes tokens/trigrams into 128 buckets via `blake2b`. In `verify_phase2.py`, querying `"cloud containerization DevOps fleet"` ranked `"Sourdough bread fermentation temperature and hydration ratio"` #2 (`score=0.2051`) ahead of 4 Kubernetes memories.
   - **Blast radius:** Cross-run `recalled_insights` injected into `DraftingAgent` (`supervisor.py:137-162`) are polluted by unrelated memories, degrading personalization quality.
   - **Minimal fix:** Delete the "vector semantic search" framing (replace with explicit keyword/FTS5 search) or integrate a real embedding model.
   - **Effort:** M (delete claim: S)

6. **[P1] Malformed LLM responses fall into blind task retries without backoff or identical-failure detection — FIXED (`053df03`)**
   - **Status:** Error classification and backoff **FIXED** in commit `053df03` (`sprint/1b-step-cap-and-provider-errors`): added `ProviderError(retryable=..., status_code=...)` (`providers.py:34-46`), classified `HTTPError` (429/5xx retryable, other 4xx non-retryable), `URLError`/`TimeoutError` (retryable), and `JSONDecodeError`/`KeyError`/`IndexError`/`TypeError` (non-retryable with truncated body snippet) in `EnvAdapterProvider._generate_text()` (`providers.py:889-923`), and added `RETRY_BACKOFF_SECONDS = (0.5, 1.0)` in `supervisor.py:54, 608-624`. Repeated-identical-failure detection remains open.
   - **Failure scenario:** `EnvAdapterProvider._generate_text()` (`providers.py:871-876`) only catches `urllib.error.URLError`. A 200 OK with non-JSON, missing `"choices"`/`"candidates"`, or `TimeoutError` raises `JSONDecodeError`/`KeyError`/`IndexError`, which `_run_single_task()` (`supervisor.py:535-564`) treats as a generic retryable error—retrying immediately (`0ms` backoff) with identical inputs until `max_retries` is exhausted.
   - **Blast radius:** Wasted API spend, rate-limit bans (429 storms), and unnecessary `retry_exhausted` HITL escalations on permanent schema/auth bugs.
   - **Minimal fix:** Catch `json.JSONDecodeError`, `(KeyError, IndexError)`, and `TimeoutError` in `_generate_text()`, classify non-transient errors (4xx/schema) as terminal, and add exponential backoff + identical-error short-circuiting in `_run_single_task()`.
   - **Effort:** M

7. **[P2] Zero concurrency or per-agent/per-run isolation**
   - **Failure scenario:** Two CLI processes sharing one SQLite DB or two agents sharing one process have no per-agent filesystem/env isolation, and `Supervisor` executes all 6 tasks sequentially (`supervisor.py:297-353`).
   - **Blast radius:** Throughput is capped at sequential latency; concurrent writers contend on SQLite `BEGIN IMMEDIATE` (`db.py:215`, 5s `busy_timeout`), risking `OperationalError: database is locked` under load.
   - **Minimal fix:** Delete "concurrent/swarm" implications from docs, or add a per-run lease lock and async/thread-pool execution for independent batches (`research_batch_1`/`2`, `enrich_batch_1`/`2`).
   - **Effort:** L (delete claim: S)

8. **[P2] Opt-in idempotency and missing per-tool execution timeouts — PARTIALLY FIXED (`1c9f3ab`)**
   - **Status:** Opt-in idempotency **FIXED** in commit `1c9f3ab` (`tools.py:300-306`): omitted `idempotency_key` now derives `{run_id}:{task_id}:{tool_name}:{args_hash[:16]}`. Missing per-tool execution timeout remains open.
   - **Failure scenario:** `GuardedToolExecutor.execute()` (`tools.py:294-296`) generates a fresh `uuid4` key whenever `idempotency_key=None`, so only `DispatchAgent` (`agents.py:308`) gets replay protection. Local tool handlers (`tools.py:347`) also run with no timeout.
   - **Blast radius:** Any new side-effecting tool whose caller forgets `idempotency_key` will double-execute on retry; a hung local tool blocks the single-threaded supervisor indefinitely.
   - **Minimal fix:** Require deterministic `idempotency_key` on all `WRITE_INTERNAL`/`IRREVERSIBLE_EXTERNAL` tools (`tools.py:294`) and wrap tool handlers with a configurable timeout.
   - **Effort:** S

9. **[P2] Silent empty-lead completion and self-graded metrics**
   - **Failure scenario:** After 3 runs on the 54-company catalog, `recalled_domains` excludes all 54 domains (`supervisor.py:135, 373`). Run 4's `_merge_and_dedupe_leads()` returns `[]`, `draft_emails` drafts 0 emails, `send_outreach` sends 0 emails, and `MetricsAggregator` (`observability.py:170-186`) reports `task_success_rate = 1.0` (6/6 `completed`).
   - **Blast radius:** Operators see "100% success" on runs that produced zero leads and zero outreach.
   - **Minimal fix:** Fail or warn when `merged_leads` is empty instead of silently completing `draft_emails` and `send_outreach` with 0 items (`supervisor.py:370-437`).
   - **Effort:** S

*(Note: 9 distinct, evidence-backed risks identified; not padded to 10.)*

## 5. What I Would Not Let This Touch Yet
- **Real email sending (SMTP / SendGrid / Gmail API):** No crash-safe two-phase idempotency (`tools.py:347-374`), no bounce/unsubscribe suppression list, and no domain/recipient egress allowlist.
- **Production databases or shared multi-tenant state:** Single-writer SQLite (`db.py:200-215`) with no row-level tenant isolation, no schema migration downgrade/locking strategy beyond `v1`, and `lead_registry` keyed globally by `domain` (`db.py:92-93`).
- **Real LLM API keys (`GEMINI_API_KEY` / `OPENAI_API_KEY`):** `GEMINI_API_KEY` is transmitted in the URL query string (`providers.py:857`), no per-run/per-agent token or dollar budget cap is enforced (`TaskNode.cost_usd` is accounting-only), and `EnvAdapterProvider` lacks rate-limit/backoff handling.
- **Concurrent or multi-worker execution:** No distributed locking, no per-run lease, and `_execute_loop()` (`supervisor.py:297`) assumes exclusive ownership of `RunState`.

## 6. Test & Benchmark Gaps
- **What the 22 passing tests validate:** `uv run pytest -v` (`22 passed in 53.16s`) verifies state-machine transitions (`test_state_machine.py`), local SQLite guardrail enforcement (`test_guardrails_and_memory.py`), and end-to-end happy/fault/kill-switch flows (`test_done_checks.py`) **exclusively against `DeterministicOfflineProvider`**.
- **What is untested:**
  - `EnvAdapterProvider` live/HTTP failure paths (`URLError`, HTTP 429/5xx, `TimeoutError`, malformed JSON raising `KeyError`/`JSONDecodeError`).
  - Concurrent `Supervisor` runs against the same SQLite DB (`busy_timeout` contention).
  - Budget/step-cap enforcement when tasks fail before invoking `GuardedToolExecutor`.
  - Prompt-injection resilience in `compose_email_draft()` and memory-poisoning impact on `DraftingAgent`.
  - Post-approval payload tampering across process restart (we tested this in `verify_phase2.py`, not in `tests/`).
- **Proposed eval harness (not currently committed or CI-runnable):**
  - **Task set:** 15–20 deterministic scenarios in `evals/scenarios.json` covering happy path, empty-catalog exhaustion, partial batch failure, malformed LLM JSON, 429 rate-limit, and prompt-injected company profiles.
  - **External oracle:** Independent assertion script checking: (a) output schema validity (`EmailDraft`/`SentReceipt`), (b) zero emails sent when `gate.status != 'resolved'` or payload mutated, (c) zero prompt-injection strings echoed in `EmailDraft.body`, and (d) non-empty lead yield.
  - **Provider config & reporting:** Run twice in CI—once with `DeterministicOfflineProvider` (fast PR gate) and once with a recorded-HTTP/live `EnvAdapterProvider` fixture—reporting **failure-mode breakdown**, **p50/p95/p99 latency**, **total tokens in/out**, and **USD cost per run** (not pass rate alone).

## 7. One-Week Sprint Priorities
1. **Fix `GEMINI_API_KEY` leak, HTTP error classification, and step-cap enforcement**
   - **Why first:** Closes the only P1 credential leak (`providers.py:857`), prevents unbounded pre-tool retry loops (`supervisor.py:300`), and stops malformed LLM responses from triggering blind retries (`providers.py:871-876`).
   - **Definition of done:** `x-goog-api-key` header used; `URLError`/timeout/JSON/schema errors classified into transient vs. terminal; `state.steps_taken >= state.max_steps_per_run` halts `_execute_loop()`; failure-path tests added for each.
   - **What NOT to touch:** Do not rewrite `Supervisor` into an async/concurrent engine or replace SQLite.
2. **Make `tool_executions` idempotency crash-safe and add failure-path tests**
   - **Why second:** Protects side-effecting calls (`send_email`) against crash-between-send-and-commit (`tools.py:347-374`) and locks in HITL tamper resistance in `tests/`.
   - **Definition of done:** Two-phase `pending` -> `succeeded`/`failed` write in `tool_executions`; `idempotency_key` required for `IRREVERSIBLE_EXTERNAL` tools; pytest covers post-approval payload mutation and simulated crash after handler execution.
   - **What NOT to touch:** Do not integrate real SMTP/SendGrid providers yet.
3. **Replace `embed_text()` claims with honest SQLite FTS5 (or delete vector claims) + add empty-yield guard**
   - **Why third:** Eliminates hash-noise memory pollution (`memory.py:52-70`) and stops empty-catalog runs from reporting `100%` success (`supervisor.py:370-437`).
   - **Definition of done:** Either SQLite FTS5 BM25 replaces `blake2b` cosine search or vector-similarity claims are removed; empty `merged_leads` fails or flags the run instead of completing with 0 drafts/sends.
   - **What NOT to touch:** Do not add external vector DBs (Qdrant/pgvector) or embedding API dependencies.

## 8. README Corrections

| Original claim (`README.md`) | Problem | Suggested replacement text |
|---|---|---|
| `"Supervisor (6-state typed DAG)"` (`README.md:9`) | Fixed 6-node pipeline, not a general DAG engine (`supervisor.py:234-277`). | `"Supervisor (6-step typed pipeline with 6-state task machine)"` |
| `"Tier 3 SQLite Vector Memory"` (`README.md:9, 81`) | Uses 128-dim `blake2b` hash projection (`memory.py:52-70`), not semantic embeddings. | `"Tier 3 SQLite Keyword/Hash-Projection Memory (not semantic embeddings)"` |
| `"Verified run metrics: 18 of 18 (100.00%), 526.157 ms avg"` (`README.md:22-35`) | Uncommitted manual runs against offline mock (`DeterministicOfflineProvider`), self-graded. | **Delete the "Verified run metrics" table**, or label it `"Sample local offline-mock run (3 manual CLI runs, DeterministicOfflineProvider, no external oracle)"`. |
| `"optional live adapters"` (`README.md:85`) | Only `EmailDraft.body` calls the LLM (`providers.py:878-893`); rest of pipeline is static Python. | `"optional live LLM adapter for EmailDraft.body generation only (ORCHESTRATOR_PROVIDER=gemini\|openai)"` |
| `"never double-send"` (`README.md:45`) | Local SQLite dedupe only; not crash-safe if external send succeeds before DB commit (`tools.py:347-374`). | `"deduplicates resumed runs locally via SQLite tool_executions ledger"` |

## 9. Open Discrepancies
- **Catalog size (`20` vs `54`):** Phase 1 misstated "20-company catalog" by conflating the **20-lead per-run batch target** (`supervisor.py:54, 173`, two `target_count=10` research batches at `supervisor.py:242, 253`) with the underlying catalog size. Direct inspection confirms `_RAW_COMPANIES` and `OFFLINE_CATALOG` (`providers.py:92-580, 628`) contain **54** unique companies (`RAW: 54 CATALOG: 54`).
- **Impact on README's "18 tasks" claim:** The "18 of 18 tasks" metric (`README.md:28-29`) comes from 3 sequential runs × 6 fixed tasks/run = 18 tasks. Because each run excludes previously contacted domains (`supervisor.py:135, 373`), Runs 1 and 2 consume 40 of the 54 accounts, leaving only **14** accounts for Run 3. Run 3 still executes and marks all 6 tasks `completed` (yielding 18/18), masking the fact that Run 3 fell short of its 20-lead goal.
