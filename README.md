# agent-orchestrator

Run an AI outreach workflow on your own leads while keeping a mandatory human approval gate before any email is ever sent.

## Quickstart (3 steps)

1. Install dependencies once:
   ```bash
   git clone https://github.com/NOTNOT7-rgb/agent-orchestrator.git
   cd agent-orchestrator
   uv sync
   ```
2. Launch the local web app (opens automatically at `http://127.0.0.1:8000`):
   ```bash
   uv run agent-orchestrator start
   ```
3. Upload a `.csv` or `.xlsx` lead sheet (or click **Use demo leads**), describe your offer, review/edit and approve drafts, and run a safe dry run or live send.

## CLI Demo (developer mode)

```bash
uv run agent-orchestrator demo --auto-approve
```

### Expected output

```text
[demo] Started offline run run_6e4c72dd98bf (DeterministicOfflineProvider)
  -> research_batch_1: pending -> running
  -> research_batch_1: running -> completed
  -> research_batch_2: pending -> running
  -> research_batch_2: running -> completed
  -> enrich_batch_1: pending -> running
  -> enrich_batch_1: running -> completed
  -> enrich_batch_2: pending -> running
  -> enrich_batch_2: running -> completed
  -> draft_emails: pending -> running
  -> draft_emails: running -> completed
  -> send_outreach: pending -> awaiting_human
[gate] Opened gate_361f9eaa17ad (irreversible_action) digest=67e22f385bf95caa685cb19ce55961e219503740b5b4eced931b8489cb155fb4
[next] agent-orchestrator approve run_6e4c72dd98bf --digest 67e22f385bf95caa685cb19ce55961e219503740b5b4eced931b8489cb155fb4 --resume
[demo] Auto-approved gate gate_361f9eaa17ad; resuming run_6e4c72dd98bf...
  -> send_outreach: awaiting_human -> pending
  -> send_outreach: pending -> running
  -> send_outreach: running -> completed
[done] Run finished: status=completed
--- Summary ---
Run:       run_6e4c72dd98bf (status=completed)
Tasks:     6/6 completed
Gates:     1 opened
Receipts:  20 simulated emails sent
Duration:  3335.0 ms (offline)
```

## What this is / What this is NOT

**What this is:**
- A deterministic, sequential 6-step B2B lead-research and outreach pipeline with typed Pydantic v2 models (`StrictModel`).
- A SQLite-backed state machine (`pending`, `running`, `retrying`, `awaiting_human`, `completed`, `failed`) with transactional checkpoints across CLI restarts.
- An execution-time SHA-256 HITL approval gate and tool-boundary guard (`GuardedToolExecutor`).

**What this is NOT:**
- **Not a general DAG engine:** `_build_initial_state()` hardcodes a fixed 6-node pipeline; no API or CLI flag accepts an arbitrary custom graph.
- **Not concurrent:** `Supervisor._execute_loop()` runs one ready task at a time in a single process.
- **Not an LLM planner:** Planning, research, enrichment, and dispatch are deterministic Python over a 54-company offline catalog (or uploaded CSV/XLSX leads in the web UI); an optional LLM (`ORCHESTRATOR_PROVIDER=gemini|openai`) is used only for email drafting (`EmailDraft.subject` / `EmailDraft.body`).

## Concepts

- **Task graph:** Fixed 6-stage pipeline (`research_batch_1`, `research_batch_2` -> `enrich_batch_1`, `enrich_batch_2` -> `draft_emails` -> `send_outreach`) governed by `ALLOWED_TRANSITIONS` in `state_machine.py`.
- **HITL gate:** `HITLGateManager` pauses `irreversible_action` and `retry_exhausted` tasks in SQLite (`human_gates` / `human_decisions`) with a SHA-256 `payload_digest`.
- **3-tier memory:** SQLite-backed 3-tier memory with FTS5 lexical search (BM25): Tier 1 (`ShortTermMemory` checkpoints), Tier 2 (`EpisodicMemory` run history), and Tier 3 (`LongTermMemory` FTS5 + `lead_registry`).
- **Tool executor:** `GuardedToolExecutor` enforces kill switches, role permissions, per-task/per-run call caps, approval digest checks, and two-phase SQLite idempotency.

See [docs/design.md](docs/design.md) for architecture diagrams and domain invariants.

## Recipes

- [examples/01_quickstart.py](examples/01_quickstart.py) — programmatic equivalent of `demo` using `Supervisor`.
- [examples/02_custom_task.py](examples/02_custom_task.py) — gating a `TaskNode(requires_approval=True)` with `HITLGateManager` and `GuardedToolExecutor`.
- [examples/03_custom_provider.py](examples/03_custom_provider.py) — subclassing `DeterministicOfflineProvider` offline with no API key.

## Verification

Verified offline, no API key required: 65 tests pass (`uv run pytest`) and `uv run ruff check src tests` is clean.

## Design choices

- No telemetry; local SQLite only (`runs`, `run_checkpoints`, `task_nodes`, `episodic_runs`, `long_term_memories`, `human_gates`, `human_decisions`, `tool_executions`, `trace_events`).
- Approval digest is recomputed at execution time — stale approvals or tampered payloads are rejected.
- Tool-layer atomic idempotency via SQLite `tool_executions` (deterministic default key `run_id:task_id:tool_name:args_hash[:16]`; two-phase `intent` -> `completed`/`failed` writes inside `BEGIN IMMEDIATE`) plus configurable per-tool execution timeouts (`60.0s` default).
- Kill switch (`system_controls`) is checked at run start, every supervisor loop iteration, and each tool call, and surfaces explicitly as `RunStatus.ABORTED` in the web UI.
- Web UI includes cross-origin CSRF protection (`Origin`/`Referer`/`Sec-Fetch-Site`), security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), CR/LF credential validation, campaign switcher, sample CSV download, and formula-safe receipts CSV export.
- Optional LLM drafting (`EnvAdapterProvider`) wraps untrusted lead data and campaign briefs in per-request nonce delimiters with `system_instruction` separation, strict JSON/URL/length/cliche validation, and a second-pass compliance claim verifier.
- Provider errors are classified (`retryable` vs non-retryable `ProviderError`) with fixed backoff (`0.5s`, `1.0s`) on retryable errors; consecutive identical failures with unchanged inputs (excluding HTTP 429 rate limits) short-circuit to a `retry_exhausted` gate, and 0-lead/0-yield runs fail cleanly (`RunStatus.FAILED`) instead of reporting empty completion.
- Full audit trail: `trace_events` SQLite table plus per-run append-only JSONL files.

## Known limitations

> **Note:** `LongTermMemory.search()` uses **lexical search (SQLite FTS5 BM25)**, not semantic vector embeddings. Synonym/paraphrase queries without shared tokens will not match.

See [AUDIT.md](AUDIT.md) and [AUDIT-WEB.md](AUDIT-WEB.md) for the full production-readiness audits, remaining open items (single-process sequential execution, `os.environ` sharing when env keys are used, no user login or encryption at rest for shared hosting, and unbounded upload buffering), and what this should not be connected to yet.

## Help

Report bugs or open questions at <https://github.com/NOTNOT7-rgb/agent-orchestrator/issues>.

## License

MIT — see [LICENSE](LICENSE).
