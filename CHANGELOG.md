# Changelog

## Unreleased

### Added
- **Local 4-step Web UI & live email adapters (`42a3d74`):** Added `agent-orchestrator start` / `web` FastAPI wizard (CSV/XLSX lead import, offer brief, draft review/edit/regenerate/approve/reject, dry-run/SMTP/Resend dispatch, SQLite-backed `SettingsStore`, and SQLite schema v4).
- **Web UI UX & export additions (`092c06c`):** Added campaign switcher in navigation, downloadable sample `.csv`, and formula-safe (`_csv_safe`) receipts CSV export.
- **CI workflow updates (`fix/audit-remaining-gaps`):** Upgraded `.github/workflows/ci.yml` to Node 24-compatible action tags (`actions/checkout@v7`, `astral-sh/setup-uv@v10.4.2`).

### Security & Reliability Fixes
- **Atomic idempotency, timeouts, and Web UI hardening (`092c06c`):**
  - Combined replay check and `'intent'` claim inside a single `BEGIN IMMEDIATE` SQLite transaction (`GuardedToolExecutor._claim_intent_or_replay()`), closing the concurrent TOCTOU double-send race.
  - Added configurable per-tool execution timeouts (`tool_timeout_seconds=60.0` default, raising `ToolTimeoutError` and marking `tool_executions` `'failed'`).
  - Added cross-origin CSRF middleware (`Origin`/`Referer`/`Sec-Fetch-Site`), security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), CR/LF validation on API keys and SMTP credentials, non-localhost bind warning, and CLI preflight port-bind check.
  - Guarded post-reject/completed/retry-exhausted Web UI actions (`_ensure_review_mutable()`), preserved Step-4 delivery errors, surfaced `RunStatus.ABORTED` explicitly, and separated Resend/SMTP vs. AI error messages in `_friendly_error()`.
- **Prompt injection & claim-verification hardening (`a7ef83b`, `cd211c1`):**
  - Hardened `EnvAdapterProvider.compose_email_draft()` with per-request random nonce delimiters (`<lead_data_{nonce}>`, `<campaign_brief_{nonce}>`), `system_instruction` separation, strict JSON/length/word-count/HTML/URL-allowlist/banned-cliche validation, and a second-pass compliance claim verifier (`_verify_email_claims()`).
- **Supervisor empty-yield & repeated-failure guards (`fix/audit-remaining-gaps`):**
  - Halted 0-lead / 0-enriched / 0-draft runs cleanly via `Supervisor._fail_on_empty_yield()` (`RunStatus.FAILED`) instead of completing `draft_emails` and `send_outreach` with 0 items.
  - Added consecutive identical-failure short-circuiting `(type(exc).__name__, str(exc), input_digest)` in `Supervisor._run_single_task()` / `_handle_retryable_failure()` (persisted across restarts via `RETRY_SCHEDULED` trace details; HTTP 429 rate limits exempt so backoff still applies).

## 0.1.0 (2026-12-16)

Initial audited release of `agent-orchestrator`.

### Added
- `agent-orchestrator demo` CLI subcommand (`--auto-approve`) for zero-config offline quickstart.
- Runnable `examples/` scripts (`01_quickstart.py`, `02_custom_task.py`, `03_custom_provider.py`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`), `LICENSE` (MIT), and package metadata in `pyproject.toml`.

### Security & Reliability Fixes (Production-Readiness Sprint)
- **Credential security (1a):** Moved `GEMINI_API_KEY` from `?key=` URL query parameter to `x-goog-api-key` HTTP header.
- **Step cap & provider error classification (1b):** Enforced `max_steps_per_run` at `Supervisor._execute_loop()`, added `ProviderError(retryable=...)` classification for HTTP 4xx/429/5xx and malformed JSON responses, and added fixed retry backoff (`0.5s`, `1.0s`).
- **FTS5 lexical memory (3):** Upgraded SQLite schema to v2 with `long_term_memories_fts` BM25 search, empty/duplicate guards in `LongTermMemory.add_memory()`, and empty-insight guard in `Supervisor._finalize_completed_run()`.
- **Two-phase idempotency (2):** Upgraded SQLite schema to v3 with `started_at`/`completed_at` on `tool_executions`, deterministic default keys when `idempotency_key` is omitted, and `intent` -> `completed`/`failed` tracking (`IdempotencyOutcomeUnknownError` on mid-flight crash).
