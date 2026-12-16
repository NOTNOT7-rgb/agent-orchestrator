# Changelog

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
