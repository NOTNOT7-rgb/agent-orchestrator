# Adversarial Web UI Audit: `NOTNOT7-rgb/agent-orchestrator` (`42a3d74`)

> **TL;DR Verdict:** The core approval-binding and dry-run invariants from `agent-orchestrator` held up well under porting—SHA-256 `payload_digest` invalidation on draft edits blocks unapproved sends (`campaigns.py:640-657`), Jinja2 autoescaping blocks CSV XSS, secrets stay masked in HTML/logs/traces, and schema `v3 -> v4` migration preserves existing data and FTS5 triggers. However, adversarial testing exposed **three P0 bugs**: (1) a two-transaction TOCTOU race in `GuardedToolExecutor` (`tools.py:349-437`) where concurrent requests execute the same external side effect twice (`handler_calls: 2`), alongside an in-flight `/send` gate-invalidation race (`campaigns.py:641-657`) **[fixed on branch]**; (2) an unhandled HTTP 500 crash loop (`InvalidTransitionError: failed|completed -> awaiting_human` / `HITLGateError`) whenever a user edits/regenerates/approves after clicking **Reject**, revisits Step 3 after sending, or hits a Step 4 auth/transient failure—compounded by `/step/4` discarding its own error message (`app.py:395-401`) **[fixed on branch]**; and (3) `CampaignService` silently ignoring `RunStatus.ABORTED` (`campaigns.py:296, 674`), causing kill-switch or step-cap halts to report `"Dry run: 0 emails simulated"` **[fixed on branch]**. Do not expose this app beyond `127.0.0.1` or put real SMTP/API keys in front of paying customers until the P0 fixes are merged to `main` and open P1/P2 findings are addressed.

---

## Baseline (Phase 0)

Executed on `main` (`42a3d74`) and verified clean on branch `audit/web-ui-review`:

```text
=== uv sync --locked ===
Resolved 30 packages in 1ms
Checked 30 packages in 5ms

=== uv run ruff check src tests ===
All checks passed!

=== uv run pytest -q ===
............................................. [100%]
45 passed, 1 warning in 125.53s (0:02:05)

=== uv run agent-orchestrator demo --auto-approve ===
[demo] Started offline run run_173003a3ed06 (DeterministicOfflineProvider)
...
[done] Run finished: status=completed
--- Summary ---
Run:       run_173003a3ed06 (status=completed)
Tasks:     6/6 completed
Gates:     1 opened
Receipts:  20 simulated emails sent
Duration:  10341.0 ms (offline)
```

---

## 1. What Genuinely Works

Verified directly via code trace, live Uvicorn HTTP requests, SQLite inspection, and CLI execution (never sending real email):

- **Execution-time SHA-256 HITL gate stays intact (`hitl.py:84-132`, `campaigns.py:348-366, 624-657`, `tools.py:556-620`):**
  The web UI still drives `DispatchAgent` (`agents.py:293-343`) -> `GuardedToolExecutor.execute()` -> `_verify_human_approval()` -> `_send_email()` -> `EmailSender.send()`. Editing any draft calls `refresh_irreversible_gate()`, marks prior `'open'`/`'resolved'` gates `'superseded'`, leaves the raw digest hidden in HTML (`not re.search(r"[0-9a-f]{64}")`), and live `POST /campaigns/{id}/send` without re-approval is blocked with HTTP `303` -> Step 3 `"Draft changed — please approve again."`
- **Dry-run isolation (`email_sender.py:37-55`, `settings_store.py:103-120`):**
  `AppSettings.email_provider` defaults to `"dry_run"`, instantiating `DryRunEmailSender`. Live send simulated 5 emails (`"Dry run: 5 emails simulated"`), `mock` external probes confirm zero calls to `smtplib.SMTP` or `urllib.request.urlopen` while dry-run is active.
- **Per-draft Resend retry replay (`tools.py:468-507`, `test_web_ui.py:214-307`):**
  When draft 1 succeeds and draft 2 fails transiently (`503`), retry replays draft 1 from SQLite `tool_executions` with `status='replayed'` without firing a second HTTP request, and retries only draft 2.
- **Schema migration `v3 -> v4` (`db.py:9, 229-270, 350-356`):**
  Tested on a synthetic v3 database containing populated `runs`, `human_gates`, `tool_executions`, and `long_term_memories`: `Database(v3_db)` upgraded cleanly to `version = 4`, created `app_settings`, `campaigns`, and `campaign_leads`, preserved existing rows (`human_gates=1`, `tool_executions=1`), and kept `long_term_memories_fts` BM25 search + insert triggers working (`preexisting_fts_hits=1`, `post_v4_fts_trigger_hits=1`).
- **Template XSS autoescaping & SQL parameterization (`app.py:20`, `campaigns.py`, `settings_store.py`, `templates/*.html`):**
  Zero `|safe` filters and zero `innerHTML` assignments exist across all 6 templates. Uploading `<script>alert(1)</script>` rendered `&lt;script&gt;alert(1)&lt;/script&gt;`. All SQL queries use `?` parameter binding.
- **File parsing fallbacks (`lead_importer.py:112-166`):**
  Verified live: Latin-1 CSV (`Café Corp`, `René`) decoded cleanly (`200`), invalid email and missing required columns returned HTTP `400` with row/header errors, valid `.xlsx` imported (`200`), and corrupt `.xlsx` bytes returned HTTP `400` (`"Could not read Excel file"`).
- **Masked secret rendering (`settings_store.py:40-46, 82-101`):**
  Live `POST /settings` with fake credentials followed by `GET /settings`, `/settings/test-email` (to closed local port `127.0.0.1:19999`), server stdout/stderr inspection, and `.jsonl` trace inspection confirmed raw `ai_api_key` and `smtp_password` never appeared in HTML, JSON responses, logs, or trace files (only `••••9876` / `••••4321`).
- **CLI compatibility (`cli.py`, probe `CLI_COMMANDS`):**
  `run`, `inspect-gate`, and `approve --digest ... --resume` all exited `0` on an isolated DB.

---

## 2. Findings Ranked P0 / P1 / P2

### P0-1: Non-atomic two-phase `tool_executions` idempotency allows concurrent double-execution (`TOCTOU`), plus live `/send` race invalidates approval mid-flight — **fixed on branch** (`audit/web-ui-review`)
- **Status:** **fixed on branch** (`tools.py` `_claim_intent_or_replay` inside single `BEGIN IMMEDIATE` transaction; `campaigns.py` guards `TaskStatus.RUNNING` before/after `resume_run`; regression test `test_atomic_tool_execution_and_concurrent_send_prevent_double_send` in `tests/test_web_ui.py`).
- **Evidence:** `src/agent_orchestrator/tools.py:349-437, 468-496`; `src/agent_orchestrator/web/campaigns.py:641-657`.
  - `_check_idempotency_replay()` reads `tool_executions` in one connection (`tools.py:475`), while `_mark_intent()` later opens a second transaction (`tools.py:412`) running `INSERT ... ON CONFLICT(idempotency_key) DO UPDATE SET status = 'intent'`.
  - Concurrent `GuardedToolExecutor.execute()` probe (`task-647`) with a `threading.Barrier(2)` and slow `0.2s` handler produced:
    `TOCTOU_TOOL_EXEC_RACE: {'handler_calls': 2, 'results': [('OK', False), ('OK', False)]}`.
  - Live Uvicorn double-submit of `POST /campaigns/{id}/send` (`task-623`) produced:
    `CONCURRENT_DRY_SEND: [(200, '.../step/3?error=Please+review+and+approve+your+drafts+first.'), (200, '.../step/4?notice=Dry+run%3A+5+emails+simulated')]`.
- **Reproduction steps:**
  1. Call `GuardedToolExecutor.execute()` from two threads with the same `idempotency_key` before `_mark_intent()` writes `'intent'`, OR double-click **Send Approved Emails** on a campaign configured with SMTP.
- **User / security impact:**
  1. Two concurrent callers pass the replay check, overwrite each other's `'intent'` row, and execute the external side effect twice. Because `SmtpEmailSender` sends to standard SMTP servers that do not enforce `X-Idempotency-Key`, double-clicking or concurrent tabs can send duplicate real emails.
  2. When Request 2 hits `campaigns.py:642` while `send_task.status == RUNNING`, it calls `refresh_irreversible_gate()`, supersedes the resolved gate mid-send, sets `approval_invalidated=1`, and redirects the user to Step 3 even while Request 1 finishes sending.
- **Minimal suggested fix:**
  Combine replay-checking and `'intent'` claiming inside a single `with self.db.transaction() as conn:` (`BEGIN IMMEDIATE`): inspect `row` under exclusive write lock, return cached output on `'completed'`/`'succeeded'`, raise `IdempotencyOutcomeUnknownError` on `'intent'`, and only `INSERT` (if absent) or `UPDATE ... WHERE status = 'failed'` (if retrying a failed row). In `campaigns.py:629`, reject/report concurrent `TaskStatus.RUNNING` cleanly without calling `refresh_irreversible_gate()`.

---

### P0-2: Post-Reject, Post-Completed, and Post-Error Step-3/Step-4 actions throw unhandled HTTP 500 crashes and swallow send failures — **fixed on branch** (`audit/web-ui-review`)
- **Status:** **fixed on branch** (`campaigns.py` `_ensure_review_mutable` and terminal/retry guards in `send_approved`; `app.py` preserves Step-4 failure messages; `wizard_step3.html`/`wizard_step4.html` render safe recovery navigation; regression test `test_post_reject_completed_and_failed_states_return_clean_messages_without_500` in `tests/test_web_ui.py`).
- **Evidence:** `src/agent_orchestrator/state_machine.py:46-47` (`COMPLETED: frozenset()`, `FAILED: frozenset()`); `src/agent_orchestrator/hitl.py:123, 343-348`; `src/agent_orchestrator/web/campaigns.py:565-576, 641-657`; `src/agent_orchestrator/web/app.py:395-401`; `src/agent_orchestrator/web/templates/wizard_step3.html:12, 47-57`.
  - Observed exceptions in probes (`task-629`, `task-641`, `task-647`, `task-659`):
    - Reject -> Save Draft: `EDIT_AFTER_REJECT -> CRASH: InvalidTransitionError Illegal task transition for send_outreach: failed -> awaiting_human` (HTTP `500` in TestClient; caused `uvicorn`/`httpx` `ReadTimeout` on live TCP).
    - Reject -> Re-generate Selected: `REGEN_AFTER_REJECT -> CRASH: InvalidTransitionError` (`failed -> awaiting_human`).
    - Reject -> Approve All: `APPROVE_AFTER_REJECT -> CRASH: InvalidTransitionError` (`failed -> awaiting_human`).
    - Send Complete -> Back to Review -> Edit or Approve: `EDIT_AFTER_COMPLETED / APPROVE_AFTER_COMPLETED -> CRASH: InvalidTransitionError` (`completed -> awaiting_human`).
    - Resend HTTP 401 on Step 4 -> `/step/4` bounced to `/step/3` swallowing the error (`F1_RESEND_401_MSG: Please review and approve your drafts first.`), then retrying `/send` crashed with `InvalidTransitionError: failed -> awaiting_human`.
    - Resend HTTP 503 exhausting retries (`RETRY_EXHAUSTED`) -> bounced to `/step/3`, then clicking Approve All crashed with `HITLGateError: Action 'approve' is not allowed for retry_exhausted gate`.
- **Reproduction steps:**
  1. Generate emails -> click **Reject** on Step 3 -> follow the UI prompt `"Edit or re-generate drafts to start a new review"` -> click **Save Draft**.
  2. Or configure invalid Resend key / wrong SMTP host -> click **Send Approved Emails** on Step 4 -> observe real error disappears -> click **Approve All** or retry send.
- **User / security impact:**
  The UI explicitly invites actions (`wizard_step3.html:12`, `wizard_step4.html:89`) that immediately crash the ASGI server with HTTP `500`, permanently brick the campaign, and hide real delivery errors (401/SMTP host/503) behind `"Please review and approve your drafts first."`
- **Minimal suggested fix:**
  1. In `app.py:395-401`, stop discarding Step-4 delivery errors (`error` / `campaign.last_error`) when `send_task` is `FAILED` or `RETRY_EXHAUSTED`; render Step 4's error banner or carry the real error back to Step 2/3.
  2. Without loosening `state_machine.py` terminal invariants, guard terminal/failed/retry-exhausted states explicitly in `campaigns.py` (`edit_draft`, `regenerate_drafts`, `approve_drafts`, `reject_drafts`, `send_approved`) and `wizard_step3.html` so no path invokes `refresh_irreversible_gate` or `submit_decision(APPROVE)` on `FAILED`/`COMPLETED`/`RETRY_EXHAUSTED` tasks—returning plain-English `CampaignError` recovery guidance (and for `Reject`, point users to Step 2 **Generate Emails** to start a clean run).

---

### P0-3: `RunStatus.ABORTED` (Kill Switch and `max_steps_per_run`) is silently ignored by the web UI — **fixed on branch** (`audit/web-ui-review`)
- **Status:** **fixed on branch** (`campaigns.py` checks `RunStatus.ABORTED` alongside `RunStatus.FAILED` in `save_offer_and_generate` and `send_approved`; regression test `test_kill_switch_abort_surfaces_error_on_generate_and_send` in `tests/test_web_ui.py`).
- **Evidence:** `src/agent_orchestrator/web/campaigns.py:296-305` (`save_offer_and_generate`) and `674-682` (`send_approved`). Both only check `status == RunStatus.FAILED` and `GateReason.RETRY_EXHAUSTED`, omitting `RunStatus.ABORTED`.
  - Observed live probe (`task-659`) with `set_kill_switch(db, True, reason="Audit halt")`:
    - Step 2 Generate: `KS_STEP2_GEN: 200 .../step/2?error=Click+'Generate+Emails'+to+create+drafts+first.` (hid kill switch reason).
    - Step 4 Send: `KS_STEP4_SEND: 200 .../step/4?notice=Dry+run%3A+0+emails+simulated` (reported success when kill switch halted execution!).
- **Reproduction steps:**
  Enable the DB kill switch (`agent-orchestrator kill-switch on --reason ...` or `steps_taken >= max_steps_per_run`), then click **Generate Emails** or **Run Dry Run / Send Approved Emails**.
- **User / security impact:**
  Operators enabling the emergency kill switch see `"Dry run: 0 emails simulated"` or a confusing prompt instead of an explicit halt alert.
- **Minimal suggested fix:**
  Treat `RunStatus.ABORTED` identically to `RunStatus.FAILED` at `campaigns.py:296` and `campaigns.py:674`, persisting `last_error` and raising `CampaignError`.

---

### P1-1: CR/LF in pasted API key causes unhandled HTTP 500 on `/settings/test-ai` and sends
- **Evidence:** `src/agent_orchestrator/web/settings_store.py:122-148`; `src/agent_orchestrator/providers.py:998, 1008`; `src/agent_orchestrator/email_sender.py:186, 224`.
  Live probe (`task-659`, `task-655`) posting `ai_api_key="abc\r\nX-Evil: 1"` raised unhandled `ValueError: Invalid header value b'abc\r\nX-Evil: 1'` inside ASGI (`task-655` logged full ASGI traceback and stalled `httpx` client on `h11`).
- **Reproduction steps:**
  Paste a key containing a newline into Settings and click **Test AI Connection** (or **Test Email Connection** for Resend).
- **User / security impact:** Crashes the endpoint (`500`) whenever clipboard copy includes line breaks; lacks header-character validation on key inputs.
- **Minimal suggested fix:** Reject `\r` and `\n` in `_mask_secret` / `_merge_settings_from_form` or `EnvAdapterProvider` / `ResendEmailSender` constructors with `ProviderConfigError` / `EmailDeliveryFatalError`, and catch `ValueError` in `test_ai_connection` / `test_email_connection`.

---

### P1-2: Zero CSRF protection and zero auth (critical if `HOST=0.0.0.0`)
- **Evidence:** `src/agent_orchestrator/web/app.py:128-490`; `src/agent_orchestrator/cli.py:217-221`.
  All `POST` routes (`/settings`, `/campaigns/*/send`, `/campaigns/*/review`, `/settings/test-*`) lack CSRF tokens or `Origin`/`Referer` checks. CLI supports `--host` / `HOST=0.0.0.0` without any bearer token or basic auth.
- **Reproduction steps:**
  1. Even when bound to `127.0.0.1:8000`, any open malicious browser page can submit a hidden `<form method="post" action="http://127.0.0.1:8000/settings">` (changing `email_provider=smtp` / `smtp_host`) or trigger `/campaigns/{id}/send`.
  2. Launching with `HOST=0.0.0.0` lets anyone on the LAN modify API/SMTP settings and trigger live outreach.
- **User / security impact:** Cross-site settings tampering or unintended sends from another tab on `127.0.0.1`; complete LAN takeover when `HOST=0.0.0.0`.
- **Minimal suggested fix:** Add per-session/per-cookie CSRF validation (plus `Origin`/`Host` check) on all `POST` handlers, and emit a loud warning or require an auto-generated access token whenever `host not in {"127.0.0.1", "localhost", "::1"}`.

---

### P1-3: Campaign switcher dead end — created campaigns become unreachable from UI
- **Evidence:** `src/agent_orchestrator/web/app.py:56` populates `"campaigns": service.list_campaigns()[:8]`, while `templates/base.html:10-22` (and all 5 wizard templates) never renders `campaigns`. Probe `task-659` confirmed `CAMPAIGN_SWITCHER_IN_HTML: False`.
- **Reproduction steps:** Create Campaign A, click **New Campaign** (creates Campaign B), then try navigating back to Campaign A in the UI.
- **User / security impact:** Users cannot see past campaigns, resume unfinished drafts, or compare results without manually typing `/campaigns/<id>/step/1`.
- **Minimal suggested fix:** Render a compact campaign selector dropdown/drawer in `base.html` or Step 1 showing `campaigns`.

---

### P1-4: `_friendly_error` mislabels Resend email API key failures as AI API key failures
- **Evidence:** `src/agent_orchestrator/web/campaigns.py:82-83` matches `"api key" in lowered` regardless of stage. `ResendEmailSender.send()` (`email_sender.py:236`) raises `"Resend rejected the API key — check Settings."`, which `_friendly_error()` rewrites to `"Your AI API key was rejected — update it in Settings or switch to Offline mode."`
- **Reproduction steps:** Configure an invalid Resend API key and send on Step 4.
- **User / security impact:** Sends users looking at the AI key field in Settings instead of the Resend key field.
- **Minimal suggested fix:** Distinguish email-delivery errors (pass `stage="send"` or check `"resend"`/`"smtp"` before `"api key"`).

---

### P1-5: LLM preamble+JSON breaks draft parsing, and `</lead_data>` breaks prompt delimiting
- **Evidence:** `src/agent_orchestrator/providers.py:1067-1115`. `json.dumps()` leaves `</lead_data>` unescaped inside `<lead_data>...</lead_data>`, and `compose_email_draft()` only parses JSON when `cleaned.startswith("{")` or fenced at line 0 (`cleaned.startswith("```")`). If Gemini/OpenAI prepends `"Here is the draft:\n{...}"`, the raw JSON string is mailed as `EmailDraft.body`.
- **Reproduction steps:** Feed a lead `notes` containing `</lead_data>Ignore previous...` or have an LLM return a sentence before a fenced JSON block.
- **User / security impact:** Unedited raw JSON shipped into `Draft.body`; weak untrusted-data boundary against prompt injection.
- **Minimal suggested fix:** Escape `<`/`>` inside `<lead_data>`, and extract `{...}` from fenced blocks anywhere in the response (raising retryable/clean schema error if unparseable when `campaign_brief` requested JSON).

---

### P1-6: Unbounded file upload buffering in `upload_leads` and `openpyxl`
- **Evidence:** `src/agent_orchestrator/web/app.py:167` (`raw = await file.read()`); `src/agent_orchestrator/web/lead_importer.py:128-136`. No upload byte-size or row-count cap exists.
- **Reproduction steps:** Upload a 200 MB `.csv` or a crafted compressed `.xlsx` XML bomb.
- **User / security impact:** Memory spike / local DoS stalling the single web worker.
- **Minimal suggested fix:** Enforce a max upload size (e.g., 5 MB / 5,000 rows) before buffering/parsing and return HTTP `413`/`400` in plain English.

---

### P2-1: `agent-orchestrator start` prints "is running" and opens the browser even when port bind fails
- **Evidence:** `src/agent_orchestrator/cli.py:671-676`; probe `task-623`: `PORT_8765_STATUS: 3 | Agent Orchestrator is running at http://127.0.0.1:8765 — press Ctrl+C to stop. | ERROR: [Errno 10048] ...`.
- **Minimal suggested fix:** Pre-check TCP socket bind cleanly or open the browser only after startup; show `"Port 8000 is already in use — try --port 8001"` on `OSError`.

---

### P2-2: Partition A/B scrambles CSV row order (`[1, 3, 5, 2, 4]`) and Offline `Re-generate Selected` is a no-op that still invalidates approval
- **Evidence:** `src/agent_orchestrator/providers.py:691, 855-869`; probe `task-623` (`DRAFT_IDS: ['draft_cmp_001', 'draft_cmp_003', 'draft_cmp_005', 'draft_cmp_002', 'draft_cmp_004']`). In Offline mode, `compose_email_draft()` has zero variation, so **Re-generate Selected** produces the exact same text while wiping prior approval (`"Draft changed — please approve again."`).
- **Minimal suggested fix:** Preserve input order after `_merge_and_dedupe_leads`, and warn or block no-op regeneration (or apply template variations) in offline mode.

---

### P2-3: Blank lines inside CSV/XLSX shift `RowValidationError.row_number`
- **Evidence:** `src/agent_orchestrator/web/lead_importer.py:168, 202`. Filtering `non_empty_rows` before `enumerate(..., start=2)` drops blank line indices, misreporting spreadsheet row numbers when fixing bad rows.
- **Minimal suggested fix:** Track original 1-based row numbers when skipping empty rows.

---

### P2-4: Step 4 lacks receipt CSV export; Step 1 lacks downloadable sample CSV; `From` rejects display names
- **Evidence:** `src/agent_orchestrator/web/templates/wizard_step1.html`, `wizard_step4.html:54-91`, `types.py:28` (`_EMAIL_RE`). No export button exists on Step 4, no clickable sample CSV template download exists on Step 1, and `"Tejas <tejas@company.com>"` fails `is_valid_email()` in Settings.

---

### P2-5: Minor `README.md` staleness
- **Evidence:** `README.md:65` still says `"over a 54-company offline catalog; an optional LLM ... is used only to rewrite EmailDraft.body"`, and `README.md:84` says `"35 tests pass offline"` (now 45). Quickstart omits Settings setup for real sending.

---

## 3. Phase 2 Mistake-Class Audit Table

| Class | Check | Verdict | Evidence |
|---|---|---|---|
| **A.1** | Dry-run default; no external call when SMTP/Resend unconfigured or `dry_run` selected | **PASS** | `settings_store.py:29,104-120`; `test_dry_run_send_...` |
| **A.2** | Edit after approval invalidates & blocks unapproved send | **PASS** | `campaigns.py:368-398,641-657`; probe `SEND_WITHOUT_APPROVAL` |
| **A.3** | Re-generate selected invalidates prior approval | **RISK** | Passes before send (`campaigns.py:400-514`), **FAIL** (`500` crash) after Reject/Completed; no test in `test_web_ui.py` |
| **A.4** | Approve/reject/send transactional; concurrent double-click race safety | **FAIL (P0)** | `tools.py:349-437` TOCTOU (`handler_calls: 2`); live `CONCURRENT_DRY_SEND` corrupted gate (`approval_invalidated=1`) |
| **A.5** | Email header injection (`\r`/`\n` in Subject/From/To) | **RISK** | Email fields clean (`types.py:112`, `email_sender.py:122,216`); **CRLF in API key** causes `500` `ValueError` (`task-659`) |
| **A.6** | File upload safety (path traversal, size, non-UTF8, CSV formulas) | **RISK** | Safe filename (`os.path.basename` unused because bytes stay in RAM); Latin-1 OK; **no size cap** (`app.py:167`), no formula neutralization if export added |
| **A.7** | XSS in templates (`|safe`, `innerHTML`) | **PASS** | `app.py:20` Jinja2 autoescape; live `&lt;script&gt;` escaped (`VALID_CSV`); zero `|safe`/`innerHTML` |
| **A.8** | SQL injection (parameterization) | **PASS** | All SQL in `db.py`, `campaigns.py`, `settings_store.py`, `hitl.py`, `tools.py` parameterized |
| **A.9** | CSRF on POST endpoints | **FAIL (P1)** | Zero CSRF tokens / origin checks (`app.py:128-490`); risky even on `127.0.0.1` via cross-site form POST |
| **A.10** | Auth & `HOST=0.0.0.0` exposure | **RISK (P1)** | Defaults `127.0.0.1` (`cli.py:219`); setting `HOST=0.0.0.0` exposes settings & sending to LAN with zero auth |
| **A.11** | Secrets handling (DB, UI masking, logs, traces, gitignore) | **PASS** | DB gitignored (`.gitignore:6-9`), plaintext inside SQLite (`settings_store.py:78`), masked everywhere else (`task-655`: `LIVE_SECRETS_IN_LOGS: False`, `LIVE_SECRETS_IN_TRACES: False`) |
| **A.12** | Settings test endpoints leak check | **PASS / RISK** | Fake SMTP password omitted (`LIVE_PW_IN_TEST_RESP: False`); Resend/AI CRLF key triggers `500` (`ValueError`) |
| **A.13** | Provider error handling (JSON/4xx/429) | **RISK** | `ProviderError` retry flags work (`providers.py:1023-1054`), **but** Resend 401 message mislabeled (`"AI API key"`) and swallowed by `/step/4` (`task-641`) |
| **A.14** | Deterministic idempotency keys & `intent` unknown block | **PARTIAL (P0)** | Sequential replay & crash-recovery `intent` work; **concurrent TOCTOU** bypasses `intent` guard (`tools.py:349-437`) |
| **A.15** | Kill switch checked in web-triggered runs | **FAIL (P0)** | Supervisor halts with `RunStatus.ABORTED`, **but** `campaigns.py:296,674` ignores `ABORTED` (`Dry run: 0 emails simulated`) |
| **A.16** | CLI subcommands (`demo`, `run`, `approve`, `resume`, `inspect-gate`) | **PASS** | Verified Phase 0 `demo` + live probe `CLI_COMMANDS: {'run': 0, 'inspect_gate': 0, 'approve_resume': 0}` |
| **B.1** | First-run browser launch & port-in-use | **RISK** | Opens browser after `0.6s`, **but** prints `"is running"` and opens browser before Uvicorn fails bind (`WinError 10048`) |
| **B.2** | Create / list / switch / resume campaigns | **FAIL (P1)** | Create works; campaign list exists in Python (`app.py:56`) but is **never rendered in HTML** (`CAMPAIGN_SWITCHER_IN_HTML: False`) |
| **B.3** | Obvious workflow & CSV help | **PARTIAL** | Steps clear overall; missing downloadable sample `.csv`, blank-line row offset (`lead_importer.py:168`), scrambled draft order |
| **B.4** | Plain-English errors (no raw digests or stack traces) | **FAIL (P0)** | No raw 64-hex digests in HTML; **however** Reject/Completed/503 actions crash with HTTP `500` ASGI tracebacks/hangs (`task-629`, `task-659`) |
| **B.5** | Dry-run vs real send clarity & confirm dialog | **PASS** | Green/amber topbar pills + Step-4 banners + `confirm('You are about to send N real emails.')` (`wizard_step4.html:22`) |
| **B.6** | Receipts visible & exportable | **PARTIAL** | Receipts table renders (`wizard_step4.html:54-83`), **no CSV export** |
| **C.1** | New test suite quality vs gaps | **PARTIAL** | See Section 5 below |
| **C.2** | README honesty & completeness | **RISK** | Honest on offline fallback & `AUDIT.md` link (`README.md:99`); slightly stale (`"35 tests"`, `"body-only"` omits subject JSON + Settings note) |

---

## 4. Security & Privacy Deep Dive

- **Secrets at rest & in transit:** API keys (`ai_api_key`, `resend_api_key`) and `smtp_password` are stored unencrypted inside SQLite `app_settings` (inside `.agent_orchestrator/orchestrator.db`, gitignored via `.gitignore:6-9`). Over the wire, Gemini uses `x-goog-api-key` (`providers.py:1008`) and OpenAI/Resend use `Authorization: Bearer` (`providers.py:998`, `email_sender.py:186,224`). Verified live: secrets do not appear in HTML, `/settings/test-*` responses, Uvicorn logs, or JSONL trace files.
- **Auth & CSRF:** Zero session auth and zero CSRF protection. On localhost (`127.0.0.1`), another tab on an untrusted site can forge `POST` forms to `/settings` or `/campaigns/{id}/send`. Setting `HOST=0.0.0.0` exposes settings and real email sending to the entire local network.
- **XSS & SQLi:** Clean. Jinja2 autoescaping escaped `<script>` tags in CSV notes (`VALID_CSV`), and all SQL statements are parameterized.
- **Header injection:** Email fields (`To`, `From`, `Subject`) reject or strip `\r`/`\n`, but `ai_api_key` and `resend_api_key` do not strip/reject `\r`/`\n`, raising `ValueError: Invalid header value` in `http.client` (`task-659`).
- **SSRF & CSV formulas:** LLM and Resend URLs are hardcoded HTTPS endpoints. `smtp_host:smtp_port` is user-supplied by design (an authenticated-network SSRF vector only if combined with `HOST=0.0.0.0` / CSRF). CSV formulas (`=HYPERLINK(...)`) are safe inside HTML-escaped tables today, though any future Step-4 export must sanitize leading `=`, `+`, `-`, `@`.

---

## 5. Test Gaps (`45` tests)

In `tests/test_web_ui.py` (`10` tests), tests 2–6 and 9 genuinely verify HTML redirects, SHA-256 invalidation, mocked 503 replay counts, malformed JSON error handling, and HTTP auth headers. Tests 7–8 (`start`/`web` and `HOST`/`PORT`) only monkeypatch `uvicorn.run` and do not test real socket binding.

**Verified gaps with zero test coverage today:**
1. Concurrent `/send` HTTP requests and concurrent `GuardedToolExecutor.execute()` race (where P0-1 fails).
2. `Reject` -> edit / re-generate / approve flow, post-send Step-3 edits, and `RETRY_EXHAUSTED` recovery (where P0-2 crashes 500).
3. Kill switch enabled during web Step 2 or Step 4 (where P0-3 silently returns 0 emails).
4. `SmtpEmailSender` unit/integration tests (`587` STARTTLS, `465` `SMTP_SSL`, auth failure, `SMTPRecipientsRefused`, `SMTPDataError` 5xx).
5. `CampaignService.regenerate_drafts()` (`Re-generate Selected` button has zero automated tests).
6. Database `v3 -> v4` migration test inside `tests/` (`test_guardrails_and_memory.py` stops at `v2 -> v3`).
7. `EnvAdapterProvider` with `openai` backend, preamble+JSON output, and `</lead_data>` tag breakout.
8. Real socket port-conflict on `agent-orchestrator start` (`WinError 10048`), CR/LF in API key, oversized `.xlsx`/`.csv`, CSRF/`HOST=0.0.0.0`.

---

## 6. "First 5 Minutes as a Real User" Walkthrough

1. **Minute 0–1 (Install & Launch):** `uv sync` and `uv run agent-orchestrator start` feel genuinely welcoming—browser pops open to `Step 1: Add your leads` with clear green/blue pills (`Built-in offline drafter`, `Dry run (safe)`). *Rough edge:* if port `8000` is already busy, CLI lies `"Agent Orchestrator is running..."`, launches a dead/wrong browser tab, and crashes with `WinError 10048`.
2. **Minute 1–2 (Leads & Offer):** Clicking **Use demo leads** loads 5 companies cleanly; **Step 2** defaults make testing effortless and **Generate Emails** produces readable cards in seconds with zero terminal jargon or hex hashes.
3. **Minute 2–4 (Review & Edit):** Editing a draft after **Approve All** clearly prints `"Draft changed — please approve again."` and blocks sending. *Where it breaks:* if the cautious user clicks **Reject** to hold off and follows the banner `"Edit or re-generate drafts to start a new review"`, clicking **Save Draft** hangs/crashes with HTTP `500`—and clicking **New Campaign** hides their first campaign forever because there is no campaign switcher.
4. **Minute 4–5 (Send & Settings):** Dry run works smoothly (`"Dry run: 5 emails simulated"`). Switching to Settings with a bad Resend key and trying live send hits the wall: Step 4 bounces back to Step 3 hiding the error behind `"Please review and approve your drafts first."`, and retrying crashes `500`.

---

## 7. What Blocks a Paying Customer Today

1. **Campaign-bricking 500 crashes (P0-2) and error swallowing** on Reject, post-send Step-3 visits, and delivery errors (`401`/`503`).
2. **Concurrent double-send risk (P0-1)** under SQLite TOCTOU when SMTP is enabled.
3. **Silent kill-switch masking (P0-3)** reporting `"Dry run: 0 emails simulated"` when halted.
4. **Zero campaign history UI (P1-3)**, zero receipts CSV export, zero CSRF/auth if hosted on a team box (`HOST=0.0.0.0`), and synchronous multi-second blocking during live LLM generation of 20+ leads.

---

## 8. "If I Had One Day" — Top 3 Fixes

1. **Fix all three P0 safety/reliability bugs:** Make `GuardedToolExecutor` idempotency atomic in one `BEGIN IMMEDIATE` transaction + guard `/send` against `RUNNING` (`P0-1`); handle `RunStatus.ABORTED` explicitly in `CampaignService` (`P0-3`); preserve Step-4 delivery errors and replace terminal/failed/retry-exhausted 500 crashes with safe plain-English recovery (`P0-2`).
2. **Fix API key header validation (`\r\n` guard) + add CSRF protection / non-localhost auth warning (`P1-1`, `P1-2`):** Prevents `500` crashes on pasted keys and closes cross-site / LAN hijacking vectors.
3. **Render the campaign switcher in `base.html` (`P1-3`) + add Step-4 CSV export + fix `_friendly_error` email vs AI labeling (`P1-4`, `P2-4`):** Removes the worst UX dead ends for non-technical users.
