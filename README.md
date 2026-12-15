# Agent Orchestration System

Guardrailed multi-agent supervisor in Python 3.12 backed by SQLite and JSONL trace logs. Demonstrated on a 20-lead company research and outreach workflow.

## Architecture

```mermaid
flowchart LR
    M["Tier 2 Episodic + Tier 3 SQLite Vector Memory"] --> S["Supervisor (6-state typed DAG)"]
    S --> R["Research Batches (2 x 10 leads)"]
    R --> DM["Deterministic Merge + Dedupe"]
    DM --> E["Enrichment Batches (2 x 10 leads)"]
    E --> D["Drafting Agent (personalized emails)"]
    D --> H["Mandatory HITL Gate (SHA-256 digest)"]
    H -->|approve| X["GuardedToolExecutor (send_email)"]
    X --> O["SQLite + JSONL Traces & Metrics"]
    X --> M
```

See [docs/design.md](docs/design.md) for the Shape A vs Shape B architecture comparison and the three enforced domain invariants.

## Verified run metrics

Measured from three sequential CLI runs on `D:\Agent Orchestration System\.agent_orchestrator\orchestrator.db`, covering one happy path, one memory-recall run, and one injected-failure escalation resolved via human intervention:

| Metric | Measured value | Notes |
| --- | --- | --- |
| Runs executed | `3` | All 3 completed after HITL approvals |
| Tasks completed | `18 of 18` | `100.00%` task success rate |
| Retries | `3` (`0.167` per task) | Triggered by `--fault enrich_batch_1:3` |
| Human escalations | `4` (`0.222` rate) | 3 irreversible email gates and 1 retry exhaustion |
| Average and p95 latency | `526.157 ms` / `786.016 ms` | Real wall-clock timing via `time.perf_counter()` |
| Synthetic tokens | `23,087` in, `51,491` out | Estimated by `count_tokens` in offline mode |
| Synthetic cost | `$0.088780` total, `$0.029593` per run | Estimated via `PRICING_PER_1M_TOKENS` with zero real API spend |

## Sample HITL trace

Excerpt from an actual run trace showing the mandatory pre-dispatch `hitl_paused` event and operator `hitl_resumed` approval bound to the same SHA-256 `payload_digest`:

```json
{"event_id":"evt_5630e8c557c7","run_id":"run_931b1f994742","task_id":"send_outreach","agent_role":"dispatcher","event_type":"hitl_paused","timestamp":"2026-12-15T14:54:41.415466Z","details":{"gate_id":"gate_19c54b758569","reason":"irreversible_action","payload_digest":"67e22f385bf95caa685cb19ce55961e219503740b5b4eced931b8489cb155fb4","allowed_actions":["approve","reject","abort"],"summary":"Approve external dispatch of 20 outreach emails for run run_931b1f994742"}}
{"event_id":"evt_7d2d757b2c0a","run_id":"run_931b1f994742","task_id":"send_outreach","agent_role":"dispatcher","event_type":"hitl_resumed","timestamp":"2026-12-15T14:54:42.853258Z","details":{"gate_id":"gate_19c54b758569","decision_id":"dec_88cab8360e15","action":"approve","reviewer":"operator","payload_digest":"67e22f385bf95caa685cb19ce55961e219503740b5b4eced931b8489cb155fb4"}}
```

`GuardedToolExecutor` verifies that persisted digest against every email payload before `send_email` runs and records `idempotency_key` entries in SQLite so resumed runs never double-send.

```mermaid
sequenceDiagram
    actor You
    participant CLI as agent-orchestrator CLI
    participant Sup as Supervisor
    participant DB as SQLite Memory and Gates
    participant Tools as GuardedToolExecutor

    You->>CLI: run --goal "Find 20 qualified leads..."
    CLI->>Sup: start_run()
    Sup->>DB: Recall past runs and contacted domains
    Sup->>Tools: Run research, enrichment, and drafting tools
    Sup->>DB: Save checkpoint and open gate with SHA-256 digest
    CLI-->>You: Paused (awaiting_human)

    You->>CLI: inspect-gate run_id
    CLI->>DB: Load gate summary and draft previews
    CLI-->>You: Show 20 drafts and payload_digest

    You->>CLI: approve run_id --digest hash --resume
    CLI->>DB: Save HumanDecision(approve)
    CLI->>Sup: resume_run()
    Sup->>Tools: send_email (verifies digest and idempotency key)
    Sup->>DB: Save episode, lead registry, and trace log
    CLI-->>You: Completed (20 emails sent, 0 duplicates)
```

See [docs/design.md](docs/design.md) for the full end-to-end flowchart covering retries, interventions, and kill-switch paths.

## Modules

- `src/agent_orchestrator/types.py` defines branded IDs, strict Pydantic v2 models, and `compute_payload_digest`.
- `src/agent_orchestrator/state_machine.py` enforces `ALLOWED_TRANSITIONS` over `pending`, `running`, `retrying`, `awaiting_human`, `completed`, and `failed`.
- `src/agent_orchestrator/supervisor.py` schedules the batched DAG, merges specialist outputs deterministically, and checkpoints every transition.
- `src/agent_orchestrator/memory.py` implements `ShortTermMemory` checkpoints, `EpisodicMemory` run history, and `LongTermMemory` 128-dim SQLite vector search plus `lead_registry`.
- `src/agent_orchestrator/tools.py` enforces role permissions, step caps, kill switches, idempotency replay, and approval digest checks.
- `src/agent_orchestrator/hitl.py` manages `irreversible_action` and `retry_exhausted` pause gates and human decisions.
- `src/agent_orchestrator/observability.py` writes SQLite and append-only JSONL traces and computes summary metrics.
- `src/agent_orchestrator/providers.py` provides `DeterministicOfflineProvider` with 54 accounts and fault injection, plus optional live adapters.

## Quick start and commands

Run inside `D:\Agent Orchestration System`:

```powershell
# Install and run lint + tests
uv sync
uv run ruff check src tests
uv run pytest -v

# 1. Start a happy-path run (pauses at HITL gate with 20 drafted emails)
uv run agent-orchestrator run --goal "Find 20 qualified leads and draft outreach emails"

# 2. Inspect and approve the pending gate, then resume
uv run agent-orchestrator inspect-gate <run_id>
uv run agent-orchestrator approve <run_id> --digest <payload_digest> --resume

# 3. Simulate specialist failure past retry limit, then intervene and resume
uv run agent-orchestrator run --max-retries 2 --fault enrich_batch_1:3
uv run agent-orchestrator intervene <run_id> --action grant_retry_override --extra-retries 1 --resume

# 4. Inspect memory, traces, and aggregated metrics
uv run agent-orchestrator memory --query "cloud infrastructure"
uv run agent-orchestrator trace <run_id> --source jsonl
uv run agent-orchestrator metrics
```

## Offline catalog and synthetic metrics

`OFFLINE_CATALOG` in `src/agent_orchestrator/providers.py` holds 54 unique B2B accounts across partitions A and B, and sequential runs sharing one SQLite database exclude previously contacted domains from `lead_registry`, so cumulative contacts cap at 54 rather than repeating domains.

Under the default `DeterministicOfflineProvider`, token counts, USD cost estimates from `PRICING_PER_1M_TOKENS` and `count_tokens`, and simulated email sends are synthetic deterministic values rather than real API spend. Local `latency_ms` measures wall-clock execution via `time.perf_counter()`. Real LLM token spend applies only when `ORCHESTRATOR_PROVIDER` is explicitly set to `gemini` with `GEMINI_API_KEY`, or `openai` with `OPENAI_API_KEY`.

## Environment

Verified local environment:

- Python `3.12.16`
- `uv` `0.13.6`
- SQLite `3.53.1` via `uv run python -c "import sqlite3; print(sqlite3.sqlite_version)"`
