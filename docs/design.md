# Architecture and domain invariants

This record captures the orchestration shape chosen for `agent-orchestrator` and the invariants enforced at runtime boundaries.

## Design alternatives

Two orchestration shapes were evaluated before writing code.

| Dimension | Shape A, single-owner supervisor and SQLite | Shape B, actor message bus and external vector DB |
| --- | --- | --- |
| State ownership | Supervisor owns the transition reducer and merges immutable specialist outputs. | Specialists publish to an async queue and mutate shared memory. |
| Pause and resume | Checkpoints live in SQLite, so HITL gates pause cleanly across separate CLI processes. | In-flight queue state requires custom serialization or a background daemon. |
| Memory persistence | SQLite stores Tier 1 checkpoints, Tier 2 episodes, and Tier 3 float32 vector blobs. | Requires native vector store wheels and separate broker synchronization. |
| Failure surface | Deterministic merge order and transactional persistence with one writer. | Concurrent writes and race conditions across separate storage engines. |

Shape A won because every piece of state has one owner (`Supervisor` for run transitions, `Database` transactions for persistence) and human approval pauses survive process exit without extra services.

## Task state machine

Every task node in the workflow DAG follows `ALLOWED_TRANSITIONS` in `src/agent_orchestrator/state_machine.py`.

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: dependencies completed
    pending --> awaiting_human: pre-action HITL gate required

    running --> completed: output validated
    running --> retrying: error and retries_used < max_retries
    running --> awaiting_human: error and retries_used >= max_retries
    running --> failed: permission, cap, or kill-switch error

    retrying --> running: next attempt scheduled
    retrying --> awaiting_human: human escalation triggered
    retrying --> failed: halted

    awaiting_human --> pending: human approves pre-action gate
    awaiting_human --> retrying: human grants retry override
    awaiting_human --> completed: human provides manual output
    awaiting_human --> failed: human rejects or aborts

    completed --> [*]
    failed --> [*]
```

## End-to-end workflow and safety gates

```mermaid
flowchart TD
    Start["1. You run: agent-orchestrator run"] --> KS{"Kill switch active?"}
    KS -->|Yes| Abort["Run aborted immediately"]
    KS -->|No| Recall["Supervisor checks SQLite episodic and vector memory"]
    Recall --> Research["Research batches find up to 20 uncontacted leads"]
    Research --> Merge1["Supervisor merges and deduplicates by domain"]
    Merge1 --> Enrich["Enrichment batches look up decision makers"]
    Enrich --> FailCheck{"Enrichment outcome"}
    FailCheck -->|Error with retries left| Retry["Schedule retry up to max-retries"]
    Retry --> Enrich
    FailCheck -->|Retries exhausted| GateRetry["PAUSE: awaiting_human retry_exhausted"]
    GateRetry --> Intervene["You run: inspect-gate then intervene"]
    Intervene -->|grant_retry_override| Enrich
    Intervene -->|provide_manual_result| Draft
    Intervene -->|abort| Abort
    FailCheck -->|All succeeded| Draft["Drafting agent writes personalized emails"]
    Draft --> GateSend["PAUSE: awaiting_human irreversible_action"]
    GateSend --> Inspect["You run: inspect-gate to preview drafts and digest"]
    Inspect -->|You run: reject| RejectEnd["Run stops, zero emails sent"]
    Inspect -->|You run: approve with digest and --resume| Send["GuardedToolExecutor checks digest and sends emails"]
    Send --> SaveMem["Save episodic run, vector memory, and JSONL trace"]
    SaveMem --> Done["Run completed"]
```

## Pause and resume across CLI commands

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

## Domain invariants

Three invariants hold across every run and are enforced in code rather than prompts.

1. **Irreversible action gate.** Tools marked `requires_approval=True` in `ToolPolicy` cannot run until a human decision exists. `Supervisor` pauses `send_outreach` at `awaiting_human` (`GateReason.IRREVERSIBLE_ACTION`) with the SHA-256 `payload_digest` of the proposed drafts, and `GuardedToolExecutor._verify_human_approval` re-computes and matches that digest before `send_email` executes. Modifying any draft invalidates the approval and raises `ApprovalRequiredError`.
2. **Retry escalation.** `transition_task` rejects any transition into `retrying` if `retries_used + 1 > max_retries`. When an attempt fails and `retries_used >= max_retries`, `HITLGateManager.open_retry_exhausted_gate` pauses the task and run at `awaiting_human` (`GateReason.RETRY_EXHAUSTED`), restricting resolution to `grant_retry_override`, `provide_manual_result`, or `abort`.
3. **Kill-switch dominance.** `system_controls.kill_switch` is checked at run start, before every scheduler step in `Supervisor._execute_loop`, and inside `GuardedToolExecutor.execute` before any permission or idempotency check. When enabled, execution emits `kill_switch_triggered`, raises `KillSwitchActiveError`, halts pending tasks, and marks the run `aborted`.
