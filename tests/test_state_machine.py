from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_orchestrator.db import Database
from agent_orchestrator.state_machine import (
    ALLOWED_TRANSITIONS,
    InvalidTransitionError,
    compute_run_status,
    transition_task,
)
from agent_orchestrator.types import (
    AgentRole,
    FaultSpec,
    GateId,
    GateReason,
    QualifiedLead,
    RunId,
    RunState,
    RunStatus,
    TaskId,
    TaskNode,
    TaskStatus,
    normalize_domain,
)


def _make_task(
    task_id: str = "t1",
    status: TaskStatus = TaskStatus.PENDING,
    *,
    max_retries: int = 2,
    retries_used: int = 0,
    attempt: int = 0,
    gate_reason: GateReason | None = None,
) -> TaskNode:
    return TaskNode(
        task_id=TaskId(task_id),
        name=f"Task {task_id}",
        role=AgentRole.RESEARCH,
        status=status,
        max_retries=max_retries,
        retries_used=retries_used,
        attempt=attempt,
        gate_reason=gate_reason,
    )


def test_allowed_transitions_covers_all_statuses() -> None:
    assert set(ALLOWED_TRANSITIONS.keys()) == set(TaskStatus)


def test_illegal_transitions_matrix_raises() -> None:
    for src in TaskStatus:
        for dst in TaskStatus:
            if dst in ALLOWED_TRANSITIONS[src]:
                continue
            task = _make_task(
                status=src,
                gate_reason=GateReason.IRREVERSIBLE_ACTION
                if src == TaskStatus.AWAITING_HUMAN
                else None,
            )
            with pytest.raises(InvalidTransitionError):
                transition_task(
                    task,
                    dst,
                    gate_reason=GateReason.RETRY_EXHAUSTED
                    if dst == TaskStatus.AWAITING_HUMAN
                    else None,
                )


def test_transition_increments_attempt_and_retries_and_enforces_invariants() -> None:
    t = _make_task(max_retries=2)
    t = transition_task(t, TaskStatus.RUNNING)
    assert t.status == TaskStatus.RUNNING
    assert t.attempt == 1
    assert t.retries_used == 0

    t = transition_task(t, TaskStatus.RETRYING, last_error="timeout 1")
    assert t.status == TaskStatus.RETRYING
    assert t.retries_used == 1
    assert t.last_error == "timeout 1"

    t = transition_task(t, TaskStatus.RUNNING)
    assert t.attempt == 2

    t = transition_task(t, TaskStatus.RETRYING, last_error="timeout 2")
    assert t.retries_used == 2

    t = transition_task(t, TaskStatus.RUNNING)
    assert t.attempt == 3

    with pytest.raises(InvalidTransitionError):
        transition_task(t, TaskStatus.RETRYING, last_error="timeout 3")

    with pytest.raises(InvalidTransitionError):
        transition_task(t, TaskStatus.AWAITING_HUMAN)

    t = transition_task(
        t,
        TaskStatus.AWAITING_HUMAN,
        gate_reason=GateReason.RETRY_EXHAUSTED,
        gate_id=GateId("gate_1"),
        last_error="timeout 3",
    )
    assert t.status == TaskStatus.AWAITING_HUMAN
    assert t.gate_reason == GateReason.RETRY_EXHAUSTED
    assert t.gate_id == GateId("gate_1")

    t = transition_task(
        t,
        TaskStatus.RETRYING,
        max_retries_override=3,
    )
    assert t.max_retries == 3
    assert t.retries_used == 3

    t = transition_task(t, TaskStatus.RUNNING)
    assert t.attempt == 4

    t = transition_task(t, TaskStatus.COMPLETED, output_payload={"leads": []})
    assert t.status == TaskStatus.COMPLETED
    assert t.last_error is None
    assert t.gate_reason is None
    assert t.output_payload == {"leads": []}


def test_pre_action_approval_path_preserves_attempt_count() -> None:
    t = _make_task("send_outreach")
    t = transition_task(
        t,
        TaskStatus.AWAITING_HUMAN,
        gate_reason=GateReason.IRREVERSIBLE_ACTION,
        gate_id=GateId("gate_send"),
    )
    assert t.attempt == 0
    t = transition_task(t, TaskStatus.PENDING)
    assert t.gate_reason is None
    assert t.gate_id is None
    t = transition_task(t, TaskStatus.RUNNING)
    assert t.attempt == 1


def test_task_node_rejects_invalid_invariants_at_boundary() -> None:
    with pytest.raises(ValidationError):
        TaskNode(
            task_id=TaskId("t1"),
            name="Bad",
            role=AgentRole.RESEARCH,
            status=TaskStatus.AWAITING_HUMAN,
        )

    with pytest.raises(ValidationError):
        TaskNode(
            task_id=TaskId("t1"),
            name="Bad",
            role=AgentRole.RESEARCH,
            retries_used=3,
            max_retries=2,
        )

    with pytest.raises(ValidationError):
        QualifiedLead.model_validate(
            {
                "lead_id": "lead_1",
                "company_name": "Acme",
                "domain": "acme.io",
                "industry": "SaaS",
                "employee_count": 100,
                "headquarters": "Austin",
                "funding_stage": "Series A",
                "fit_score": 0.9,
                "qualification_reason": "Strong fit",
                "unexpected": "nope",
            }
        )

    assert normalize_domain("  ACME.IO ") == "acme.io"
    assert FaultSpec.parse("research_batch_1:2") == FaultSpec(
        task_id=TaskId("research_batch_1"),
        fail_count=2,
    )


def test_compute_run_status_covers_all_run_statuses() -> None:
    t1 = _make_task("t1", TaskStatus.PENDING)
    t2 = _make_task("t2", TaskStatus.PENDING)
    base = RunState(run_id=RunId("run_1"), goal="Test", tasks={t1.task_id: t1, t2.task_id: t2})
    assert compute_run_status(base) == RunStatus.CREATED

    running = base.model_copy(
        update={"tasks": {t1.task_id: transition_task(t1, TaskStatus.RUNNING), t2.task_id: t2}}
    )
    assert compute_run_status(running) == RunStatus.RUNNING

    paused = base.model_copy(
        update={
            "tasks": {
                t1.task_id: transition_task(
                    t1, TaskStatus.AWAITING_HUMAN, gate_reason=GateReason.IRREVERSIBLE_ACTION
                ),
                t2.task_id: t2,
            }
        }
    )
    assert compute_run_status(paused) == RunStatus.AWAITING_HUMAN

    failed_t1 = transition_task(transition_task(t1, TaskStatus.RUNNING), TaskStatus.FAILED)
    failed = base.model_copy(update={"tasks": {t1.task_id: failed_t1, t2.task_id: t2}})
    assert compute_run_status(failed) == RunStatus.FAILED

    done_t1 = transition_task(transition_task(t1, TaskStatus.RUNNING), TaskStatus.COMPLETED)
    done_t2 = transition_task(transition_task(t2, TaskStatus.RUNNING), TaskStatus.COMPLETED)
    completed = base.model_copy(
        update={"tasks": {t1.task_id: done_t1, t2.task_id: done_t2}}
    )
    assert compute_run_status(completed) == RunStatus.COMPLETED

    aborted = running.model_copy(update={"kill_switch_halted": True})
    assert compute_run_status(aborted) == RunStatus.ABORTED


def test_database_wal_foreign_keys_and_tables(tmp_path: Path) -> None:
    db_file = tmp_path / "orch.db"
    db = Database(db_file)
    db.migrate()

    with db.connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        kill_row = conn.execute(
            "SELECT value_json FROM system_controls WHERE key='kill_switch';"
        ).fetchone()

    assert mode.lower() == "wal"
    assert fk == 1
    expected_tables = {
        "runs",
        "run_checkpoints",
        "task_nodes",
        "episodic_runs",
        "long_term_memories",
        "lead_registry",
        "human_gates",
        "human_decisions",
        "tool_executions",
        "trace_events",
        "system_controls",
        "schema_migrations",
    }
    assert expected_tables.issubset(tables)
    assert kill_row is not None
