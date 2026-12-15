from __future__ import annotations

from datetime import datetime
from typing import Any

from agent_orchestrator.types import (
    GateId,
    GateReason,
    RunState,
    RunStatus,
    TaskNode,
    TaskStatus,
    utc_now,
)


class InvalidTransitionError(ValueError):
    """Raised when a task state transition or invariant check fails."""


ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.PENDING: frozenset({TaskStatus.RUNNING, TaskStatus.AWAITING_HUMAN}),
    TaskStatus.RUNNING: frozenset(
        {
            TaskStatus.COMPLETED,
            TaskStatus.RETRYING,
            TaskStatus.AWAITING_HUMAN,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.RETRYING: frozenset(
        {
            TaskStatus.RUNNING,
            TaskStatus.AWAITING_HUMAN,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.AWAITING_HUMAN: frozenset(
        {
            TaskStatus.PENDING,
            TaskStatus.RETRYING,
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
        }
    ),
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.FAILED: frozenset(),
}


def transition_task(
    task: TaskNode,
    to_status: TaskStatus,
    *,
    gate_reason: GateReason | None = None,
    gate_id: GateId | None = None,
    last_error: str | None = None,
    output_payload: dict[str, Any] | None = None,
    max_retries_override: int | None = None,
    now: datetime | None = None,
) -> TaskNode:
    """Return a validated TaskNode transitioned to `to_status` or raise InvalidTransitionError."""
    allowed = ALLOWED_TRANSITIONS[task.status]
    if to_status not in allowed:
        raise InvalidTransitionError(
            f"Illegal task transition for {task.task_id}: {task.status.value} -> {to_status.value}"
        )

    timestamp = now or utc_now()
    updates: dict[str, Any] = {
        "status": to_status,
        "updated_at": timestamp,
    }

    if max_retries_override is not None:
        if max_retries_override < task.retries_used:
            raise InvalidTransitionError(
                f"max_retries_override ({max_retries_override}) cannot be less than "
                f"retries_used ({task.retries_used})"
            )
        updates["max_retries"] = max_retries_override

    effective_max_retries = updates.get("max_retries", task.max_retries)

    if to_status == TaskStatus.AWAITING_HUMAN:
        if gate_reason is None:
            raise InvalidTransitionError(
                f"Transitioning {task.task_id} to awaiting_human requires gate_reason"
            )
        updates["gate_reason"] = gate_reason
        updates["gate_id"] = gate_id
        if last_error is not None:
            updates["last_error"] = last_error
    elif to_status == TaskStatus.RUNNING:
        if task.status in {TaskStatus.PENDING, TaskStatus.RETRYING}:
            updates["attempt"] = task.attempt + 1
        updates["started_at"] = task.started_at or timestamp
        updates["gate_reason"] = None
        updates["gate_id"] = None
    elif to_status == TaskStatus.RETRYING:
        next_retries = task.retries_used + 1
        if next_retries > effective_max_retries:
            raise InvalidTransitionError(
                f"Cannot schedule retry for {task.task_id}: "
                f"retries_used={next_retries} exceeds max_retries={effective_max_retries}"
            )
        updates["retries_used"] = next_retries
        updates["gate_reason"] = None
        updates["gate_id"] = None
        if last_error is not None:
            updates["last_error"] = last_error
    elif to_status == TaskStatus.PENDING:
        updates["gate_reason"] = None
        updates["gate_id"] = None
    elif to_status == TaskStatus.COMPLETED:
        updates["completed_at"] = timestamp
        updates["gate_reason"] = None
        updates["gate_id"] = None
        updates["last_error"] = None
        if output_payload is not None:
            updates["output_payload"] = output_payload
    elif to_status == TaskStatus.FAILED:
        updates["completed_at"] = timestamp
        updates["gate_reason"] = None
        updates["gate_id"] = None
        if last_error is not None:
            updates["last_error"] = last_error

    merged = task.model_dump()
    merged.update(updates)
    return TaskNode.model_validate(merged)


def compute_run_status(state: RunState) -> RunStatus:
    """Derive RunStatus purely from RunState flags and task statuses."""
    if state.kill_switch_halted or state.status == RunStatus.ABORTED:
        return RunStatus.ABORTED

    tasks = list(state.tasks.values())
    if not tasks:
        return state.status

    statuses = {task.status for task in tasks}
    if TaskStatus.AWAITING_HUMAN in statuses:
        return RunStatus.AWAITING_HUMAN
    if TaskStatus.FAILED in statuses:
        return RunStatus.FAILED
    if statuses == {TaskStatus.COMPLETED}:
        return RunStatus.COMPLETED
    if (
        TaskStatus.RUNNING in statuses
        or TaskStatus.RETRYING in statuses
        or TaskStatus.COMPLETED in statuses
        or state.steps_taken > 0
        or state.status != RunStatus.CREATED
    ):
        return RunStatus.RUNNING
    return RunStatus.CREATED
