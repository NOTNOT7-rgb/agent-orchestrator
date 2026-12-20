from __future__ import annotations

import json
from typing import Any

from agent_orchestrator.db import Database
from agent_orchestrator.memory import ShortTermMemory
from agent_orchestrator.observability import TraceLogger
from agent_orchestrator.state_machine import compute_run_status, transition_task
from agent_orchestrator.types import (
    EventType,
    GateId,
    GateReason,
    HumanAction,
    HumanDecision,
    HumanGate,
    RunId,
    RunState,
    RunStatus,
    TaskId,
    TaskStatus,
    compute_payload_digest,
    new_decision_id,
    new_gate_id,
    utc_now,
)


class HITLGateError(ValueError):
    """Raised when a human gate lookup or decision violates HITL invariants."""


ALLOWED_ACTIONS_BY_REASON: dict[GateReason, list[HumanAction]] = {
    GateReason.IRREVERSIBLE_ACTION: [
        HumanAction.APPROVE,
        HumanAction.REJECT,
        HumanAction.ABORT,
    ],
    GateReason.RETRY_EXHAUSTED: [
        HumanAction.GRANT_RETRY_OVERRIDE,
        HumanAction.PROVIDE_MANUAL_RESULT,
        HumanAction.ABORT,
    ],
}


class HITLGateManager:
    """Manages human-in-the-loop pause gates and persisted human decisions."""

    def __init__(
        self,
        db: Database,
        short_term: ShortTermMemory,
        trace_logger: TraceLogger,
    ) -> None:
        self.db = db
        self.short_term = short_term
        self.trace_logger = trace_logger

    def open_irreversible_gate(
        self,
        state: RunState,
        task_id: TaskId,
        proposed_action: dict[str, Any],
        *,
        summary: str,
    ) -> tuple[RunState, HumanGate]:
        """Pause a task before an irreversible external action and persist the gate."""
        gate = HumanGate(
            gate_id=new_gate_id(),
            run_id=state.run_id,
            task_id=task_id,
            reason=GateReason.IRREVERSIBLE_ACTION,
            status="open",
            summary=summary,
            payload_digest=compute_payload_digest(proposed_action),
            proposed_action=proposed_action,
            allowed_actions=ALLOWED_ACTIONS_BY_REASON[GateReason.IRREVERSIBLE_ACTION],
            failed_attempts=state.tasks[task_id].attempt,
            last_error=state.tasks[task_id].last_error,
        )
        return self._persist_gate(state, task_id, gate)

    def refresh_irreversible_gate(
        self,
        state: RunState,
        task_id: TaskId,
        proposed_action: dict[str, Any],
        *,
        summary: str,
    ) -> tuple[RunState, HumanGate, bool]:
        """Supersede stale gates after draft edits or selection and enforce re-approval."""
        task = state.tasks[task_id]
        was_approved = task.status == TaskStatus.PENDING and self._has_any_resolved_approval(
            state.run_id, task_id
        )
        new_digest = compute_payload_digest(proposed_action)
        now = utc_now()

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE human_gates
                SET status = 'superseded', resolved_at = COALESCE(resolved_at, ?)
                WHERE run_id = ? AND task_id = ? AND status IN ('open', 'resolved');
                """,
                (now.isoformat(), state.run_id, task_id),
            )

        current_state = state
        if task.status == TaskStatus.AWAITING_HUMAN:
            reset_task = transition_task(task, TaskStatus.PENDING, now=now)
            tasks = dict(state.tasks)
            tasks[task_id] = reset_task
            draft_state = state.model_copy(
                update={"tasks": tasks, "active_gate": None, "updated_at": now}
            )
            current_state = draft_state.model_copy(
                update={"status": compute_run_status(draft_state)}
            )
            self.short_term.save_checkpoint(current_state)

        next_state, new_gate = self.open_irreversible_gate(
            current_state,
            task_id,
            proposed_action,
            summary=summary,
        )
        invalidated = was_approved and not self.has_valid_approval(
            state.run_id, task_id, new_digest
        )
        return next_state, new_gate, invalidated

    def _has_any_resolved_approval(self, run_id: RunId, task_id: TaskId) -> bool:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM human_decisions d
                JOIN human_gates g ON g.gate_id = d.gate_id
                WHERE d.run_id = ? AND d.task_id = ? AND d.action = ? AND g.status = 'resolved'
                LIMIT 1;
                """,
                (run_id, task_id, HumanAction.APPROVE.value),
            ).fetchone()
        return row is not None

    def open_retry_exhausted_gate(
        self,
        state: RunState,
        task_id: TaskId,
        *,
        last_error: str,
    ) -> tuple[RunState, HumanGate]:
        """Pause a task after exhausting retries and persist the escalation gate."""
        task = state.tasks[task_id]
        proposed_action = {
            "task_id": task_id,
            "failed_attempts": task.attempt,
            "retries_used": task.retries_used,
            "max_retries": task.max_retries,
            "last_error": last_error,
        }
        gate = HumanGate(
            gate_id=new_gate_id(),
            run_id=state.run_id,
            task_id=task_id,
            reason=GateReason.RETRY_EXHAUSTED,
            status="open",
            summary=(
                f"Task {task_id} exhausted retries ({task.retries_used}/{task.max_retries}): "
                f"{last_error}"
            ),
            payload_digest=compute_payload_digest(proposed_action),
            proposed_action=proposed_action,
            allowed_actions=ALLOWED_ACTIONS_BY_REASON[GateReason.RETRY_EXHAUSTED],
            failed_attempts=task.attempt,
            last_error=last_error,
        )
        return self._persist_gate(state, task_id, gate)

    def _persist_gate(
        self,
        state: RunState,
        task_id: TaskId,
        gate: HumanGate,
    ) -> tuple[RunState, HumanGate]:
        prev_task = state.tasks[task_id]
        now = utc_now()
        next_task = transition_task(
            prev_task,
            TaskStatus.AWAITING_HUMAN,
            gate_reason=gate.reason,
            gate_id=gate.gate_id,
            last_error=gate.last_error,
            now=now,
        )
        tasks = dict(state.tasks)
        tasks[task_id] = next_task
        draft_state = state.model_copy(
            update={
                "tasks": tasks,
                "active_gate": gate,
                "updated_at": now,
            }
        )
        next_state = draft_state.model_copy(update={"status": compute_run_status(draft_state)})
        self.short_term.save_checkpoint(next_state)

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO human_gates (
                    gate_id, run_id, task_id, reason, status, summary,
                    payload_digest, proposed_action_json, allowed_actions_json,
                    failed_attempts, last_error, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL);
                """,
                (
                    gate.gate_id,
                    gate.run_id,
                    gate.task_id,
                    gate.reason.value,
                    gate.status,
                    gate.summary,
                    gate.payload_digest,
                    json.dumps(gate.proposed_action, sort_keys=True),
                    json.dumps([a.value for a in gate.allowed_actions]),
                    gate.failed_attempts,
                    gate.last_error,
                    gate.created_at.isoformat(),
                ),
            )

        self.trace_logger.emit(
            run_id=state.run_id,
            task_id=task_id,
            agent_role=next_task.role,
            event_type=EventType.STATE_TRANSITION,
            details={
                "from_status": prev_task.status.value,
                "to_status": next_task.status.value,
                "gate_reason": gate.reason.value,
                "gate_id": gate.gate_id,
            },
        )
        self.trace_logger.emit(
            run_id=state.run_id,
            task_id=task_id,
            agent_role=next_task.role,
            event_type=EventType.HITL_PAUSED,
            details={
                "gate_id": gate.gate_id,
                "reason": gate.reason.value,
                "payload_digest": gate.payload_digest,
                "allowed_actions": [a.value for a in gate.allowed_actions],
                "summary": gate.summary,
            },
        )
        return next_state, gate

    def inspect_gate(self, run_id: RunId, gate_id: GateId | None = None) -> HumanGate | None:
        """Load the active open gate (or specified/latest gate) for a run."""
        with self.db.connect() as conn:
            if gate_id is not None:
                row = conn.execute(
                    "SELECT * FROM human_gates WHERE run_id = ? AND gate_id = ?;",
                    (run_id, gate_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM human_gates
                    WHERE run_id = ?
                    ORDER BY CASE WHEN status = 'open' THEN 0 ELSE 1 END, created_at DESC
                    LIMIT 1;
                    """,
                    (run_id,),
                ).fetchone()
        if row is None:
            return None
        return HumanGate(
            gate_id=row["gate_id"],
            run_id=row["run_id"],
            task_id=row["task_id"],
            reason=GateReason(row["reason"]),
            status=row["status"],
            summary=row["summary"],
            payload_digest=row["payload_digest"],
            proposed_action=json.loads(row["proposed_action_json"]),
            allowed_actions=[HumanAction(a) for a in json.loads(row["allowed_actions_json"])],
            failed_attempts=int(row["failed_attempts"]),
            last_error=row["last_error"],
            created_at=row["created_at"],
            resolved_at=row["resolved_at"],
        )

    def has_valid_approval(
        self,
        run_id: RunId,
        task_id: TaskId,
        payload_digest: str,
    ) -> bool:
        """Return True if an explicit approve decision exists matching `payload_digest`."""
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM human_decisions d
                JOIN human_gates g ON g.gate_id = d.gate_id
                WHERE d.run_id = ?
                  AND d.task_id = ?
                  AND d.action = ?
                  AND d.payload_digest = ?
                  AND g.payload_digest = ?
                  AND g.status = 'resolved'
                LIMIT 1;
                """,
                (run_id, task_id, HumanAction.APPROVE.value, payload_digest, payload_digest),
            ).fetchone()
        return row is not None

    def submit_decision(
        self,
        run_id: RunId,
        action: HumanAction,
        *,
        gate_id: GateId | None = None,
        reviewer: str = "operator",
        note: str = "",
        payload_digest: str | None = None,
        override_extra_retries: int = 1,
        manual_result: dict[str, Any] | None = None,
    ) -> tuple[RunState, HumanDecision]:
        """Validate and persist a human decision, updating gate and task state."""
        state = self.short_term.load_checkpoint(run_id)
        if state is None:
            raise HITLGateError(f"Unknown run_id: {run_id}")

        gate = self.inspect_gate(run_id, gate_id=gate_id)
        if gate is None or gate.status != "open":
            raise HITLGateError(f"No open HITL gate found for run {run_id}")
        if action not in gate.allowed_actions:
            allowed = ", ".join(a.value for a in gate.allowed_actions)
            raise HITLGateError(
                f"Action {action.value!r} is not allowed for {gate.reason.value} gate "
                f"(allowed: {allowed})"
            )

        task = state.tasks[gate.task_id]
        now = utc_now()
        effective_digest = gate.payload_digest
        extra_retries = 0

        if action == HumanAction.APPROVE:
            if payload_digest is not None and payload_digest != gate.payload_digest:
                raise HITLGateError(
                    f"Approval digest mismatch: expected {gate.payload_digest}, "
                    f"got {payload_digest}"
                )
            next_task = transition_task(task, TaskStatus.PENDING, now=now)
        elif action == HumanAction.REJECT:
            reason = note or "Rejected by human reviewer"
            next_task = transition_task(
                task,
                TaskStatus.FAILED,
                last_error=f"Rejected by {reviewer}: {reason}",
                now=now,
            )
        elif action == HumanAction.GRANT_RETRY_OVERRIDE:
            if override_extra_retries < 1:
                raise HITLGateError("override_extra_retries must be >= 1")
            extra_retries = override_extra_retries
            next_task = transition_task(
                task,
                TaskStatus.RETRYING,
                max_retries_override=task.max_retries + extra_retries,
                now=now,
            )
        elif action == HumanAction.PROVIDE_MANUAL_RESULT:
            if manual_result is None:
                raise HITLGateError("manual_result payload is required for provide_manual_result")
            effective_digest = compute_payload_digest(manual_result)
            next_task = transition_task(
                task,
                TaskStatus.COMPLETED,
                output_payload=manual_result,
                now=now,
            )
        elif action == HumanAction.ABORT:
            reason = note or "Aborted by human reviewer"
            next_task = transition_task(
                task,
                TaskStatus.FAILED,
                last_error=f"Aborted by {reviewer}: {reason}",
                now=now,
            )
        else:
            raise HITLGateError(f"Unsupported HumanAction: {action}")

        decision = HumanDecision(
            decision_id=new_decision_id(),
            gate_id=gate.gate_id,
            run_id=run_id,
            task_id=gate.task_id,
            action=action,
            reviewer=reviewer,
            note=note,
            payload_digest=effective_digest,
            override_extra_retries=extra_retries,
            manual_result=manual_result,
            decided_at=now,
        )

        tasks = dict(state.tasks)
        tasks[gate.task_id] = next_task
        is_abort = action == HumanAction.ABORT
        draft_state = state.model_copy(
            update={
                "tasks": tasks,
                "active_gate": None,
                "status": RunStatus.ABORTED if is_abort else state.status,
                "error_message": next_task.last_error
                if next_task.status == TaskStatus.FAILED
                else state.error_message,
                "updated_at": now,
            }
        )
        next_status = compute_run_status(draft_state)
        is_terminal = next_status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.ABORTED}
        next_state = draft_state.model_copy(
            update={
                "status": next_status,
                "completed_at": now if is_terminal else None,
            }
        )

        self.short_term.save_checkpoint(next_state)
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE human_gates
                SET status = 'resolved', resolved_at = ?
                WHERE gate_id = ?;
                """,
                (now.isoformat(), gate.gate_id),
            )
            conn.execute(
                """
                INSERT INTO human_decisions (
                    decision_id, gate_id, run_id, task_id, action, reviewer,
                    note, payload_digest, override_extra_retries, manual_result_json, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    decision.decision_id,
                    decision.gate_id,
                    decision.run_id,
                    decision.task_id,
                    decision.action.value,
                    decision.reviewer,
                    decision.note,
                    decision.payload_digest,
                    decision.override_extra_retries,
                    json.dumps(decision.manual_result, sort_keys=True)
                    if decision.manual_result is not None
                    else None,
                    decision.decided_at.isoformat(),
                ),
            )

        self.trace_logger.emit(
            run_id=run_id,
            task_id=gate.task_id,
            agent_role=next_task.role,
            event_type=EventType.HITL_RESUMED,
            details={
                "gate_id": gate.gate_id,
                "decision_id": decision.decision_id,
                "action": action.value,
                "reviewer": reviewer,
                "payload_digest": effective_digest,
            },
        )
        self.trace_logger.emit(
            run_id=run_id,
            task_id=gate.task_id,
            agent_role=next_task.role,
            event_type=EventType.STATE_TRANSITION,
            details={
                "from_status": task.status.value,
                "to_status": next_task.status.value,
                "human_action": action.value,
            },
        )
        if next_status in {RunStatus.FAILED, RunStatus.ABORTED}:
            self.trace_logger.emit(
                run_id=run_id,
                event_type=EventType.RUN_FINISHED,
                details={
                    "status": next_status.value,
                    "reason": next_state.error_message,
                },
            )

        return next_state, decision
