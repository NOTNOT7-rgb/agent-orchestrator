"""Demonstrate a TaskNode with requires_approval=True gated by GuardedToolExecutor."""

from __future__ import annotations

import tempfile
from pathlib import Path

from agent_orchestrator.db import Database
from agent_orchestrator.hitl import HITLGateManager
from agent_orchestrator.memory import ShortTermMemory
from agent_orchestrator.observability import TraceLogger
from agent_orchestrator.providers import DeterministicOfflineProvider
from agent_orchestrator.tools import ApprovalRequiredError, GuardedToolExecutor, build_default_registry
from agent_orchestrator.types import (
    AgentRole,
    DomainName,
    DraftId,
    EmailDraft,
    HumanAction,
    IdempotencyKey,
    LeadId,
    RunId,
    RunState,
    TaskId,
    TaskNode,
)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="orch_ex2_") as tmp:
        root = Path(tmp)
        db = Database(root / "ex2.db")
        stm, traces = ShortTermMemory(db), TraceLogger(db, root / "traces")
        hitl = HITLGateManager(db, stm, traces)
        executor = GuardedToolExecutor(db, build_default_registry(DeterministicOfflineProvider()), traces)

        task = TaskNode(
            task_id=TaskId("custom_send"),
            name="Send single approved email",
            role=AgentRole.DISPATCHER,
            requires_approval=True,
        )
        state = RunState(run_id=RunId("run_custom_1"), goal="Custom gated task", tasks={task.task_id: task})
        stm.save_checkpoint(state)

        draft = EmailDraft(
            draft_id=DraftId("d1"),
            lead_id=LeadId("lead_001"),
            company_name="AetherScale Systems",
            domain=DomainName("aetherscale.io"),
            recipient_name="Maya Chen",
            recipient_title="VP of Infrastructure",
            recipient_email="maya.chen@aetherscale.io",
            subject="Reliability check-in",
            body="Hi Maya, quick note on multi-region failover.",
        )
        draft_dict = draft.model_dump(mode="json")

        try:
            executor.execute(
                run_id=state.run_id,
                task_id=task.task_id,
                agent_role=AgentRole.DISPATCHER,
                tool_name="send_email",
                args={"draft": draft_dict},
            )
        except ApprovalRequiredError as exc:
            print(f"Blocked before approval: {exc}")

        state, gate = hitl.open_irreversible_gate(
            state, task.task_id, {"drafts": [draft_dict]}, summary="Approve 1 email"
        )
        hitl.submit_decision(state.run_id, HumanAction.APPROVE, gate_id=gate.gate_id, payload_digest=gate.payload_digest)
        res = executor.execute(
            run_id=state.run_id,
            task_id=task.task_id,
            agent_role=AgentRole.DISPATCHER,
            tool_name="send_email",
            args={"draft": draft_dict},
            idempotency_key=IdempotencyKey("ex2:d1"),
        )
        print(f"Sent after approval: receipt={res.output['receipt']['provider_message_id']}")


if __name__ == "__main__":
    main()
