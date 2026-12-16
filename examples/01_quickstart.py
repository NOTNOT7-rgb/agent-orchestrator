"""Programmatic quickstart: start, pause at HITL gate, approve, and resume."""

from __future__ import annotations

import tempfile
from pathlib import Path

from agent_orchestrator.supervisor import Supervisor
from agent_orchestrator.types import HumanAction, RunStatus, TaskId


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="orch_ex1_") as tmp:
        root = Path(tmp)
        sup = Supervisor(root / "orch.db", root / "traces")

        state = sup.start_run("Find 20 qualified leads and draft outreach emails")
        print(f"Paused run {state.run_id}: status={state.status.value}")
        assert state.status == RunStatus.AWAITING_HUMAN
        assert state.active_gate is not None

        gate = sup.hitl.inspect_gate(state.run_id)
        assert gate is not None
        print(f"Gate {gate.gate_id} digest={gate.payload_digest[:16]}...")

        sup.hitl.submit_decision(
            state.run_id,
            HumanAction.APPROVE,
            gate_id=gate.gate_id,
            reviewer="quickstart-user",
            payload_digest=gate.payload_digest,
        )
        done = sup.resume_run(state.run_id)
        receipts = (done.tasks[TaskId("send_outreach")].output_payload or {}).get("receipts", [])
        print(f"Completed run {done.run_id}: status={done.status.value}, receipts={len(receipts)}")


if __name__ == "__main__":
    main()
