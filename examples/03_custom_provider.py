"""Implement a custom offline Provider subclass without any API key."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

from agent_orchestrator.providers import DeterministicOfflineProvider, ProviderUsage
from agent_orchestrator.supervisor import Supervisor
from agent_orchestrator.tools import build_default_registry
from agent_orchestrator.types import EmailDraft, EnrichedLead, HumanAction, TaskId


class ConciseOfflineProvider(DeterministicOfflineProvider):
    """Custom provider that shortens drafted email bodies deterministically."""

    model_name = "concise-offline-v1"

    def compose_email_draft(
        self,
        lead: EnrichedLead,
        recalled_insights: Sequence[str] = (),
    ) -> tuple[EmailDraft, ProviderUsage]:
        draft, usage = super().compose_email_draft(lead, recalled_insights=recalled_insights)
        short_body = f"Hi {lead.decision_maker_name.split()[0]}, quick note on {lead.personalization_hook}."
        return draft.model_copy(update={"body": short_body}), usage


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="orch_ex3_") as tmp:
        root = Path(tmp)
        sup = Supervisor(root / "ex3.db", root / "traces")
        sup.provider = ConciseOfflineProvider()
        sup.registry = build_default_registry(sup.provider)
        sup.executor.registry = sup.registry

        state = sup.start_run("Custom provider demo")
        gate = sup.hitl.inspect_gate(state.run_id)
        assert gate is not None
        sup.hitl.submit_decision(
            state.run_id, HumanAction.APPROVE, gate_id=gate.gate_id, payload_digest=gate.payload_digest
        )
        done = sup.resume_run(state.run_id)
        first_draft = (done.tasks[TaskId("draft_emails")].output_payload or {})["drafts"][0]
        print(f"Custom draft body: {first_draft['body']}")


if __name__ == "__main__":
    main()
