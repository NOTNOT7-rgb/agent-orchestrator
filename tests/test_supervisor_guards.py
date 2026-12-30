from __future__ import annotations

import time
from pathlib import Path

import pytest

from agent_orchestrator.agents import AGENT_REGISTRY, AgentContext, AgentResult
from agent_orchestrator.observability import MetricsAggregator, TraceLogger
from agent_orchestrator.providers import (
    OFFLINE_CATALOG,
    CampaignLeadSource,
    ProviderError,
)
from agent_orchestrator.supervisor import RETRY_BACKOFF_SECONDS, Supervisor
from agent_orchestrator.types import (
    AgentRole,
    EventType,
    GateReason,
    QualifiedLead,
    RunId,
    RunStatus,
    TaskId,
    TaskStatus,
)


def test_empty_lead_guard_halts_when_catalog_exhausted(tmp_path: Path) -> None:
    db_path = tmp_path / "exhausted_catalog.db"
    traces_dir = tmp_path / "traces"
    sup = Supervisor(db_path, traces_dir)

    for rec in OFFLINE_CATALOG.values():
        sup.long_term.upsert_lead(
            QualifiedLead(
                lead_id=rec.lead_id,
                company_name=rec.company_name,
                domain=rec.domain,
                industry=rec.industry,
                employee_count=rec.employee_count,
                headquarters=rec.headquarters,
                funding_stage=rec.funding_stage,
                fit_score=rec.fit_score,
                qualification_reason="Previously contacted",
                signals=rec.signals,
                source_url=rec.source_url,
            ),
            status="contacted",
            run_id=RunId("run_prior_seed"),
            increment_contact=True,
        )

    state = sup.start_run("Find 20 qualified leads and draft outreach emails")
    assert state.status == RunStatus.FAILED
    assert state.error_message is not None
    assert "0 leads" in state.error_message
    assert str(len(OFFLINE_CATALOG)) in state.error_message
    assert state.completed_at is not None

    assert state.tasks[TaskId("research_batch_1")].status == TaskStatus.COMPLETED
    assert state.tasks[TaskId("research_batch_2")].status == TaskStatus.COMPLETED
    assert state.tasks[TaskId("enrich_batch_1")].status == TaskStatus.PENDING
    assert state.tasks[TaskId("enrich_batch_2")].status == TaskStatus.PENDING
    assert state.tasks[TaskId("draft_emails")].status == TaskStatus.PENDING
    assert state.tasks[TaskId("send_outreach")].status == TaskStatus.PENDING
    assert sup.hitl.inspect_gate(state.run_id) is None

    resumed = sup.resume_run(state.run_id)
    assert resumed.status == RunStatus.FAILED

    metrics = MetricsAggregator(sup.db).summarize(state.run_id)
    assert metrics.completed_tasks == 2
    assert metrics.total_tasks == 6
    assert metrics.task_success_rate < 1.0

    decisions = TraceLogger(sup.db, traces_dir).read_trace(
        state.run_id, event_type=EventType.AGENT_DECISION
    )
    assert any(
        d.details.get("stage") == "lead_merge_dedupe"
        and d.details.get("merged_unique_leads") == 0
        and d.details.get("halted") is True
        for d in decisions
    )
    finished = TraceLogger(sup.db, traces_dir).read_trace(
        state.run_id, event_type=EventType.RUN_FINISHED
    )
    assert len(finished) == 1
    assert finished[0].details["status"] == RunStatus.FAILED.value


def test_empty_lead_guard_halts_on_empty_lead_source(tmp_path: Path) -> None:
    sup = Supervisor(
        tmp_path / "empty_source.db",
        tmp_path / "traces",
        lead_source=CampaignLeadSource([]),
        exclude_recalled_domains=False,
    )
    state = sup.start_run("Outreach with zero leads")
    assert state.status == RunStatus.FAILED
    assert state.error_message is not None
    assert "0 leads" in state.error_message
    assert state.tasks[TaskId("draft_emails")].status == TaskStatus.PENDING
    assert state.tasks[TaskId("send_outreach")].status == TaskStatus.PENDING
    assert sup.hitl.inspect_gate(state.run_id) is None


def test_empty_lead_guard_halts_when_enrichment_yields_zero(tmp_path: Path) -> None:
    sup = Supervisor(tmp_path / "empty_enrich.db", tmp_path / "traces")
    state = sup._build_initial_state(
        run_id=RunId("run_empty_enr"),
        goal="Test empty enrichment yield",
        max_steps_per_run=50,
        max_retries=2,
        recalled_domains=[],
        recalled_insights=[],
    )
    tasks = dict(state.tasks)
    for tid in ("research_batch_1", "research_batch_2", "enrich_batch_1", "enrich_batch_2"):
        t = tasks[TaskId(tid)]
        tasks[TaskId(tid)] = t.model_copy(
            update={
                "status": TaskStatus.COMPLETED,
                "output_payload": {"leads": []} if "research" in tid else {"enriched_leads": []},
            }
        )
    seeded = state.model_copy(update={"tasks": tasks})
    sup.short_term.save_checkpoint(seeded)

    halted = sup._prepare_downstream_batches(seeded)
    assert halted.status == RunStatus.FAILED
    assert halted.error_message is not None
    assert "0 leads" in halted.error_message
    assert halted.tasks[TaskId("draft_emails")].status == TaskStatus.PENDING


def test_repeated_identical_failure_short_circuits_without_burning_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

    calls = 0
    orig_agent = AGENT_REGISTRY[AgentRole.RESEARCH]

    class _IdenticalFailAgent:
        role = AgentRole.RESEARCH

        def run(self, context: AgentContext) -> AgentResult:
            nonlocal calls
            calls += 1
            raise ProviderError("Upstream schema mismatch", retryable=True, status_code=500)

    monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, _IdenticalFailAgent())
    try:
        sup = Supervisor(tmp_path / "short_circuit.db", tmp_path / "traces", max_retries=5)
        state = sup.start_run("Test identical failure short-circuit")
    finally:
        monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, orig_agent)

    t_res1 = state.tasks[TaskId("research_batch_1")]
    assert state.status == RunStatus.AWAITING_HUMAN
    assert state.active_gate is not None
    assert state.active_gate.reason == GateReason.RETRY_EXHAUSTED
    assert state.active_gate.last_error is not None
    assert "Short-circuited after repeated identical failure (ProviderError)" in (
        state.active_gate.last_error
    )
    assert calls == 2
    assert t_res1.attempt == 2
    assert t_res1.retries_used == 1
    assert sleeps == [RETRY_BACKOFF_SECONDS[0]]

    decisions = TraceLogger(sup.db, tmp_path / "traces").read_trace(
        state.run_id, event_type=EventType.AGENT_DECISION
    )
    assert any(
        d.details.get("stage") == "retry_short_circuit"
        and d.details.get("error_type") == "ProviderError"
        for d in decisions
    )


def test_different_exception_type_or_message_does_not_short_circuit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    calls = 0
    orig_agent = AGENT_REGISTRY[AgentRole.RESEARCH]

    class _VaryingFailAgent:
        role = AgentRole.RESEARCH

        def run(self, context: AgentContext) -> AgentResult:
            nonlocal calls
            if context.task_id == TaskId("research_batch_1"):
                calls += 1
                if calls == 1:
                    raise RuntimeError("transient glitch")
                if calls == 2:
                    raise ValueError("transient glitch")  # same str, different type
                if calls == 3:
                    raise ValueError("another glitch")  # same type, different str
            return orig_agent.run(context)

    monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, _VaryingFailAgent())
    try:
        sup = Supervisor(tmp_path / "varying.db", tmp_path / "traces", max_retries=3)
        state = sup.start_run("Test varying failures recover")
    finally:
        monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, orig_agent)

    t_res1 = state.tasks[TaskId("research_batch_1")]
    assert t_res1.status == TaskStatus.COMPLETED
    assert t_res1.retries_used == 3
    assert t_res1.attempt == 4
    assert calls == 4
    assert state.status == RunStatus.AWAITING_HUMAN
    assert state.active_gate is not None
    assert state.active_gate.reason == GateReason.IRREVERSIBLE_ACTION


def test_input_change_between_retries_prevents_short_circuit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    orig_agent = AGENT_REGISTRY[AgentRole.RESEARCH]

    class _AlwaysBoomAgent:
        role = AgentRole.RESEARCH

        def run(self, context: AgentContext) -> AgentResult:
            raise RuntimeError("identical boom")

    monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, _AlwaysBoomAgent())
    try:
        sup = Supervisor(tmp_path / "input_change.db", tmp_path / "traces", max_retries=4)
        state = sup._build_initial_state(
            run_id=RunId("run_input_chg"),
            goal="Input change test",
            max_steps_per_run=50,
            max_retries=4,
            recalled_domains=[],
            recalled_insights=[],
        )
        sup.short_term.save_checkpoint(state)
        tid = TaskId("research_batch_1")

        # Attempt 1 fails with query A -> retries_used=1
        s1 = sup._run_single_task(state, tid)
        assert s1.tasks[tid].status == TaskStatus.RETRYING
        assert s1.tasks[tid].retries_used == 1

        # Mutate input_payload before attempt 2 -> should NOT short-circuit
        tasks_mod = dict(s1.tasks)
        tasks_mod[tid] = tasks_mod[tid].model_copy(
            update={"input_payload": {**tasks_mod[tid].input_payload, "query": "changed query"}}
        )
        s1_changed = s1.model_copy(update={"tasks": tasks_mod})
        s2 = sup._run_single_task(s1_changed, tid)
        assert s2.tasks[tid].status == TaskStatus.RETRYING
        assert s2.tasks[tid].retries_used == 2

        # Attempt 3 with unchanged query -> now identical twice in a row -> short-circuits
        s3 = sup._run_single_task(s2, tid)
        assert s3.status == RunStatus.AWAITING_HUMAN
        assert s3.tasks[tid].status == TaskStatus.AWAITING_HUMAN
        assert s3.tasks[tid].retries_used == 2
        assert s3.active_gate is not None
        assert s3.active_gate.reason == GateReason.RETRY_EXHAUSTED
    finally:
        monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, orig_agent)


def test_repeated_identical_failure_persists_across_supervisor_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    orig_agent = AGENT_REGISTRY[AgentRole.RESEARCH]

    class _AlwaysBoomAgent:
        role = AgentRole.RESEARCH

        def run(self, context: AgentContext) -> AgentResult:
            raise RuntimeError("persistent error")

    monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, _AlwaysBoomAgent())
    try:
        db_path = tmp_path / "restart.db"
        traces_dir = tmp_path / "traces"
        sup1 = Supervisor(db_path, traces_dir, max_retries=5)
        state = sup1._build_initial_state(
            run_id=RunId("run_restart_1"),
            goal="Restart test",
            max_steps_per_run=50,
            max_retries=5,
            recalled_domains=[],
            recalled_insights=[],
        )
        sup1.short_term.save_checkpoint(state)
        tid = TaskId("research_batch_1")

        s1 = sup1._run_single_task(state, tid)
        assert s1.tasks[tid].status == TaskStatus.RETRYING
        assert s1.tasks[tid].retries_used == 1

        # Fresh Supervisor instance simulates process restart before retry attempt 2
        sup2 = Supervisor(db_path, traces_dir, max_retries=5)
        s2 = sup2.resume_run(state.run_id)
        assert s2.status == RunStatus.AWAITING_HUMAN
        assert s2.tasks[tid].status == TaskStatus.AWAITING_HUMAN
        assert s2.tasks[tid].retries_used == 1
        assert s2.tasks[tid].attempt == 2
        assert s2.active_gate is not None
        assert s2.active_gate.reason == GateReason.RETRY_EXHAUSTED
    finally:
        monkeypatch.setitem(AGENT_REGISTRY, AgentRole.RESEARCH, orig_agent)
