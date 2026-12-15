from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_orchestrator.cli import main as cli_main
from agent_orchestrator.db import Database
from agent_orchestrator.observability import MetricsAggregator, TraceLogger
from agent_orchestrator.supervisor import Supervisor
from agent_orchestrator.tools import set_kill_switch
from agent_orchestrator.types import (
    EventType,
    FaultSpec,
    GateReason,
    HumanAction,
    QualifiedLead,
    RunId,
    RunStatus,
    TaskId,
    TaskStatus,
)

DEFAULT_GOAL = "Find 20 qualified leads and draft outreach emails"


def _approve_irreversible_gate(sup: Supervisor, run_id: RunId) -> set[str]:
    gate = sup.hitl.inspect_gate(run_id)
    assert gate is not None
    sup.hitl.submit_decision(
        run_id,
        HumanAction.APPROVE,
        gate_id=gate.gate_id,
        payload_digest=gate.payload_digest,
    )
    done = sup.resume_run(run_id)
    assert done.status == RunStatus.COMPLETED
    receipts = done.tasks[TaskId("send_outreach")].output_payload["receipts"]
    assert len(receipts) == 20
    domains = {r["domain"] for r in receipts}
    assert len(domains) == 20
    return domains


def _assert_trace_and_metrics(
    db_path: Path, traces_dir: Path, run1_id: RunId, run2_id: RunId
) -> None:
    logger = TraceLogger(Database(db_path), traces_dir)
    jsonl_events = logger.read_trace(run1_id, source="jsonl")
    db_events = logger.read_trace(run1_id, source="db")
    assert len(jsonl_events) == len(db_events)
    event_types = {e.event_type for e in db_events}
    assert {
        EventType.SUPERVISOR_PLAN,
        EventType.MEMORY_RECALL,
        EventType.STATE_TRANSITION,
        EventType.AGENT_DECISION,
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT,
        EventType.HITL_PAUSED,
        EventType.HITL_RESUMED,
        EventType.MEMORY_WRITE,
        EventType.RUN_FINISHED,
    }.issubset(event_types)

    agent_decisions = [e for e in db_events if e.event_type == EventType.AGENT_DECISION]
    assert any(
        "tokens_in" in e.details and "cost_usd" in e.details and "latency_ms" in e.details
        for e in agent_decisions
    )
    run2_recall = logger.read_trace(run2_id, event_type=EventType.MEMORY_RECALL)[0]
    assert len(run2_recall.details["lead_memory_hits"]) >= 1
    assert len(run2_recall.details["semantic_hits"]) >= 1

    metrics = MetricsAggregator(Database(db_path)).summarize()
    assert metrics.total_runs == 2
    assert metrics.total_tasks == 12
    assert metrics.completed_tasks == 12
    assert metrics.task_success_rate == 1.0
    assert metrics.human_escalations == 2
    assert metrics.total_cost_usd > 0.0
    assert metrics.avg_latency_ms > 0.0
    assert metrics.p95_latency_ms >= metrics.avg_latency_ms


def test_e2e_two_runs_memory_recall_hitl_and_idempotent_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "orch.db"
    traces_dir = tmp_path / "traces"

    sup1 = Supervisor(db_path, traces_dir)
    run1_paused = sup1.start_run(DEFAULT_GOAL)
    assert run1_paused.status == RunStatus.AWAITING_HUMAN
    assert run1_paused.active_gate is not None
    assert run1_paused.active_gate.reason == GateReason.IRREVERSIBLE_ACTION
    assert len(run1_paused.active_gate.proposed_action["drafts"]) == 20
    assert run1_paused.tasks[TaskId("send_outreach")].status == TaskStatus.AWAITING_HUMAN

    with Database(db_path).connect() as conn:
        pre_approval_sends = conn.execute(
            "SELECT COUNT(*) FROM tool_executions WHERE run_id = ? AND tool_name = 'send_email';",
            (run1_paused.run_id,),
        ).fetchone()[0]
    assert pre_approval_sends == 0

    run1_domains = _approve_irreversible_gate(sup1, run1_paused.run_id)

    sup1.resume_run(run1_paused.run_id)
    with Database(db_path).connect() as conn:
        post_sends = conn.execute(
            "SELECT COUNT(*) FROM tool_executions WHERE run_id = ? AND tool_name = 'send_email';",
            (run1_paused.run_id,),
        ).fetchone()[0]
    assert post_sends == 20

    sup2 = Supervisor(db_path, traces_dir)
    run2_paused = sup2.start_run(DEFAULT_GOAL)
    assert run2_paused.status == RunStatus.AWAITING_HUMAN
    assert set(run2_paused.recalled_domains) == run1_domains
    assert len(run2_paused.recalled_insights) >= 1

    run2_domains = _approve_irreversible_gate(sup2, run2_paused.run_id)
    assert run1_domains.isdisjoint(run2_domains)

    run2_done = sup2.resume_run(run2_paused.run_id)
    drafts_2 = run2_done.tasks[TaskId("draft_emails")].output_payload["drafts"]
    assert any("Insights applied: 1" in d["personalization_notes"] for d in drafts_2)

    _assert_trace_and_metrics(db_path, traces_dir, run1_paused.run_id, run2_paused.run_id)


def test_hitl_reject_blocks_external_send(tmp_path: Path) -> None:
    db_path = tmp_path / "reject.db"
    traces_dir = tmp_path / "traces"
    sup = Supervisor(db_path, traces_dir)

    paused = sup.start_run(DEFAULT_GOAL)
    assert paused.status == RunStatus.AWAITING_HUMAN

    rejected_state, decision = sup.hitl.submit_decision(
        paused.run_id,
        HumanAction.REJECT,
        note="Hold outreach for Q2 messaging",
    )
    assert decision.action == HumanAction.REJECT
    assert rejected_state.status == RunStatus.FAILED
    assert rejected_state.tasks[TaskId("send_outreach")].status == TaskStatus.FAILED

    with Database(db_path).connect() as conn:
        sent = conn.execute(
            "SELECT COUNT(*) FROM tool_executions WHERE tool_name = 'send_email';"
        ).fetchone()[0]
    assert sent == 0


def test_fault_injection_auto_recovers_within_retry_budget(tmp_path: Path) -> None:
    db_path = tmp_path / "auto_retry.db"
    traces_dir = tmp_path / "traces"
    sup = Supervisor(
        db_path,
        traces_dir,
        fault_specs=[FaultSpec.parse("research_batch_1:2")],
        max_retries=2,
    )
    state_auto = sup.start_run(DEFAULT_GOAL)
    assert state_auto.status == RunStatus.AWAITING_HUMAN
    t_res1 = state_auto.tasks[TaskId("research_batch_1")]
    assert t_res1.status == TaskStatus.COMPLETED
    assert t_res1.retries_used == 2
    assert t_res1.attempt == 3

    retry_events = TraceLogger(Database(db_path), traces_dir).read_trace(
        state_auto.run_id, event_type=EventType.RETRY_SCHEDULED
    )
    assert len(retry_events) == 2
    assert all("latency_ms" in ev.details for ev in retry_events)


def test_fault_injection_exhausts_retries_and_recovers_via_retry_override(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "exhausted.db"
    traces_dir = tmp_path / "traces"
    sup = Supervisor(
        db_path,
        traces_dir,
        fault_specs=[FaultSpec.parse("enrich_batch_1:3")],
        max_retries=2,
    )
    paused = sup.start_run(DEFAULT_GOAL)
    assert paused.status == RunStatus.AWAITING_HUMAN
    assert paused.active_gate is not None
    assert paused.active_gate.reason == GateReason.RETRY_EXHAUSTED
    assert paused.tasks[TaskId("enrich_batch_1")].attempt == 3

    sup.hitl.submit_decision(
        paused.run_id,
        HumanAction.GRANT_RETRY_OVERRIDE,
        override_extra_retries=1,
    )
    resumed = sup.resume_run(paused.run_id)
    assert resumed.status == RunStatus.AWAITING_HUMAN
    assert resumed.active_gate is not None
    assert resumed.active_gate.reason == GateReason.IRREVERSIBLE_ACTION
    assert resumed.tasks[TaskId("enrich_batch_1")].status == TaskStatus.COMPLETED
    assert resumed.tasks[TaskId("enrich_batch_1")].attempt == 4


def test_retry_exhausted_recovers_via_manual_result(tmp_path: Path) -> None:
    db_path = tmp_path / "manual.db"
    traces_dir = tmp_path / "traces"
    sup = Supervisor(
        db_path,
        traces_dir,
        fault_specs=[FaultSpec.parse("research_batch_2:5")],
        max_retries=2,
    )
    paused = sup.start_run(DEFAULT_GOAL)
    assert paused.status == RunStatus.AWAITING_HUMAN
    assert paused.active_gate is not None
    assert paused.active_gate.reason == GateReason.RETRY_EXHAUSTED

    manual_leads, _ = sup.provider.search_companies("fintech", partition="B", limit=10)
    assert len(manual_leads) == 10
    sup.hitl.submit_decision(
        paused.run_id,
        HumanAction.PROVIDE_MANUAL_RESULT,
        manual_result={
            "leads": [
                QualifiedLead.model_validate(item).model_dump(mode="json")
                for item in manual_leads
            ]
        },
    )
    resumed = sup.resume_run(paused.run_id)
    assert resumed.status == RunStatus.AWAITING_HUMAN
    assert resumed.active_gate is not None
    assert resumed.active_gate.reason == GateReason.IRREVERSIBLE_ACTION


def test_retry_exhausted_aborts_cleanly_on_human_decision(tmp_path: Path) -> None:
    db_path = tmp_path / "abort.db"
    traces_dir = tmp_path / "traces"
    sup = Supervisor(
        db_path,
        traces_dir,
        fault_specs=[FaultSpec.parse("enrich_batch_2:5")],
        max_retries=2,
    )
    paused = sup.start_run(DEFAULT_GOAL)
    assert paused.status == RunStatus.AWAITING_HUMAN
    assert paused.active_gate is not None
    assert paused.active_gate.reason == GateReason.RETRY_EXHAUSTED

    aborted, _ = sup.hitl.submit_decision(paused.run_id, HumanAction.ABORT)
    assert aborted.status == RunStatus.ABORTED


def test_persistent_kill_switch_halts_start_and_resume(tmp_path: Path) -> None:
    db_path = tmp_path / "ks.db"
    traces_dir = tmp_path / "traces"

    sup = Supervisor(db_path, traces_dir)
    paused = sup.start_run(DEFAULT_GOAL)
    assert paused.status == RunStatus.AWAITING_HUMAN

    gate = sup.hitl.inspect_gate(paused.run_id)
    assert gate is not None
    sup.hitl.submit_decision(paused.run_id, HumanAction.APPROVE, gate_id=gate.gate_id)

    db = Database(db_path)
    set_kill_switch(db, True, reason="Operator halted outreach")

    halted_resume = Supervisor(db_path, traces_dir).resume_run(paused.run_id)
    assert halted_resume.status == RunStatus.ABORTED
    assert halted_resume.kill_switch_halted is True

    halted_new = Supervisor(db_path, traces_dir).start_run(DEFAULT_GOAL)
    assert halted_new.status == RunStatus.ABORTED
    assert halted_new.kill_switch_halted is True

    with db.connect() as conn:
        sent_count = conn.execute(
            "SELECT COUNT(*) FROM tool_executions WHERE tool_name = 'send_email';"
        ).fetchone()[0]
    assert sent_count == 0


def test_cli_workflow_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli.db"
    traces_dir = tmp_path / "traces"
    common = ["--db", str(db_path), "--traces-dir", str(traces_dir), "--json"]

    assert cli_main(["run", "--goal", DEFAULT_GOAL, *common]) == 0
    run_out = json.loads(capsys.readouterr().out)
    run_id = RunId(run_out["run_id"])
    assert run_out["status"] == "awaiting_human"

    assert cli_main(["inspect-gate", run_id, *common]) == 0
    gate_out = json.loads(capsys.readouterr().out)
    digest = gate_out["payload_digest"]
    assert len(gate_out["proposed_action"]["drafts"]) == 20

    assert cli_main(["approve", run_id, "--digest", digest, "--resume", *common]) == 0
    approve_out = json.loads(capsys.readouterr().out)
    assert approve_out["run"]["status"] == "completed"

    assert cli_main(["status", run_id, *common]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["status"] == "completed"

    assert cli_main(["trace", run_id, "--source", "jsonl", *common]) == 0
    trace_out = json.loads(capsys.readouterr().out)
    assert len(trace_out) >= 20

    assert cli_main(["metrics", "--run-id", run_id, *common]) == 0
    metrics_out = json.loads(capsys.readouterr().out)
    assert metrics_out["task_success_rate"] == 1.0

    assert cli_main(["memory", "--query", "cloud infrastructure", *common]) == 0
    memory_out = json.loads(capsys.readouterr().out)
    assert len(memory_out["contacted_domains"]) == 20
    assert len(memory_out["lead_registry"]) == 20
    assert len(memory_out["semantic_hits"]) >= 1

    assert cli_main(["kill-switch", "on", "--reason", "Maintenance", *common]) == 0
    ks_out = json.loads(capsys.readouterr().out)
    assert ks_out["enabled"] is True

    assert cli_main(["run", "--goal", DEFAULT_GOAL, *common]) == 1
    aborted_out = json.loads(capsys.readouterr().out)
    assert aborted_out["status"] == "aborted"
