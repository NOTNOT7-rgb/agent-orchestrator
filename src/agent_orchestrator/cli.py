from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_orchestrator.db import Database
from agent_orchestrator.hitl import HITLGateError, HITLGateManager
from agent_orchestrator.memory import EpisodicMemory, LongTermMemory, ShortTermMemory
from agent_orchestrator.observability import MetricsAggregator, TraceLogger
from agent_orchestrator.supervisor import Supervisor
from agent_orchestrator.tools import get_kill_switch, set_kill_switch
from agent_orchestrator.types import (
    EventType,
    FaultSpec,
    GateId,
    HumanAction,
    RunId,
    RunStatus,
)


def _default_db_path() -> Path:
    env_val = os.environ.get("AGENT_ORCHESTRATOR_DB")
    if env_val:
        return Path(env_val)
    return Path(".agent_orchestrator") / "orchestrator.db"


def _default_traces_dir() -> Path:
    env_val = os.environ.get("AGENT_ORCHESTRATOR_TRACES_DIR")
    if env_val:
        return Path(env_val)
    return Path(".agent_orchestrator") / "traces"


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS, help="Path to SQLite database file.")
    common.add_argument(
        "--traces-dir",
        default=argparse.SUPPRESS,
        help="Directory for append-only JSONL traces.",
    )
    common.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit structured JSON output.",
    )

    parser = argparse.ArgumentParser(
        prog="agent-orchestrator",
        description="Guardrailed multi-agent orchestration CLI.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", parents=[common], help="Start a new orchestration run.")
    p_run.add_argument(
        "--goal",
        default="Find 20 qualified leads and draft outreach emails",
        help="Workflow goal prompt.",
    )
    p_run.add_argument(
        "--fault",
        action="append",
        default=[],
        help="Inject simulated specialist failures as '<task_id>:<fail_count>'.",
    )
    p_run.add_argument("--max-steps", type=int, default=200, help="Max tool calls per run.")
    p_run.add_argument("--max-retries", type=int, default=2, help="Max retries per task.")

    p_resume = sub.add_parser("resume", parents=[common], help="Resume a paused run.")
    p_resume.add_argument("run_id", help="RunId to resume.")
    p_resume.add_argument(
        "--fault",
        action="append",
        default=[],
        help="Optional fault specs active during resumed execution.",
    )

    p_inspect = sub.add_parser(
        "inspect-gate", parents=[common], help="Inspect an open or latest HITL gate."
    )
    p_inspect.add_argument("run_id", help="RunId owning the gate.")
    p_inspect.add_argument("--gate-id", default=None, help="Specific GateId to inspect.")

    p_approve = sub.add_parser(
        "approve", parents=[common], help="Approve an irreversible_action HITL gate."
    )
    p_approve.add_argument("run_id", help="RunId to approve.")
    p_approve.add_argument("--gate-id", default=None, help="GateId to approve.")
    p_approve.add_argument(
        "--digest",
        default=None,
        help="Expected SHA-256 payload_digest to verify against the gate.",
    )
    p_approve.add_argument("--reviewer", default="operator", help="Reviewer name.")
    p_approve.add_argument("--note", default="", help="Approval note.")
    p_approve.add_argument(
        "--resume",
        action="store_true",
        help="Immediately resume execution after persisting approval.",
    )

    p_reject = sub.add_parser(
        "reject", parents=[common], help="Reject an irreversible_action HITL gate."
    )
    p_reject.add_argument("run_id", help="RunId to reject.")
    p_reject.add_argument("--gate-id", default=None, help="GateId to reject.")
    p_reject.add_argument("--reviewer", default="operator", help="Reviewer name.")
    p_reject.add_argument("--note", default="Rejected by operator", help="Rejection note.")

    p_intervene = sub.add_parser(
        "intervene",
        parents=[common],
        help="Intervene on a retry_exhausted or active HITL gate.",
    )
    p_intervene.add_argument("run_id", help="RunId to intervene on.")
    p_intervene.add_argument(
        "--action",
        required=True,
        choices=[
            HumanAction.GRANT_RETRY_OVERRIDE.value,
            HumanAction.PROVIDE_MANUAL_RESULT.value,
            HumanAction.ABORT.value,
        ],
        help="Human intervention action.",
    )
    p_intervene.add_argument("--extra-retries", type=int, default=1, help="Extra retries to grant.")
    p_intervene.add_argument(
        "--manual-json",
        default=None,
        help="Manual result JSON string or @<path> to JSON file.",
    )
    p_intervene.add_argument("--gate-id", default=None, help="GateId to resolve.")
    p_intervene.add_argument("--reviewer", default="operator", help="Reviewer name.")
    p_intervene.add_argument("--note", default="", help="Intervention note.")
    p_intervene.add_argument(
        "--resume",
        action="store_true",
        help="Immediately resume execution after recording intervention.",
    )

    p_ks = sub.add_parser(
        "kill-switch", parents=[common], help="Inspect or toggle the persistent kill switch."
    )
    p_ks.add_argument("mode", choices=["on", "off", "status"], help="Kill switch action.")
    p_ks.add_argument("--reason", default="Manual operator kill switch", help="Reason message.")
    p_ks.add_argument("--run-id", default=None, help="Optional RunId to annotate in trace.")

    p_status = sub.add_parser("status", parents=[common], help="Show run status and tasks.")
    p_status.add_argument("run_id", nargs="?", default=None, help="RunId (lists all if omitted).")

    p_trace = sub.add_parser("trace", parents=[common], help="Inspect structured run trace.")
    p_trace.add_argument("run_id", help="RunId to inspect.")
    p_trace.add_argument(
        "--event-type",
        default=None,
        choices=[e.value for e in EventType],
        help="Optional EventType filter.",
    )
    p_trace.add_argument(
        "--source",
        default="db",
        choices=["db", "jsonl"],
        help="Read trace from SQLite or JSONL log.",
    )

    p_metrics = sub.add_parser("metrics", parents=[common], help="Show aggregated system metrics.")
    p_metrics.add_argument("--run-id", default=None, help="Optional RunId scope.")

    p_memory = sub.add_parser(
        "memory", parents=[common], help="Inspect episodic, semantic, and lead memory tiers."
    )
    p_memory.add_argument(
        "--tier",
        default="all",
        choices=["all", "episodic", "semantic", "leads"],
        help="Memory tier to inspect.",
    )
    p_memory.add_argument("--query", default=None, help="Semantic similarity query text.")
    p_memory.add_argument("--namespace", default=None, help="Semantic memory namespace filter.")
    p_memory.add_argument("--top-k", type=int, default=5, help="Top semantic hits to return.")

    p_demo = sub.add_parser(
        "demo",
        parents=[common],
        help="Run a self-contained offline demo (no API key required).",
    )
    p_demo.add_argument(
        "--goal",
        default="Find 20 qualified leads and draft outreach emails",
        help="Workflow goal prompt.",
    )
    p_demo.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve the HITL gate and complete the run.",
    )

    p_start = sub.add_parser(
        "start",
        aliases=["web"],
        parents=[common],
        help="Start the local Agent Orchestrator web interface.",
    )
    p_start.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Bind host (defaults to HOST env or 127.0.0.1).",
    )
    p_start.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Bind port (defaults to PORT env or 8000).",
    )
    p_start.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the web browser automatically.",
    )

    return parser


def _parse_manual_json(raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    if raw.startswith("@"):
        content = Path(raw[1:]).read_text(encoding="utf-8")
        return dict(json.loads(content))
    return dict(json.loads(raw))


def _emit(data: Any, *, as_json: bool, summary: str) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(summary)


def _format_run_summary(state: Any) -> str:
    lines = [
        f"Run {state.run_id} | status={state.status.value} | steps={state.steps_taken}",
        f"Goal: {state.goal}",
    ]
    if state.recalled_domains or state.recalled_insights:
        lines.append(
            f"Memory recall: excluded_domains={len(state.recalled_domains)} "
            f"insights={len(state.recalled_insights)}"
        )
    for tid in state.task_order:
        task = state.tasks[tid]
        extra = f" (gate={task.gate_reason.value})" if task.gate_reason else ""
        lines.append(
            f"  - {tid}: {task.status.value} attempt={task.attempt} "
            f"retries={task.retries_used}/{task.max_retries}{extra}"
        )
    if state.active_gate:
        lines.append(
            f"Active HITL Gate: {state.active_gate.gate_id} [{state.active_gate.reason.value}] "
            f"digest={state.active_gate.payload_digest}"
        )
        drafts = state.active_gate.proposed_action.get("drafts", [])
        if drafts:
            lines.append(f"  Drafted emails waiting approval: {len(drafts)}")
    if state.error_message:
        lines.append(f"Error: {state.error_message}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the agent-orchestrator CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    db_path = Path(getattr(args, "db", _default_db_path()))
    traces_dir = Path(getattr(args, "traces_dir", _default_traces_dir()))
    as_json = bool(getattr(args, "json", False))

    try:
        if args.command == "run":
            faults = [FaultSpec.parse(item) for item in args.fault]
            sup = Supervisor(
                db_path,
                traces_dir,
                fault_specs=faults,
                max_steps_per_run=args.max_steps,
                max_retries=args.max_retries,
            )
            state = sup.start_run(args.goal)
            _emit(
                state.model_dump(mode="json"),
                as_json=as_json,
                summary=_format_run_summary(state),
            )
            return 1 if state.status in {RunStatus.FAILED, RunStatus.ABORTED} else 0

        if args.command == "resume":
            faults = [FaultSpec.parse(item) for item in args.fault]
            sup = Supervisor(db_path, traces_dir, fault_specs=faults)
            state = sup.resume_run(RunId(args.run_id))
            _emit(
                state.model_dump(mode="json"),
                as_json=as_json,
                summary=_format_run_summary(state),
            )
            return 1 if state.status in {RunStatus.FAILED, RunStatus.ABORTED} else 0

        if args.command == "inspect-gate":
            db = Database(db_path)
            hitl = HITLGateManager(db, ShortTermMemory(db), TraceLogger(db, traces_dir))
            gate = hitl.inspect_gate(
                RunId(args.run_id),
                gate_id=GateId(args.gate_id) if args.gate_id else None,
            )
            if gate is None:
                raise HITLGateError(f"No gate found for run {args.run_id}")
            drafts = gate.proposed_action.get("drafts", [])
            preview_lines = [
                f"  [{i + 1}] {d['recipient_name']} <{d['recipient_email']}> | {d['subject']}"
                for i, d in enumerate(drafts[:3])
            ]
            summary = (
                f"Gate {gate.gate_id} | status={gate.status} | reason={gate.reason.value}\n"
                f"Task: {gate.task_id}\n"
                f"Digest: {gate.payload_digest}\n"
                f"Allowed actions: {', '.join(a.value for a in gate.allowed_actions)}\n"
                f"Summary: {gate.summary}\n"
                f"Draft previews: {len(drafts)}"
                + ("\n" + "\n".join(preview_lines) if preview_lines else "")
            )
            _emit(gate.model_dump(mode="json"), as_json=as_json, summary=summary)
            return 0

        if args.command == "approve":
            db = Database(db_path)
            hitl = HITLGateManager(db, ShortTermMemory(db), TraceLogger(db, traces_dir))
            state, decision = hitl.submit_decision(
                RunId(args.run_id),
                HumanAction.APPROVE,
                gate_id=GateId(args.gate_id) if args.gate_id else None,
                reviewer=args.reviewer,
                note=args.note,
                payload_digest=args.digest,
            )
            if args.resume:
                state = Supervisor(db, traces_dir).resume_run(RunId(args.run_id))
            _emit(
                {
                    "decision": decision.model_dump(mode="json"),
                    "run": state.model_dump(mode="json"),
                },
                as_json=as_json,
                summary=(
                    f"Approved gate {decision.gate_id} (digest={decision.payload_digest})\n"
                    + _format_run_summary(state)
                ),
            )
            return 0

        if args.command == "reject":
            db = Database(db_path)
            hitl = HITLGateManager(db, ShortTermMemory(db), TraceLogger(db, traces_dir))
            state, decision = hitl.submit_decision(
                RunId(args.run_id),
                HumanAction.REJECT,
                gate_id=GateId(args.gate_id) if args.gate_id else None,
                reviewer=args.reviewer,
                note=args.note,
            )
            _emit(
                {
                    "decision": decision.model_dump(mode="json"),
                    "run": state.model_dump(mode="json"),
                },
                as_json=as_json,
                summary=f"Rejected gate {decision.gate_id}\n" + _format_run_summary(state),
            )
            return 0

        if args.command == "intervene":
            db = Database(db_path)
            hitl = HITLGateManager(db, ShortTermMemory(db), TraceLogger(db, traces_dir))
            action = HumanAction(args.action)
            manual_result = _parse_manual_json(args.manual_json)
            state, decision = hitl.submit_decision(
                RunId(args.run_id),
                action,
                gate_id=GateId(args.gate_id) if args.gate_id else None,
                reviewer=args.reviewer,
                note=args.note,
                override_extra_retries=args.extra_retries,
                manual_result=manual_result,
            )
            if args.resume and state.status not in {RunStatus.FAILED, RunStatus.ABORTED}:
                state = Supervisor(db, traces_dir).resume_run(RunId(args.run_id))
            _emit(
                {
                    "decision": decision.model_dump(mode="json"),
                    "run": state.model_dump(mode="json"),
                },
                as_json=as_json,
                summary=(
                    f"Recorded {action.value} on gate {decision.gate_id}\n"
                    + _format_run_summary(state)
                ),
            )
            return 0

        if args.command == "kill-switch":
            db = Database(db_path)
            if args.mode == "on":
                set_kill_switch(db, True, reason=args.reason)
                if args.run_id:
                    TraceLogger(db, traces_dir).emit(
                        run_id=RunId(args.run_id),
                        event_type=EventType.KILL_SWITCH_TRIGGERED,
                        details={"reason": args.reason, "source": "cli"},
                    )
            elif args.mode == "off":
                set_kill_switch(db, False, reason="")
            enabled, reason = get_kill_switch(db)
            _emit(
                {"enabled": enabled, "reason": reason},
                as_json=as_json,
                summary=f"kill_switch enabled={enabled} reason={reason!r}",
            )
            return 0

        if args.command == "status":
            db = Database(db_path)
            stm = ShortTermMemory(db)
            if args.run_id is None:
                runs = stm.list_runs()
                payload = [
                    {
                        "run_id": r.run_id,
                        "status": r.status.value,
                        "goal": r.goal,
                        "steps_taken": r.steps_taken,
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in runs
                ]
                summary = "\n".join(
                    f"{r['run_id']} | {r['status']} | steps={r['steps_taken']} | {r['goal']}"
                    for r in payload
                ) or "No runs recorded."
                _emit(payload, as_json=as_json, summary=summary)
                return 0
            state = stm.load_checkpoint(RunId(args.run_id))
            if state is None:
                raise KeyError(f"Run {args.run_id!r} not found")
            _emit(
                state.model_dump(mode="json"),
                as_json=as_json,
                summary=_format_run_summary(state),
            )
            return 0

        if args.command == "trace":
            db = Database(db_path)
            logger = TraceLogger(db, traces_dir)
            ev_filter = EventType(args.event_type) if args.event_type else None
            events = logger.read_trace(
                RunId(args.run_id), event_type=ev_filter, source=args.source
            )
            summary = "\n".join(
                f"{e.timestamp.isoformat()} [{e.event_type.value}] "
                f"task={e.task_id or '-'} role={e.agent_role.value if e.agent_role else '-'} "
                f"{json.dumps(e.details, sort_keys=True)}"
                for e in events
            ) or "No trace events found."
            _emit(
                [e.model_dump(mode="json") for e in events],
                as_json=as_json,
                summary=summary,
            )
            return 0

        if args.command == "metrics":
            db = Database(db_path)
            summary_obj = MetricsAggregator(db).summarize(
                RunId(args.run_id) if args.run_id else None
            )
            text = (
                f"Runs: {summary_obj.total_runs} | Tasks: {summary_obj.total_tasks} "
                f"(success_rate={summary_obj.task_success_rate:.2%})\n"
                f"Retries: {summary_obj.total_retries} "
                f"(per_task={summary_obj.retries_per_task:.3f}) | "
                f"Escalations: {summary_obj.human_escalations} "
                f"(rate={summary_obj.human_escalation_rate:.3f})\n"
                f"Tokens: in={summary_obj.total_tokens_in} out={summary_obj.total_tokens_out} | "
                f"Cost: ${summary_obj.total_cost_usd:.6f} "
                f"(per_run=${summary_obj.cost_per_run:.6f})\n"
                f"Latency: avg={summary_obj.avg_latency_ms:.3f}ms "
                f"p95={summary_obj.p95_latency_ms:.3f}ms"
            )
            _emit(summary_obj.model_dump(mode="json"), as_json=as_json, summary=text)
            return 0

        if args.command == "memory":
            db = Database(db_path)
            episodic = EpisodicMemory(db)
            long_term = LongTermMemory(db)
            out: dict[str, Any] = {}
            if args.tier in {"all", "episodic"}:
                episodes = episodic.recall_recent(args.query or "", limit=args.top_k)
                out["episodic_runs"] = [ep.model_dump(mode="json") for ep in episodes]
                out["contacted_domains"] = episodic.list_contacted_domains()
            if args.tier in {"all", "semantic"}:
                hits = long_term.search(
                    args.query or "B2B SaaS outreach insights",
                    top_k=args.top_k,
                    namespace=args.namespace,
                )
                out["semantic_hits"] = [h.model_dump(mode="json") for h in hits]
            if args.tier in {"all", "leads"}:
                leads = long_term.list_leads()
                out["lead_registry"] = [lead.model_dump(mode="json") for lead in leads]
            text = (
                f"Episodic runs: {len(out.get('episodic_runs', []))} | "
                f"Semantic hits: {len(out.get('semantic_hits', []))} | "
                f"Leads in registry: {len(out.get('lead_registry', []))}"
            )
            _emit(out, as_json=as_json, summary=text)
            return 0

        if args.command == "demo":
            return _run_demo(
                goal=args.goal,
                auto_approve=bool(args.auto_approve),
                db_override=getattr(args, "db", None),
                traces_override=getattr(args, "traces_dir", None),
                as_json=as_json,
            )

        if args.command in {"start", "web"}:
            return _run_web(
                db_path=db_path,
                traces_dir=traces_dir,
                host=str(args.host),
                port=int(args.port),
                open_browser=not bool(args.no_browser),
            )

        parser.error(f"Unknown command: {args.command}")
        return 2
    except Exception as exc:
        if as_json:
            print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        else:
            print(f"Error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


def _run_demo(
    *,
    goal: str,
    auto_approve: bool,
    db_override: str | None,
    traces_override: str | None,
    as_json: bool,
) -> int:
    started = time.perf_counter()
    prev_provider = os.environ.pop("ORCHESTRATOR_PROVIDER", None)
    try:
        with tempfile.TemporaryDirectory(prefix="agent_orch_demo_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            demo_db = Path(db_override) if db_override else tmp_path / "demo.db"
            demo_traces = Path(traces_override) if traces_override else tmp_path / "traces"

            sup = Supervisor(demo_db, demo_traces)
            state = sup.start_run(goal)
            gate = state.active_gate

            if not as_json:
                print(f"[demo] Started offline run {state.run_id} (DeterministicOfflineProvider)")
                for ev in sup.trace_logger.read_trace(state.run_id):
                    if ev.event_type == EventType.STATE_TRANSITION:
                        frm = ev.details.get("from_status")
                        to = ev.details.get("to_status")
                        print(f"  -> {ev.task_id}: {frm} -> {to}")
                    elif ev.event_type == EventType.HITL_PAUSED:
                        print(
                            f"[gate] Opened {ev.details['gate_id']} "
                            f"({ev.details['reason']}) digest={ev.details['payload_digest']}"
                        )
                if gate is not None:
                    print(
                        f"[next] agent-orchestrator approve {state.run_id} "
                        f"--digest {gate.payload_digest} --resume"
                    )

            seen_count = len(sup.trace_logger.read_trace(state.run_id))
            if auto_approve and gate is not None:
                sup.hitl.submit_decision(
                    state.run_id,
                    HumanAction.APPROVE,
                    gate_id=gate.gate_id,
                    reviewer="demo-auto",
                    note="Auto-approved via demo --auto-approve",
                    payload_digest=gate.payload_digest,
                )
                state = sup.resume_run(state.run_id)
                if not as_json:
                    print(f"[demo] Auto-approved gate {gate.gate_id}; resuming {state.run_id}...")
                    for ev in sup.trace_logger.read_trace(state.run_id)[seen_count:]:
                        if ev.event_type == EventType.STATE_TRANSITION:
                            frm = ev.details.get("from_status")
                            to = ev.details.get("to_status")
                            print(f"  -> {ev.task_id}: {frm} -> {to}")
                        elif ev.event_type == EventType.RUN_FINISHED:
                            print(f"[done] Run finished: status={ev.details.get('status')}")

            duration_ms = round((time.perf_counter() - started) * 1000.0, 1)
            metrics = sup.metrics.summarize(state.run_id)
            if as_json:
                _emit(
                    {
                        "run": state.model_dump(mode="json"),
                        "metrics": metrics.model_dump(mode="json"),
                        "duration_ms": duration_ms,
                    },
                    as_json=True,
                    summary="",
                )
            else:
                receipts = (state.tasks[state.task_order[-1]].output_payload or {}).get(
                    "receipts", []
                )
                print("--- Summary ---")
                print(f"Run:       {state.run_id} (status={state.status.value})")
                print(f"Tasks:     {metrics.completed_tasks}/{metrics.total_tasks} completed")
                print(f"Gates:     {metrics.human_escalations} opened")
                print(f"Receipts:  {len(receipts)} simulated emails sent")
                print(f"Duration:  {duration_ms:.1f} ms (offline)")
            return 0
    finally:
        if prev_provider is not None:
            os.environ["ORCHESTRATOR_PROVIDER"] = prev_provider


def _run_web(
    *,
    db_path: Path,
    traces_dir: Path,
    host: str,
    port: int,
    open_browser: bool,
) -> int:
    import socket

    import uvicorn

    from agent_orchestrator.web.app import create_app

    # Preflight bind check so we never claim the server is running or launch a browser
    # when the port is already occupied.
    try:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
    except OSError as exc:
        print(
            f"Error: could not bind to {host}:{port} ({exc}). "
            f"Try another port with --port {port + 1}.",
            file=sys.stderr,
        )
        return 1

    if host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            f"WARNING: Binding to {host}:{port} exposes Agent Orchestrator on your network "
            "without user login. Use 127.0.0.1 for local-only use.",
            file=sys.stderr,
            flush=True,
        )

    app = create_app(db_path, traces_dir)
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{display_host}:{port}"
    print(f"Agent Orchestrator is running at {url} — press Ctrl+C to stop.", flush=True)
    if open_browser:
        timer = threading.Timer(0.6, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
