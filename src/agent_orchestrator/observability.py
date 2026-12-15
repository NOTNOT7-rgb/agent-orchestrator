from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from agent_orchestrator.db import Database
from agent_orchestrator.types import (
    AgentRole,
    EventType,
    MetricsSummary,
    RunId,
    TaskId,
    TraceEvent,
)


class TraceLogger:
    """Writes structured trace events to SQLite and append-only JSONL files."""

    def __init__(self, db: Database, traces_dir: Path | str) -> None:
        self.db = db
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)

    def trace_path(self, run_id: RunId) -> Path:
        """Return the JSONL trace file path for a run."""
        return self.traces_dir / f"run-{run_id}.jsonl"

    def log(self, event: TraceEvent) -> TraceEvent:
        """Persist a trace event to SQLite and append it to the run JSONL log."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO trace_events (
                    event_id, run_id, task_id, agent_role, event_type, timestamp, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event.event_id,
                    event.run_id,
                    event.task_id,
                    event.agent_role.value if event.agent_role else None,
                    event.event_type.value,
                    event.timestamp.isoformat(),
                    json.dumps(event.details, sort_keys=True),
                ),
            )
        path = self.trace_path(event.run_id)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(event.model_dump_json() + "\n")
        return event

    def emit(
        self,
        *,
        run_id: RunId,
        event_type: EventType,
        task_id: TaskId | None = None,
        agent_role: AgentRole | None = None,
        details: dict[str, Any] | None = None,
    ) -> TraceEvent:
        """Construct and log a TraceEvent."""
        event = TraceEvent(
            run_id=run_id,
            task_id=task_id,
            agent_role=agent_role,
            event_type=event_type,
            details=details or {},
        )
        return self.log(event)

    def read_trace(
        self,
        run_id: RunId,
        *,
        event_type: EventType | None = None,
        source: Literal["db", "jsonl"] = "db",
    ) -> list[TraceEvent]:
        """Read trace events for a run from SQLite or the JSONL log."""
        if source == "jsonl":
            path = self.trace_path(run_id)
            if not path.exists():
                return []
            events: list[TraceEvent] = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    event = TraceEvent.model_validate_json(stripped)
                    if event_type is None or event.event_type == event_type:
                        events.append(event)
            return events

        query = (
            "SELECT event_id, run_id, task_id, agent_role, event_type, timestamp, details_json "
            "FROM trace_events WHERE run_id = ?"
        )
        params: list[Any] = [run_id]
        if event_type is not None:
            query += " AND event_type = ?"
            params.append(event_type.value)
        query += " ORDER BY seq ASC;"

        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            TraceEvent(
                event_id=row["event_id"],
                run_id=row["run_id"],
                task_id=row["task_id"],
                agent_role=AgentRole(row["agent_role"]) if row["agent_role"] else None,
                event_type=EventType(row["event_type"]),
                timestamp=row["timestamp"],
                details=json.loads(row["details_json"]),
            )
            for row in rows
        ]


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


class MetricsAggregator:
    """Computes run and global orchestration metrics directly from SQLite."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def summarize(self, run_id: RunId | None = None) -> MetricsSummary:
        """Aggregate reliability, escalation, token, cost, and latency metrics."""
        columns = (
            "status, attempt, retries_used, tokens_in, tokens_out, cost_usd, latency_ms"
        )
        with self.db.connect() as conn:
            if run_id is not None:
                total_runs = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM runs WHERE run_id = ?;", (run_id,)
                    ).fetchone()[0]
                )
                task_rows = conn.execute(
                    f"SELECT {columns} FROM task_nodes WHERE run_id = ?;",
                    (run_id,),
                ).fetchall()
                escalations = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM human_gates WHERE run_id = ?;", (run_id,)
                    ).fetchone()[0]
                )
            else:
                total_runs = int(conn.execute("SELECT COUNT(*) FROM runs;").fetchone()[0])
                task_rows = conn.execute(f"SELECT {columns} FROM task_nodes;").fetchall()
                escalations = int(conn.execute("SELECT COUNT(*) FROM human_gates;").fetchone()[0])

        total_tasks = len(task_rows)
        completed_tasks = sum(1 for r in task_rows if r["status"] == "completed")
        failed_tasks = sum(1 for r in task_rows if r["status"] == "failed")
        total_retries = sum(int(r["retries_used"]) for r in task_rows)
        total_tokens_in = sum(int(r["tokens_in"]) for r in task_rows)
        total_tokens_out = sum(int(r["tokens_out"]) for r in task_rows)
        total_cost_usd = round(sum(float(r["cost_usd"]) for r in task_rows), 6)
        latencies = sorted(
            float(r["latency_ms"]) for r in task_rows if int(r["attempt"]) > 0
        )

        return MetricsSummary(
            run_id=run_id,
            total_runs=total_runs,
            total_tasks=total_tasks,
            completed_tasks=completed_tasks,
            failed_tasks=failed_tasks,
            task_success_rate=round(completed_tasks / total_tasks, 4) if total_tasks else 0.0,
            total_retries=total_retries,
            retries_per_task=round(total_retries / total_tasks, 4) if total_tasks else 0.0,
            human_escalations=escalations,
            human_escalation_rate=round(escalations / total_tasks, 4) if total_tasks else 0.0,
            total_tokens_in=total_tokens_in,
            total_tokens_out=total_tokens_out,
            total_cost_usd=total_cost_usd,
            cost_per_task=round(total_cost_usd / total_tasks, 6) if total_tasks else 0.0,
            cost_per_run=round(total_cost_usd / total_runs, 6) if total_runs else 0.0,
            avg_latency_ms=round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            p95_latency_ms=round(_percentile(latencies, 95.0), 3),
        )
