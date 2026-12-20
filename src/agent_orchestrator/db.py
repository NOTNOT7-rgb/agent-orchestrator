from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 4

_MIGRATION_V1_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        goal TEXT NOT NULL,
        status TEXT NOT NULL,
        max_steps_per_run INTEGER NOT NULL,
        steps_taken INTEGER NOT NULL,
        kill_switch_halted INTEGER NOT NULL DEFAULT 0,
        error_message TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        completed_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS run_checkpoints (
        run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
        state_json TEXT NOT NULL,
        checkpoint_seq INTEGER NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS task_nodes (
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        task_id TEXT NOT NULL,
        name TEXT NOT NULL,
        role TEXT NOT NULL,
        status TEXT NOT NULL,
        depends_on_json TEXT NOT NULL,
        requires_approval INTEGER NOT NULL DEFAULT 0,
        attempt INTEGER NOT NULL DEFAULT 0,
        retries_used INTEGER NOT NULL DEFAULT 0,
        max_retries INTEGER NOT NULL DEFAULT 2,
        gate_reason TEXT,
        gate_id TEXT,
        last_error TEXT,
        input_json TEXT NOT NULL,
        output_json TEXT,
        tokens_in INTEGER NOT NULL DEFAULT 0,
        tokens_out INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL NOT NULL DEFAULT 0.0,
        latency_ms REAL NOT NULL DEFAULT 0.0,
        started_at TEXT,
        completed_at TEXT,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (run_id, task_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_task_nodes_run_id ON task_nodes(run_id)",
    """
    CREATE TABLE IF NOT EXISTS episodic_runs (
        run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
        goal TEXT NOT NULL,
        status TEXT NOT NULL,
        summary TEXT NOT NULL,
        contacted_domains_json TEXT NOT NULL,
        insights_json TEXT NOT NULL,
        lead_count INTEGER NOT NULL,
        drafts_count INTEGER NOT NULL,
        sent_count INTEGER NOT NULL,
        total_cost_usd REAL NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS long_term_memories (
        memory_id TEXT PRIMARY KEY,
        namespace TEXT NOT NULL,
        domain TEXT,
        content TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        embedding BLOB NOT NULL,
        dim INTEGER NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ltm_namespace ON long_term_memories(namespace)",
    "CREATE INDEX IF NOT EXISTS idx_ltm_domain ON long_term_memories(domain)",
    """
    CREATE TABLE IF NOT EXISTS lead_registry (
        domain TEXT PRIMARY KEY,
        lead_id TEXT NOT NULL,
        company_name TEXT NOT NULL,
        industry TEXT NOT NULL,
        employee_count INTEGER NOT NULL,
        headquarters TEXT NOT NULL,
        fit_score REAL NOT NULL,
        status TEXT NOT NULL,
        decision_maker_name TEXT,
        decision_maker_email TEXT,
        last_run_id TEXT NOT NULL,
        contact_count INTEGER NOT NULL DEFAULT 0,
        metadata_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_lead_registry_status ON lead_registry(status)",
    """
    CREATE TABLE IF NOT EXISTS human_gates (
        gate_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        task_id TEXT NOT NULL,
        reason TEXT NOT NULL,
        status TEXT NOT NULL,
        summary TEXT NOT NULL,
        payload_digest TEXT NOT NULL,
        proposed_action_json TEXT NOT NULL,
        allowed_actions_json TEXT NOT NULL,
        failed_attempts INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        created_at TEXT NOT NULL,
        resolved_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_human_gates_run_status ON human_gates(run_id, status)",
    """
    CREATE TABLE IF NOT EXISTS human_decisions (
        decision_id TEXT PRIMARY KEY,
        gate_id TEXT NOT NULL REFERENCES human_gates(gate_id) ON DELETE CASCADE,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        task_id TEXT NOT NULL,
        action TEXT NOT NULL,
        reviewer TEXT NOT NULL,
        note TEXT NOT NULL,
        payload_digest TEXT NOT NULL,
        override_extra_retries INTEGER NOT NULL DEFAULT 0,
        manual_result_json TEXT,
        decided_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_human_decisions_lookup
        ON human_decisions(run_id, task_id, action)
    """,
    """
    CREATE TABLE IF NOT EXISTS tool_executions (
        idempotency_key TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        task_id TEXT NOT NULL,
        agent_role TEXT NOT NULL,
        tool_name TEXT NOT NULL,
        risk_level TEXT NOT NULL,
        args_hash TEXT NOT NULL,
        status TEXT NOT NULL,
        result_json TEXT,
        error_message TEXT,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_tool_exec_counts
        ON tool_executions(run_id, task_id, tool_name, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS trace_events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        event_id TEXT NOT NULL UNIQUE,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        task_id TEXT,
        agent_role TEXT,
        event_type TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        details_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_trace_events_run_seq ON trace_events(run_id, seq)",
    """
    CREATE TABLE IF NOT EXISTS system_controls (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
)

_MIGRATION_V2_STATEMENTS: tuple[str, ...] = (
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS long_term_memories_fts USING fts5(
        content,
        content='long_term_memories',
        content_rowid='rowid'
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS ltm_ai AFTER INSERT ON long_term_memories BEGIN
        INSERT INTO long_term_memories_fts(rowid, content) VALUES (new.rowid, new.content);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS ltm_ad AFTER DELETE ON long_term_memories BEGIN
        INSERT INTO long_term_memories_fts(long_term_memories_fts, rowid, content)
        VALUES ('delete', old.rowid, old.content);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS ltm_au AFTER UPDATE ON long_term_memories BEGIN
        INSERT INTO long_term_memories_fts(long_term_memories_fts, rowid, content)
        VALUES ('delete', old.rowid, old.content);
        INSERT INTO long_term_memories_fts(rowid, content) VALUES (new.rowid, new.content);
    END
    """,
    "INSERT INTO long_term_memories_fts(long_term_memories_fts) VALUES ('rebuild')",
)

_MIGRATION_V3_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE tool_executions ADD COLUMN started_at TEXT;",
    "ALTER TABLE tool_executions ADD COLUMN completed_at TEXT;",
    """
    UPDATE tool_executions
    SET status = 'completed',
        started_at = COALESCE(started_at, created_at),
        completed_at = COALESCE(completed_at, created_at)
    WHERE status = 'succeeded';
    """,
)

_MIGRATION_V4_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS app_settings (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS campaigns (
        campaign_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        sender_name TEXT NOT NULL DEFAULT '',
        sender_company TEXT NOT NULL DEFAULT '',
        offer TEXT NOT NULL DEFAULT '',
        tone TEXT NOT NULL DEFAULT '',
        run_id TEXT REFERENCES runs(run_id) ON DELETE SET NULL,
        selected_draft_ids_json TEXT NOT NULL DEFAULT '[]',
        skipped_count INTEGER NOT NULL DEFAULT 0,
        approval_invalidated INTEGER NOT NULL DEFAULT 0,
        last_error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS campaign_leads (
        lead_row_id TEXT PRIMARY KEY,
        campaign_id TEXT NOT NULL REFERENCES campaigns(campaign_id) ON DELETE CASCADE,
        row_index INTEGER NOT NULL,
        company_name TEXT NOT NULL,
        website TEXT NOT NULL,
        domain TEXT NOT NULL,
        contact_name TEXT NOT NULL,
        email TEXT NOT NULL,
        notes TEXT NOT NULL DEFAULT '',
        is_demo INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_campaign_leads_cid ON campaign_leads(campaign_id, row_index)",
)


class Database:
    """SQLite database helper enforcing WAL mode, foreign keys, and schema migrations."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection and always close it on exit."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection wrapped in an explicit commit/rollback transaction."""
        with self.connect() as conn:
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def migrate(self) -> None:
        """Apply pending schema migrations inside a transaction."""
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations;"
            ).fetchone()
            current_version = int(row["version"]) if row else 0
            if current_version < 1:
                for statement in _MIGRATION_V1_STATEMENTS:
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?);",
                    (1, "initial_schema", datetime.now(UTC).isoformat()),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO system_controls (key, value_json, updated_at)
                    VALUES ('kill_switch', '{"enabled": false, "reason": ""}', ?);
                    """,
                    (datetime.now(UTC).isoformat(),),
                )
            if current_version < 2:
                for statement in _MIGRATION_V2_STATEMENTS:
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?);",
                    (2, "fts5_long_term_memories", datetime.now(UTC).isoformat()),
                )
            if current_version < 3:
                for statement in _MIGRATION_V3_STATEMENTS:
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?);",
                    (3, "two_phase_tool_executions", datetime.now(UTC).isoformat()),
                )
            if current_version < 4:
                for statement in _MIGRATION_V4_STATEMENTS:
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?);",
                    (4, "web_campaigns_and_settings", datetime.now(UTC).isoformat()),
                )
