from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import Field

from agent_orchestrator.db import Database
from agent_orchestrator.types import (
    DomainField,
    DomainName,
    EnrichedLead,
    LeadIdField,
    MemoryId,
    MemoryIdField,
    QualifiedLead,
    RunId,
    RunIdField,
    RunState,
    RunStatus,
    StrictModel,
    new_memory_id,
    normalize_domain,
    utc_now,
)

EMBEDDING_DIM = 128


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _extract_features(tokens: list[str]) -> list[tuple[str, float]]:
    features: list[tuple[str, float]] = []
    for index, tok in enumerate(tokens):
        features.append((f"tok:{tok}", 1.0))
        if len(tok) >= 3:
            for offset in range(len(tok) - 2):
                features.append((f"tri:{tok[offset : offset + 3]}", 0.5))
        if index + 1 < len(tokens):
            features.append((f"bi:{tok}_{tokens[index + 1]}", 0.75))
    return features


# Deprecated: retained for backwards compatibility; LongTermMemory now uses SQLite FTS5 BM25.
def embed_text(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Produce a deterministic L2-normalized signed hash projection embedding."""
    if dim <= 0:
        raise ValueError("Embedding dimension must be positive")
    tokens = _tokenize(text)
    if not tokens:
        return [0.0] * dim

    vec = [0.0] * dim
    for feature, weight in _extract_features(tokens):
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(val * val for val in vec))
    if norm == 0.0:
        return vec
    return [val / norm for val in vec]


def pack_embedding(vec: Sequence[float]) -> bytes:
    """Pack a float vector as little-endian float32 bytes."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_embedding(blob: bytes, dim: int = EMBEDDING_DIM) -> list[float]:
    """Unpack little-endian float32 bytes into a float list."""
    expected_bytes = dim * 4
    if len(blob) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes for dim={dim}, got {len(blob)}")
    return list(struct.unpack(f"<{dim}f", blob))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute exact cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError("Vectors must have equal length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class EpisodicRecord(StrictModel):
    run_id: RunIdField
    goal: str = Field(min_length=1)
    status: RunStatus
    summary: str = Field(min_length=1)
    contacted_domains: list[DomainField] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)
    lead_count: int = Field(default=0, ge=0)
    drafts_count: int = Field(default=0, ge=0)
    sent_count: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    created_at: datetime = Field(default_factory=utc_now)


class SemanticMemoryHit(StrictModel):
    memory_id: MemoryIdField
    namespace: str
    domain: DomainField | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float
    created_at: datetime


class LeadRegistryEntry(StrictModel):
    domain: DomainField
    lead_id: LeadIdField
    company_name: str
    industry: str
    employee_count: int
    headquarters: str
    fit_score: float
    status: str
    decision_maker_name: str | None = None
    decision_maker_email: str | None = None
    last_run_id: RunIdField
    contact_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime


class ShortTermMemory:
    """Tier 1 per-run checkpoint persistence backed by run_checkpoints and task_nodes."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save_checkpoint(self, state: RunState) -> int:
        """Persist current RunState snapshot and task_nodes atomically."""
        now_iso = utc_now().isoformat()
        state_json = state.model_dump_json()

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, goal, status, max_steps_per_run, steps_taken,
                    kill_switch_halted, error_message, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    goal = excluded.goal,
                    status = excluded.status,
                    max_steps_per_run = excluded.max_steps_per_run,
                    steps_taken = excluded.steps_taken,
                    kill_switch_halted = excluded.kill_switch_halted,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at,
                    completed_at = excluded.completed_at;
                """,
                (
                    state.run_id,
                    state.goal,
                    state.status.value,
                    state.max_steps_per_run,
                    state.steps_taken,
                    int(state.kill_switch_halted),
                    state.error_message,
                    state.created_at.isoformat(),
                    state.updated_at.isoformat(),
                    state.completed_at.isoformat() if state.completed_at else None,
                ),
            )
            seq_row = conn.execute(
                "SELECT checkpoint_seq FROM run_checkpoints WHERE run_id = ?;",
                (state.run_id,),
            ).fetchone()
            next_seq = (int(seq_row["checkpoint_seq"]) + 1) if seq_row else 1
            conn.execute(
                """
                INSERT INTO run_checkpoints (run_id, state_json, checkpoint_seq, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    checkpoint_seq = excluded.checkpoint_seq,
                    updated_at = excluded.updated_at;
                """,
                (state.run_id, state_json, next_seq, now_iso),
            )
            for task_id in state.task_order:
                task = state.tasks[task_id]
                conn.execute(
                    """
                    INSERT INTO task_nodes (
                        run_id, task_id, name, role, status, depends_on_json,
                        requires_approval, attempt, retries_used, max_retries,
                        gate_reason, gate_id, last_error, input_json, output_json,
                        tokens_in, tokens_out, cost_usd, latency_ms,
                        started_at, completed_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, task_id) DO UPDATE SET
                        name = excluded.name,
                        role = excluded.role,
                        status = excluded.status,
                        depends_on_json = excluded.depends_on_json,
                        requires_approval = excluded.requires_approval,
                        attempt = excluded.attempt,
                        retries_used = excluded.retries_used,
                        max_retries = excluded.max_retries,
                        gate_reason = excluded.gate_reason,
                        gate_id = excluded.gate_id,
                        last_error = excluded.last_error,
                        input_json = excluded.input_json,
                        output_json = excluded.output_json,
                        tokens_in = excluded.tokens_in,
                        tokens_out = excluded.tokens_out,
                        cost_usd = excluded.cost_usd,
                        latency_ms = excluded.latency_ms,
                        started_at = excluded.started_at,
                        completed_at = excluded.completed_at,
                        updated_at = excluded.updated_at;
                    """,
                    (
                        state.run_id,
                        task.task_id,
                        task.name,
                        task.role.value,
                        task.status.value,
                        json.dumps(task.depends_on),
                        int(task.requires_approval),
                        task.attempt,
                        task.retries_used,
                        task.max_retries,
                        task.gate_reason.value if task.gate_reason else None,
                        task.gate_id,
                        task.last_error,
                        json.dumps(task.input_payload, sort_keys=True),
                        json.dumps(task.output_payload, sort_keys=True)
                        if task.output_payload is not None
                        else None,
                        task.tokens_in,
                        task.tokens_out,
                        task.cost_usd,
                        task.latency_ms,
                        task.started_at.isoformat() if task.started_at else None,
                        task.completed_at.isoformat() if task.completed_at else None,
                        task.updated_at.isoformat(),
                    ),
                )
        return next_seq

    def load_checkpoint(self, run_id: RunId) -> RunState | None:
        """Load the latest RunState checkpoint for `run_id`."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM run_checkpoints WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return RunState.model_validate_json(row["state_json"])

    def list_runs(self) -> list[RunState]:
        """List all persisted runs ordered from newest to oldest."""
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT rc.state_json
                FROM run_checkpoints rc
                JOIN runs r ON r.run_id = rc.run_id
                ORDER BY r.created_at DESC;
                """
            ).fetchall()
        return [RunState.model_validate_json(row["state_json"]) for row in rows]


class EpisodicMemory:
    """Tier 2 cross-run episodic run summaries and contacted-domain recall."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def record_run(self, record: EpisodicRecord) -> None:
        """Persist or update an episodic run summary."""
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO episodic_runs (
                    run_id, goal, status, summary, contacted_domains_json,
                    insights_json, lead_count, drafts_count, sent_count,
                    total_cost_usd, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    goal = excluded.goal,
                    status = excluded.status,
                    summary = excluded.summary,
                    contacted_domains_json = excluded.contacted_domains_json,
                    insights_json = excluded.insights_json,
                    lead_count = excluded.lead_count,
                    drafts_count = excluded.drafts_count,
                    sent_count = excluded.sent_count,
                    total_cost_usd = excluded.total_cost_usd;
                """,
                (
                    record.run_id,
                    record.goal,
                    record.status.value,
                    record.summary,
                    json.dumps(record.contacted_domains),
                    json.dumps(record.insights),
                    record.lead_count,
                    record.drafts_count,
                    record.sent_count,
                    record.total_cost_usd,
                    record.created_at.isoformat(),
                ),
            )

    def recall_recent(self, goal: str, limit: int = 5) -> list[EpisodicRecord]:
        """Recall recent episodic runs ranked by goal overlap and recency."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodic_runs ORDER BY created_at DESC;"
            ).fetchall()
        goal_tokens = set(_tokenize(goal))
        records = [
            EpisodicRecord(
                run_id=row["run_id"],
                goal=row["goal"],
                status=RunStatus(row["status"]),
                summary=row["summary"],
                contacted_domains=json.loads(row["contacted_domains_json"]),
                insights=json.loads(row["insights_json"]),
                lead_count=int(row["lead_count"]),
                drafts_count=int(row["drafts_count"]),
                sent_count=int(row["sent_count"]),
                total_cost_usd=float(row["total_cost_usd"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

        def _rank_key(item: tuple[int, EpisodicRecord]) -> tuple[float, int]:
            idx, rec = item
            rec_tokens = set(_tokenize(rec.goal))
            overlap = (
                len(goal_tokens & rec_tokens) / len(goal_tokens | rec_tokens)
                if (goal_tokens and rec_tokens)
                else 0.0
            )
            return (-overlap, idx)

        ranked = [rec for _, rec in sorted(enumerate(records), key=_rank_key)]
        return ranked[:limit]

    def list_contacted_domains(self) -> list[DomainName]:
        """Return deduplicated domains contacted across all episodic runs."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT contacted_domains_json FROM episodic_runs ORDER BY created_at ASC;"
            ).fetchall()
        seen: set[DomainName] = set()
        ordered: list[DomainName] = []
        for row in rows:
            for raw in json.loads(row["contacted_domains_json"]):
                domain = normalize_domain(raw)
                if domain not in seen:
                    seen.add(domain)
                    ordered.append(domain)
        return ordered


class LongTermMemory:
    """Tier 3 persistent SQLite semantic vector store and lead entity registry."""

    def __init__(self, db: Database, dim: int = EMBEDDING_DIM) -> None:
        self.db = db
        self.dim = dim

    def add_memory(
        self,
        content: str,
        *,
        namespace: str = "general",
        domain: DomainName | str | None = None,
        metadata: dict[str, Any] | None = None,
        memory_id: MemoryId | None = None,
    ) -> MemoryId | Literal[False]:
        """Store a memory entry in SQLite (indexed via FTS5 triggers).

        Rejects empty/whitespace-only content and skips exact duplicates within
        the same run (or namespace when no run_id is provided), returning False.
        """
        if not content or not content.strip():
            return False

        meta_dict = metadata or {}
        run_id_val = str(meta_dict["run_id"]) if "run_id" in meta_dict else ""

        with self.db.transaction() as conn:
            dup = conn.execute(
                """
                SELECT 1 FROM long_term_memories
                WHERE content = ?
                  AND namespace = ?
                  AND COALESCE(json_extract(metadata_json, '$.run_id'), '') = ?
                LIMIT 1;
                """,
                (content, namespace, run_id_val),
            ).fetchone()
            if dup is not None:
                return False

            mid = memory_id or new_memory_id()
            normalized_domain = normalize_domain(domain) if domain is not None else None
            created_at = utc_now().isoformat()
            conn.execute(
                """
                INSERT INTO long_term_memories (
                    memory_id, namespace, domain, content, metadata_json, embedding, dim, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    namespace = excluded.namespace,
                    domain = excluded.domain,
                    content = excluded.content,
                    metadata_json = excluded.metadata_json,
                    embedding = excluded.embedding,
                    dim = excluded.dim;
                """,
                (
                    mid,
                    namespace,
                    normalized_domain,
                    content,
                    json.dumps(meta_dict, sort_keys=True),
                    b"",
                    0,
                    created_at,
                ),
            )
        return mid

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        namespace: str | None = None,
        domain: DomainName | str | None = None,
        exclude_domains: set[str] | None = None,
    ) -> list[SemanticMemoryHit]:
        """Search memories using SQLite FTS5 BM25 ranking and metadata filtering."""
        tokens = _tokenize(query)
        if not tokens:
            return []

        fts_query = " OR ".join(f'"{tok}"' for tok in tokens)
        clauses: list[str] = ["long_term_memories_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if namespace is not None:
            clauses.append("ltm.namespace = ?")
            params.append(namespace)
        if domain is not None:
            clauses.append("ltm.domain = ?")
            params.append(normalize_domain(domain))

        sql = (
            "SELECT ltm.memory_id, ltm.namespace, ltm.domain, ltm.content, "
            "ltm.metadata_json, ltm.created_at, bm25(long_term_memories_fts) AS bm25_score "
            "FROM long_term_memories_fts "
            "JOIN long_term_memories ltm ON ltm.rowid = long_term_memories_fts.rowid "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY bm25_score ASC, ltm.memory_id ASC;"
        )
        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        excluded = {normalize_domain(d) for d in (exclude_domains or set())}
        hits: list[SemanticMemoryHit] = []
        for row in rows:
            row_domain = DomainName(row["domain"]) if row["domain"] else None
            if row_domain and row_domain in excluded:
                continue
            hits.append(
                SemanticMemoryHit(
                    memory_id=MemoryId(row["memory_id"]),
                    namespace=row["namespace"],
                    domain=row_domain,
                    content=row["content"],
                    metadata=json.loads(row["metadata_json"]),
                    score=round(-float(row["bm25_score"]), 6),
                    created_at=row["created_at"],
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def upsert_lead(
        self,
        lead: QualifiedLead | EnrichedLead,
        *,
        status: str,
        run_id: RunId,
        increment_contact: bool = False,
    ) -> None:
        """Persist or update an organization entity in lead_registry."""
        now_iso = utc_now().isoformat()
        dm_name = lead.decision_maker_name if isinstance(lead, EnrichedLead) else None
        dm_email = lead.decision_maker_email if isinstance(lead, EnrichedLead) else None
        meta = (
            {"pain_points": lead.pain_points, "tech_stack": lead.tech_stack}
            if isinstance(lead, EnrichedLead)
            else {"funding_stage": lead.funding_stage, "signals": lead.signals}
        )

        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT contact_count FROM lead_registry WHERE domain = ?;",
                (lead.domain,),
            ).fetchone()
            prev_count = int(existing["contact_count"]) if existing else 0
            next_count = prev_count + (1 if increment_contact else 0)
            conn.execute(
                """
                INSERT INTO lead_registry (
                    domain, lead_id, company_name, industry, employee_count,
                    headquarters, fit_score, status, decision_maker_name,
                    decision_maker_email, last_run_id, contact_count, metadata_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    lead_id = excluded.lead_id,
                    company_name = excluded.company_name,
                    industry = excluded.industry,
                    employee_count = excluded.employee_count,
                    headquarters = excluded.headquarters,
                    fit_score = excluded.fit_score,
                    status = excluded.status,
                    decision_maker_name = COALESCE(
                        excluded.decision_maker_name, lead_registry.decision_maker_name
                    ),
                    decision_maker_email = COALESCE(
                        excluded.decision_maker_email, lead_registry.decision_maker_email
                    ),
                    last_run_id = excluded.last_run_id,
                    contact_count = excluded.contact_count,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    lead.domain,
                    lead.lead_id,
                    lead.company_name,
                    lead.industry,
                    lead.employee_count,
                    lead.headquarters,
                    lead.fit_score,
                    status,
                    dm_name,
                    dm_email,
                    run_id,
                    next_count,
                    json.dumps(meta, sort_keys=True),
                    now_iso,
                ),
            )

    def list_contacted_domains(self) -> list[DomainName]:
        """Return domains already marked as contacted in lead_registry."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT domain FROM lead_registry WHERE status = 'contacted' ORDER BY domain ASC;"
            ).fetchall()
        return [DomainName(row["domain"]) for row in rows]

    def list_leads(self, status: str | None = None) -> list[LeadRegistryEntry]:
        """Return stored lead entities ordered by updated_at DESC."""
        sql = "SELECT * FROM lead_registry"
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY updated_at DESC, domain ASC;"

        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            LeadRegistryEntry(
                domain=row["domain"],
                lead_id=row["lead_id"],
                company_name=row["company_name"],
                industry=row["industry"],
                employee_count=int(row["employee_count"]),
                headquarters=row["headquarters"],
                fit_score=float(row["fit_score"]),
                status=row["status"],
                decision_maker_name=row["decision_maker_name"],
                decision_maker_email=row["decision_maker_email"],
                last_run_id=row["last_run_id"],
                contact_count=int(row["contact_count"]),
                metadata=json.loads(row["metadata_json"]),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]
