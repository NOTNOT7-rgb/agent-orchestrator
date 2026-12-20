from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, NewType
from urllib.parse import urlparse
from uuid import uuid4

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

RunId = NewType("RunId", str)
TaskId = NewType("TaskId", str)
LeadId = NewType("LeadId", str)
DraftId = NewType("DraftId", str)
ReceiptId = NewType("ReceiptId", str)
GateId = NewType("GateId", str)
DecisionId = NewType("DecisionId", str)
MemoryId = NewType("MemoryId", str)
EventId = NewType("EventId", str)
IdempotencyKey = NewType("IdempotencyKey", str)
DomainName = NewType("DomainName", str)
CampaignId = NewType("CampaignId", str)

_EMAIL_RE = re.compile(r"^[^@\s<>()\[\],;:\\\"]+@[^@\s<>()\[\],;:\\\"]+\.[a-zA-Z]{2,}$")


def _validate_non_empty_id(kind: str) -> Callable[[str], str]:
    def _validator(value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{kind} must be a non-empty string")
        return cleaned

    return _validator


def _validate_domain(value: str) -> str:
    cleaned = value.strip().lower()
    if not cleaned or " " in cleaned or "." not in cleaned:
        raise ValueError(f"Invalid domain name: {value!r}")
    return cleaned


RunIdField = Annotated[RunId, AfterValidator(_validate_non_empty_id("RunId"))]
TaskIdField = Annotated[TaskId, AfterValidator(_validate_non_empty_id("TaskId"))]
LeadIdField = Annotated[LeadId, AfterValidator(_validate_non_empty_id("LeadId"))]
DraftIdField = Annotated[DraftId, AfterValidator(_validate_non_empty_id("DraftId"))]
ReceiptIdField = Annotated[ReceiptId, AfterValidator(_validate_non_empty_id("ReceiptId"))]
GateIdField = Annotated[GateId, AfterValidator(_validate_non_empty_id("GateId"))]
DecisionIdField = Annotated[DecisionId, AfterValidator(_validate_non_empty_id("DecisionId"))]
MemoryIdField = Annotated[MemoryId, AfterValidator(_validate_non_empty_id("MemoryId"))]
EventIdField = Annotated[EventId, AfterValidator(_validate_non_empty_id("EventId"))]
IdempotencyKeyField = Annotated[
    IdempotencyKey, AfterValidator(_validate_non_empty_id("IdempotencyKey"))
]
DomainField = Annotated[DomainName, AfterValidator(_validate_domain)]
CampaignIdField = Annotated[CampaignId, AfterValidator(_validate_non_empty_id("CampaignId"))]


def utc_now() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(UTC)


def new_campaign_id() -> CampaignId:
    """Generate a unique CampaignId."""
    return CampaignId(f"cmp_{uuid4().hex[:12]}")


def new_run_id() -> RunId:
    """Generate a unique RunId."""
    return RunId(f"run_{uuid4().hex[:12]}")


def new_gate_id() -> GateId:
    """Generate a unique GateId."""
    return GateId(f"gate_{uuid4().hex[:12]}")


def new_decision_id() -> DecisionId:
    """Generate a unique DecisionId."""
    return DecisionId(f"dec_{uuid4().hex[:12]}")


def new_memory_id() -> MemoryId:
    """Generate a unique MemoryId."""
    return MemoryId(f"mem_{uuid4().hex[:12]}")


def new_event_id() -> EventId:
    """Generate a unique EventId."""
    return EventId(f"evt_{uuid4().hex[:12]}")


def new_receipt_id() -> ReceiptId:
    """Generate a unique ReceiptId."""
    return ReceiptId(f"rcpt_{uuid4().hex[:12]}")


def normalize_domain(raw: str) -> DomainName:
    """Validate and normalize a domain string at a boundary."""
    return DomainName(_validate_domain(raw))


def is_valid_email(raw: str) -> bool:
    """Return True if `raw` is a clean single-line email address."""
    cleaned = raw.strip()
    if not cleaned or "\r" in cleaned or "\n" in cleaned:
        return False
    return _EMAIL_RE.match(cleaned) is not None


def extract_domain(raw: str) -> DomainName:
    """Extract and normalize a domain from a URL, bare hostname, or email address."""
    cleaned = raw.strip()
    if "@" in cleaned and "://" not in cleaned:
        cleaned = cleaned.rsplit("@", 1)[-1]
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        host = parsed.netloc or parsed.path
    else:
        host = cleaned.split("/", 1)[0]
    host = host.split(":", 1)[0].strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return normalize_domain(host)


def _to_json_compatible(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _to_json_compatible(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(item) for item in value]
    return value


def compute_payload_digest(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest of a canonical JSON payload."""
    normalized = _to_json_compatible(payload)
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    RETRYING = "retrying"
    AWAITING_HUMAN = "awaiting_human"
    COMPLETED = "completed"
    FAILED = "failed"


class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    AWAITING_HUMAN = "awaiting_human"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


class AgentRole(StrEnum):
    SUPERVISOR = "supervisor"
    RESEARCH = "research"
    ENRICHMENT = "enrichment"
    DRAFTING = "drafting"
    DISPATCHER = "dispatcher"


class GateReason(StrEnum):
    IRREVERSIBLE_ACTION = "irreversible_action"
    RETRY_EXHAUSTED = "retry_exhausted"


class HumanAction(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    GRANT_RETRY_OVERRIDE = "grant_retry_override"
    PROVIDE_MANUAL_RESULT = "provide_manual_result"
    ABORT = "abort"


class RiskLevel(StrEnum):
    READ = "read"
    WRITE_INTERNAL = "write_internal"
    IRREVERSIBLE_EXTERNAL = "irreversible_external"


class EventType(StrEnum):
    SUPERVISOR_PLAN = "supervisor_plan"
    MEMORY_RECALL = "memory_recall"
    STATE_TRANSITION = "state_transition"
    AGENT_DECISION = "agent_decision"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    RETRY_SCHEDULED = "retry_scheduled"
    HITL_PAUSED = "hitl_paused"
    HITL_RESUMED = "hitl_resumed"
    KILL_SWITCH_TRIGGERED = "kill_switch_triggered"
    MEMORY_WRITE = "memory_write"
    RUN_FINISHED = "run_finished"


class StrictModel(BaseModel):
    """Base model forbidding undeclared fields."""

    model_config = ConfigDict(extra="forbid")


class QualifiedLead(StrictModel):
    lead_id: LeadIdField
    company_name: str = Field(min_length=1)
    domain: DomainField
    industry: str = Field(min_length=1)
    employee_count: int = Field(ge=1)
    headquarters: str = Field(min_length=1)
    funding_stage: str = Field(min_length=1)
    fit_score: float = Field(ge=0.0, le=1.0)
    qualification_reason: str = Field(min_length=1)
    signals: list[str] = Field(default_factory=list)
    source_url: str = ""


class EnrichedLead(StrictModel):
    lead_id: LeadIdField
    company_name: str = Field(min_length=1)
    domain: DomainField
    industry: str = Field(min_length=1)
    employee_count: int = Field(ge=1)
    headquarters: str = Field(min_length=1)
    fit_score: float = Field(ge=0.0, le=1.0)
    decision_maker_name: str = Field(min_length=1)
    decision_maker_title: str = Field(min_length=1)
    decision_maker_email: str = Field(min_length=3)
    linkedin_url: str = ""
    pain_points: list[str] = Field(default_factory=list)
    personalization_hook: str = Field(min_length=1)
    tech_stack: list[str] = Field(default_factory=list)


class EmailDraft(StrictModel):
    draft_id: DraftIdField
    lead_id: LeadIdField
    company_name: str = Field(min_length=1)
    domain: DomainField
    recipient_name: str = Field(min_length=1)
    recipient_title: str = Field(min_length=1)
    recipient_email: str = Field(min_length=3)
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)
    personalization_notes: str = ""


class SentReceipt(StrictModel):
    receipt_id: ReceiptIdField
    draft_id: DraftIdField
    lead_id: LeadIdField
    domain: DomainField
    recipient_email: str = Field(min_length=3)
    provider_message_id: str = Field(min_length=1)
    sent_at: datetime = Field(default_factory=utc_now)
    status: Literal["sent", "replayed", "failed"] = "sent"
    delivery_mode: Literal["dry_run", "smtp", "resend"] = "dry_run"
    error_message: str | None = None
    idempotency_key: IdempotencyKeyField


class HumanGate(StrictModel):
    gate_id: GateIdField
    run_id: RunIdField
    task_id: TaskIdField
    reason: GateReason
    status: Literal["open", "resolved", "superseded"] = "open"
    summary: str = Field(min_length=1)
    payload_digest: str = Field(min_length=16)
    proposed_action: dict[str, Any] = Field(default_factory=dict)
    allowed_actions: list[HumanAction] = Field(min_length=1)
    failed_attempts: int = Field(default=0, ge=0)
    last_error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    resolved_at: datetime | None = None


class CampaignBrief(StrictModel):
    sender_name: str = Field(min_length=1)
    sender_company: str = Field(min_length=1)
    offer: str = Field(min_length=1)
    tone: str = Field(default="Short, friendly, under 90 words, ask for a 15-min call")


class CampaignLeadInput(StrictModel):
    lead_id: LeadIdField
    company_name: str = Field(min_length=1)
    website: str = Field(min_length=1)
    domain: DomainField
    contact_name: str = Field(min_length=1)
    email: str = Field(min_length=3)
    notes: str = ""


class HumanDecision(StrictModel):
    decision_id: DecisionIdField
    gate_id: GateIdField
    run_id: RunIdField
    task_id: TaskIdField
    action: HumanAction
    reviewer: str = Field(default="operator", min_length=1)
    note: str = ""
    payload_digest: str = Field(min_length=16)
    override_extra_retries: int = Field(default=0, ge=0)
    manual_result: dict[str, Any] | None = None
    decided_at: datetime = Field(default_factory=utc_now)


class TaskNode(StrictModel):
    task_id: TaskIdField
    name: str = Field(min_length=1)
    role: AgentRole
    status: TaskStatus = TaskStatus.PENDING
    depends_on: list[TaskIdField] = Field(default_factory=list)
    requires_approval: bool = False
    attempt: int = Field(default=0, ge=0)
    retries_used: int = Field(default=0, ge=0)
    max_retries: int = Field(default=2, ge=0)
    gate_reason: GateReason | None = None
    gate_id: GateIdField | None = None
    last_error: str | None = None
    input_payload: dict[str, Any] = Field(default_factory=dict)
    output_payload: dict[str, Any] | None = None
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    started_at: datetime | None = None
    completed_at: datetime | None = None
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_invariants(self) -> TaskNode:
        if self.status == TaskStatus.AWAITING_HUMAN and self.gate_reason is None:
            raise ValueError("Task in awaiting_human status must carry gate_reason")
        if self.retries_used > self.max_retries:
            raise ValueError("retries_used cannot exceed max_retries")
        return self


class RunState(StrictModel):
    run_id: RunIdField
    goal: str = Field(min_length=1)
    status: RunStatus = RunStatus.CREATED
    tasks: dict[TaskIdField, TaskNode] = Field(default_factory=dict)
    task_order: list[TaskIdField] = Field(default_factory=list)
    active_gate: HumanGate | None = None
    recalled_domains: list[DomainField] = Field(default_factory=list)
    recalled_insights: list[str] = Field(default_factory=list)
    max_steps_per_run: int = Field(default=200, ge=1)
    steps_taken: int = Field(default=0, ge=0)
    kill_switch_halted: bool = False
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None

    @model_validator(mode="after")
    def _sync_task_order(self) -> RunState:
        if self.tasks and not self.task_order:
            self.task_order = list(self.tasks.keys())
        missing = [tid for tid in self.task_order if tid not in self.tasks]
        if missing:
            raise ValueError(f"task_order references unknown task IDs: {missing}")
        return self


class ToolPolicy(StrictModel):
    tool_name: str = Field(min_length=1)
    allowed_roles: frozenset[AgentRole] = Field(min_length=1)
    risk_level: RiskLevel
    requires_approval: bool = False
    inject_idempotency_key: bool = False
    approval_item_key: str | None = None
    approval_batch_key: str | None = None
    max_calls_per_task: int = Field(default=50, ge=1)
    max_calls_per_run: int = Field(default=200, ge=1)
    description: str = ""


class TraceEvent(StrictModel):
    event_id: EventIdField = Field(default_factory=new_event_id)
    run_id: RunIdField
    task_id: TaskIdField | None = None
    agent_role: AgentRole | None = None
    event_type: EventType
    timestamp: datetime = Field(default_factory=utc_now)
    details: dict[str, Any] = Field(default_factory=dict)


class MetricsSummary(StrictModel):
    run_id: RunIdField | None = None
    total_runs: int = Field(ge=0)
    total_tasks: int = Field(ge=0)
    completed_tasks: int = Field(ge=0)
    failed_tasks: int = Field(ge=0)
    task_success_rate: float = Field(ge=0.0, le=1.0)
    total_retries: int = Field(ge=0)
    retries_per_task: float = Field(ge=0.0)
    human_escalations: int = Field(ge=0)
    human_escalation_rate: float = Field(ge=0.0)
    total_tokens_in: int = Field(ge=0)
    total_tokens_out: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    cost_per_task: float = Field(ge=0.0)
    cost_per_run: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)


class FaultSpec(StrictModel):
    task_id: TaskIdField
    fail_count: int = Field(ge=0)
    error_message: str = "Injected specialist failure"

    @classmethod
    def parse(cls, raw: str) -> FaultSpec:
        """Parse '<task_id>:<fail_count>' boundary input into a FaultSpec."""
        if ":" not in raw:
            raise ValueError(
                f"FaultSpec must be formatted as '<task_id>:<fail_count>', got {raw!r}"
            )
        task_part, count_part = raw.split(":", 1)
        try:
            fail_count = int(count_part.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid fail_count in FaultSpec {raw!r}") from exc
        return cls(task_id=TaskId(task_part.strip()), fail_count=fail_count)
