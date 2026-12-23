from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from agent_orchestrator.db import Database
from agent_orchestrator.observability import TraceLogger
from agent_orchestrator.providers import DeterministicOfflineProvider, ProviderUsage
from agent_orchestrator.types import (
    AgentRole,
    EmailDraft,
    EnrichedLead,
    EventType,
    HumanAction,
    IdempotencyKey,
    RiskLevel,
    RunId,
    StrictModel,
    TaskId,
    ToolPolicy,
    compute_payload_digest,
    utc_now,
)


class GuardrailError(RuntimeError):
    """Base error raised when a tool boundary guardrail rejects execution."""


class KillSwitchActiveError(GuardrailError):
    """Raised when the persistent or runtime kill switch halts tool execution."""


class ToolPermissionError(GuardrailError):
    """Raised when an agent role invokes a tool outside its allowed policy."""


class ToolCapExceededError(GuardrailError):
    """Raised when per-task or per-run call caps are exhausted."""


class ApprovalRequiredError(GuardrailError):
    """Raised when an approval-gated tool lacks a valid HumanDecision(approve)."""


class UnknownToolError(GuardrailError):
    """Raised when an agent attempts to invoke an unregistered tool."""


class IdempotencyOutcomeUnknownError(GuardrailError):
    """Raised when an 'intent' row exists without completion (crashed mid-flight)."""


class ToolTimeoutError(GuardrailError):
    """Raised when a tool handler exceeds its configured execution timeout."""


class ToolSpec:
    """Registered tool definition combining policy and execution handler."""

    def __init__(self, policy: ToolPolicy, handler: Callable[[dict[str, Any]], Any]) -> None:
        self.policy = policy
        self.handler = handler


class ToolExecutionResult(StrictModel):
    tool_name: str
    output: dict[str, Any]
    replayed: bool
    idempotency_key: str
    usage: ProviderUsage | None = None


def get_kill_switch(db: Database) -> tuple[bool, str]:
    """Read persistent kill switch state from system_controls."""
    with db.connect() as conn:
        row = conn.execute(
            "SELECT value_json FROM system_controls WHERE key = 'kill_switch';"
        ).fetchone()
    if row is None:
        return False, ""
    data = json.loads(row["value_json"])
    return bool(data.get("enabled", False)), str(data.get("reason", ""))


def set_kill_switch(db: Database, enabled: bool, reason: str = "") -> None:
    """Persist kill switch state in system_controls."""
    now_iso = utc_now().isoformat()
    payload = json.dumps({"enabled": bool(enabled), "reason": reason})
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO system_controls (key, value_json, updated_at)
            VALUES ('kill_switch', ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at;
            """,
            (payload, now_iso),
        )


class ToolRegistry:
    """Registry mapping tool names to ToolPolicies and handlers."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, policy: ToolPolicy, handler: Callable[[dict[str, Any]], Any]) -> None:
        """Register or replace a tool definition."""
        self._specs[policy.tool_name] = ToolSpec(policy=policy, handler=handler)

    def get(self, tool_name: str) -> ToolSpec:
        """Look up a registered tool or raise UnknownToolError."""
        spec = self._specs.get(tool_name)
        if spec is None:
            raise UnknownToolError(f"Tool {tool_name!r} is not registered")
        return spec

    def list_policies(self) -> list[ToolPolicy]:
        """Return all registered ToolPolicy definitions."""
        return [spec.policy for spec in self._specs.values()]


def build_default_registry(
    provider: DeterministicOfflineProvider,
    *,
    policy_overrides: dict[str, ToolPolicy] | None = None,
    min_call_budget: int | None = None,
) -> ToolRegistry:
    """Create the default guardrailed tool registry backed by `provider`."""
    overrides = policy_overrides or {}
    registry = ToolRegistry()

    def _search_companies(args: dict[str, Any]) -> dict[str, Any]:
        leads, usage = provider.search_companies(
            query=str(args["query"]),
            partition=args.get("partition"),
            exclude_domains=set(args.get("exclude_domains", [])),
            limit=int(args.get("limit", 10)),
        )
        return {
            "leads": [lead.model_dump(mode="json") for lead in leads],
            "usage": usage.model_dump(mode="json"),
        }

    def _fetch_company_profile(args: dict[str, Any]) -> dict[str, Any]:
        record, usage = provider.fetch_company_profile(str(args["domain"]))
        return {
            "profile": record.model_dump(mode="json"),
            "usage": usage.model_dump(mode="json"),
        }

    def _find_decision_maker(args: dict[str, Any]) -> dict[str, Any]:
        contact, usage = provider.find_decision_maker(str(args["domain"]))
        return {
            "contact": contact,
            "usage": usage.model_dump(mode="json"),
        }

    def _compose_email_draft(args: dict[str, Any]) -> dict[str, Any]:
        lead = EnrichedLead.model_validate(args["lead"])
        insights = [str(item) for item in args.get("recalled_insights", [])]
        draft, usage = provider.compose_email_draft(lead, recalled_insights=insights)
        return {
            "draft": draft.model_dump(mode="json"),
            "usage": usage.model_dump(mode="json"),
        }

    def _send_email(args: dict[str, Any]) -> dict[str, Any]:
        draft = EmailDraft.model_validate(args["draft"])
        ikey = IdempotencyKey(str(args["idempotency_key"]))
        receipt, usage = provider.send_email(draft, ikey)
        return {
            "receipt": receipt.model_dump(mode="json"),
            "usage": usage.model_dump(mode="json"),
        }

    default_policies = [
        ToolPolicy(
            tool_name="search_companies",
            allowed_roles=frozenset({AgentRole.RESEARCH}),
            risk_level=RiskLevel.READ,
            requires_approval=False,
            max_calls_per_task=10,
            max_calls_per_run=30,
            description="Search B2B company catalog with domain exclusion.",
        ),
        ToolPolicy(
            tool_name="fetch_company_profile",
            allowed_roles=frozenset({AgentRole.RESEARCH, AgentRole.ENRICHMENT}),
            risk_level=RiskLevel.READ,
            requires_approval=False,
            max_calls_per_task=30,
            max_calls_per_run=100,
            description="Fetch firmographic and signal profile for a domain.",
        ),
        ToolPolicy(
            tool_name="find_decision_maker",
            allowed_roles=frozenset({AgentRole.ENRICHMENT}),
            risk_level=RiskLevel.READ,
            requires_approval=False,
            max_calls_per_task=30,
            max_calls_per_run=60,
            description="Find decision-maker contact and personalization context.",
        ),
        ToolPolicy(
            tool_name="compose_email_draft",
            allowed_roles=frozenset({AgentRole.DRAFTING}),
            risk_level=RiskLevel.WRITE_INTERNAL,
            requires_approval=False,
            max_calls_per_task=30,
            max_calls_per_run=60,
            description="Draft a personalized outreach email stored internally.",
        ),
        ToolPolicy(
            tool_name="send_email",
            allowed_roles=frozenset({AgentRole.DISPATCHER}),
            risk_level=RiskLevel.IRREVERSIBLE_EXTERNAL,
            requires_approval=True,
            inject_idempotency_key=True,
            approval_item_key="draft",
            approval_batch_key="drafts",
            max_calls_per_task=30,
            max_calls_per_run=30,
            description="Send an approved outreach email externally.",
        ),
    ]
    handlers = {
        "search_companies": _search_companies,
        "fetch_company_profile": _fetch_company_profile,
        "find_decision_maker": _find_decision_maker,
        "compose_email_draft": _compose_email_draft,
        "send_email": _send_email,
    }
    for policy in default_policies:
        final_policy = overrides.get(policy.tool_name, policy)
        if min_call_budget is not None and policy.tool_name not in overrides:
            final_policy = final_policy.model_copy(
                update={
                    "max_calls_per_task": max(final_policy.max_calls_per_task, min_call_budget),
                    "max_calls_per_run": max(final_policy.max_calls_per_run, min_call_budget * 2),
                }
            )
        registry.register(final_policy, handlers[policy.tool_name])
    return registry


class GuardedToolExecutor:
    """Enforces kill switch, permissions, caps, idempotency, and HITL approval at tool boundary."""

    def __init__(
        self,
        db: Database,
        registry: ToolRegistry,
        trace_logger: TraceLogger,
        *,
        max_steps_per_run: int = 200,
        tool_timeout_seconds: float | None = 60.0,
    ) -> None:
        self.db = db
        self.registry = registry
        self.trace_logger = trace_logger
        self.max_steps_per_run = max_steps_per_run
        self.tool_timeout_seconds = tool_timeout_seconds

    def execute(
        self,
        *,
        run_id: RunId,
        task_id: TaskId,
        agent_role: AgentRole,
        tool_name: str,
        args: dict[str, Any],
        idempotency_key: IdempotencyKey | None = None,
        runtime_kill_switch: bool = False,
        timeout_seconds: float | None = None,
    ) -> ToolExecutionResult:
        """Validate all boundary guardrails, execute or replay tool call, and audit to SQLite."""
        ks_enabled, ks_reason = get_kill_switch(self.db)
        if runtime_kill_switch or ks_enabled:
            reason = ks_reason or "Runtime kill switch enabled"
            self.trace_logger.emit(
                run_id=run_id,
                task_id=task_id,
                agent_role=agent_role,
                event_type=EventType.KILL_SWITCH_TRIGGERED,
                details={"tool_name": tool_name, "reason": reason},
            )
            raise KillSwitchActiveError(f"Execution halted by kill switch: {reason}")

        spec = self.registry.get(tool_name)
        policy = spec.policy

        if agent_role not in policy.allowed_roles:
            self.trace_logger.emit(
                run_id=run_id,
                task_id=task_id,
                agent_role=agent_role,
                event_type=EventType.TOOL_RESULT,
                details={
                    "tool_name": tool_name,
                    "blocked": True,
                    "reason": "role_permission_denied",
                },
            )
            raise ToolPermissionError(
                f"Role {agent_role.value!r} is not permitted to invoke {tool_name!r}"
            )

        args_for_hash = dict(args)
        args_for_hash.pop("idempotency_key", None)
        args_hash = compute_payload_digest(args_for_hash)
        # Derive a deterministic default key from (run_id, task_id, tool_name, args_hash)
        # so omitted idempotency_key still deduplicates identical retries/replays.
        effective_key = idempotency_key or IdempotencyKey(
            f"{run_id}:{task_id}:{tool_name}:{args_hash[:16]}"
        )

        replay = self._check_idempotency_replay(
            idempotency_key=effective_key,
            args_hash=args_hash,
            tool_name=tool_name,
        )
        if replay is not None:
            self.trace_logger.emit(
                run_id=run_id,
                task_id=task_id,
                agent_role=agent_role,
                event_type=EventType.TOOL_RESULT,
                details={
                    "tool_name": tool_name,
                    "replayed": True,
                    "idempotency_key": effective_key,
                },
            )
            return replay

        self._enforce_caps(run_id=run_id, task_id=task_id, policy=policy)

        if policy.requires_approval:
            self._verify_human_approval(
                run_id=run_id,
                task_id=task_id,
                policy=policy,
                args=args_for_hash,
            )

        concurrent_replay = self._claim_intent_or_replay(
            idempotency_key=effective_key,
            run_id=run_id,
            task_id=task_id,
            agent_role=agent_role,
            tool_name=tool_name,
            risk_level=policy.risk_level,
            args_hash=args_hash,
        )
        if concurrent_replay is not None:
            self.trace_logger.emit(
                run_id=run_id,
                task_id=task_id,
                agent_role=agent_role,
                event_type=EventType.TOOL_RESULT,
                details={
                    "tool_name": tool_name,
                    "replayed": True,
                    "idempotency_key": effective_key,
                },
            )
            return concurrent_replay

        self.trace_logger.emit(
            run_id=run_id,
            task_id=task_id,
            agent_role=agent_role,
            event_type=EventType.TOOL_CALL,
            details={
                "tool_name": tool_name,
                "risk_level": policy.risk_level.value,
                "idempotency_key": effective_key,
                "args_hash": args_hash,
            },
        )

        handler_args = dict(args)
        if policy.inject_idempotency_key:
            handler_args["idempotency_key"] = effective_key
        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.tool_timeout_seconds
        )
        try:
            if effective_timeout is not None and effective_timeout > 0:
                pool = ThreadPoolExecutor(max_workers=1)
                future = pool.submit(spec.handler, handler_args)
                try:
                    raw_output = future.result(timeout=effective_timeout)
                except FuturesTimeoutError as exc:
                    future.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise ToolTimeoutError(
                        f"Tool '{tool_name}' exceeded timeout of {effective_timeout}s."
                    ) from exc
                else:
                    pool.shutdown(wait=False)
            else:
                raw_output = spec.handler(handler_args)
        except Exception as exc:
            self._mark_failed(effective_key, str(exc))
            raise

        usage_raw = raw_output.pop("usage", None)
        usage = ProviderUsage.model_validate(usage_raw) if usage_raw is not None else None
        self._mark_completed(effective_key, raw_output)

        self.trace_logger.emit(
            run_id=run_id,
            task_id=task_id,
            agent_role=agent_role,
            event_type=EventType.TOOL_RESULT,
            details={
                "tool_name": tool_name,
                "replayed": False,
                "idempotency_key": effective_key,
                "usage": usage.model_dump(mode="json") if usage else None,
            },
        )

        return ToolExecutionResult(
            tool_name=tool_name,
            output=raw_output,
            replayed=False,
            idempotency_key=effective_key,
            usage=usage,
        )

    def _claim_intent_or_replay(
        self,
        *,
        idempotency_key: IdempotencyKey,
        run_id: RunId,
        task_id: TaskId,
        agent_role: AgentRole,
        tool_name: str,
        risk_level: RiskLevel,
        args_hash: str,
    ) -> ToolExecutionResult | None:
        now_iso = utc_now().isoformat()
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT tool_name, args_hash, status, result_json
                FROM tool_executions
                WHERE idempotency_key = ?;
                """,
                (idempotency_key,),
            ).fetchone()
            if row is not None:
                replay = self._evaluate_existing_execution(
                    row=row,
                    idempotency_key=idempotency_key,
                    args_hash=args_hash,
                    tool_name=tool_name,
                )
                if replay is not None:
                    return replay
                conn.execute(
                    """
                    UPDATE tool_executions
                    SET status = 'intent',
                        error_message = NULL,
                        started_at = ?,
                        completed_at = NULL
                    WHERE idempotency_key = ? AND status = 'failed';
                    """,
                    (now_iso, idempotency_key),
                )
                return None

            conn.execute(
                """
                INSERT INTO tool_executions (
                    idempotency_key, run_id, task_id, agent_role, tool_name,
                    risk_level, args_hash, status, result_json, error_message,
                    created_at, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'intent', NULL, NULL, ?, ?, NULL);
                """,
                (
                    idempotency_key,
                    run_id,
                    task_id,
                    agent_role.value,
                    tool_name,
                    risk_level.value,
                    args_hash,
                    now_iso,
                    now_iso,
                ),
            )
        return None

    def _mark_completed(self, idempotency_key: IdempotencyKey, raw_output: dict[str, Any]) -> None:
        now_iso = utc_now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE tool_executions
                SET status = 'completed',
                    result_json = ?,
                    error_message = NULL,
                    completed_at = ?
                WHERE idempotency_key = ?;
                """,
                (json.dumps(raw_output, sort_keys=True), now_iso, idempotency_key),
            )

    def _mark_failed(self, idempotency_key: IdempotencyKey, error_message: str) -> None:
        now_iso = utc_now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE tool_executions
                SET status = 'failed',
                    error_message = ?,
                    completed_at = ?
                WHERE idempotency_key = ?;
                """,
                (error_message, now_iso, idempotency_key),
            )

    def _evaluate_existing_execution(
        self,
        *,
        row: Any,
        idempotency_key: IdempotencyKey,
        args_hash: str,
        tool_name: str,
    ) -> ToolExecutionResult | None:
        if row["tool_name"] != tool_name or row["args_hash"] != args_hash:
            raise GuardrailError(
                f"Idempotency key {idempotency_key!r} conflicts with existing execution payload"
            )
        if row["status"] == "intent":
            raise IdempotencyOutcomeUnknownError(
                f"Idempotency key {idempotency_key!r} has status='intent' without completion "
                "(unknown outcome; refusing to re-execute)"
            )
        if row["status"] not in ("completed", "succeeded"):
            return None
        cached_output = json.loads(row["result_json"])
        for value in cached_output.values():
            if isinstance(value, dict) and value.get("status") == "sent":
                value["status"] = "replayed"
        return ToolExecutionResult(
            tool_name=tool_name,
            output=cached_output,
            replayed=True,
            idempotency_key=idempotency_key,
            usage=None,
        )

    def _check_idempotency_replay(
        self,
        *,
        idempotency_key: IdempotencyKey,
        args_hash: str,
        tool_name: str,
    ) -> ToolExecutionResult | None:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT tool_name, args_hash, status, result_json
                FROM tool_executions
                WHERE idempotency_key = ?;
                """,
                (idempotency_key,),
            ).fetchone()
        if row is None:
            return None
        return self._evaluate_existing_execution(
            row=row,
            idempotency_key=idempotency_key,
            args_hash=args_hash,
            tool_name=tool_name,
        )

    def _enforce_caps(self, *, run_id: RunId, task_id: TaskId, policy: ToolPolicy) -> None:
        with self.db.connect() as conn:
            task_calls = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM tool_executions
                    WHERE run_id = ? AND task_id = ? AND tool_name = ?
                      AND status IN ('completed', 'succeeded');
                    """,
                    (run_id, task_id, policy.tool_name),
                ).fetchone()[0]
            )
            run_tool_calls = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM tool_executions
                    WHERE run_id = ? AND tool_name = ?
                      AND status IN ('completed', 'succeeded');
                    """,
                    (run_id, policy.tool_name),
                ).fetchone()[0]
            )
            run_total_calls = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM tool_executions
                    WHERE run_id = ? AND status IN ('completed', 'succeeded');
                    """,
                    (run_id,),
                ).fetchone()[0]
            )

        if task_calls >= policy.max_calls_per_task:
            raise ToolCapExceededError(
                f"Per-task cap reached for {policy.tool_name!r} "
                f"({task_calls}/{policy.max_calls_per_task})"
            )
        if run_tool_calls >= policy.max_calls_per_run:
            raise ToolCapExceededError(
                f"Per-run cap reached for {policy.tool_name!r} "
                f"({run_tool_calls}/{policy.max_calls_per_run})"
            )
        if run_total_calls >= self.max_steps_per_run:
            raise ToolCapExceededError(
                f"Per-run step budget exhausted ({run_total_calls}/{self.max_steps_per_run})"
            )

    def _verify_human_approval(
        self,
        *,
        run_id: RunId,
        task_id: TaskId,
        policy: ToolPolicy,
        args: dict[str, Any],
    ) -> None:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT d.action, d.payload_digest AS decision_digest,
                       g.payload_digest AS gate_digest, g.proposed_action_json
                FROM human_decisions d
                JOIN human_gates g ON g.gate_id = d.gate_id
                WHERE d.run_id = ?
                  AND d.task_id = ?
                  AND d.action = ?
                  AND g.status = 'resolved'
                ORDER BY d.decided_at DESC
                LIMIT 1;
                """,
                (run_id, task_id, HumanAction.APPROVE.value),
            ).fetchone()

        if row is None:
            raise ApprovalRequiredError(
                f"Tool {policy.tool_name!r} requires persisted HumanDecision(approve) "
                f"for run={run_id}, task={task_id}"
            )

        proposed_action = json.loads(row["proposed_action_json"])
        recomputed_gate_digest = compute_payload_digest(proposed_action)
        if (
            row["decision_digest"] != row["gate_digest"]
            or row["decision_digest"] != recomputed_gate_digest
        ):
            raise ApprovalRequiredError(
                f"Approval payload digest integrity check failed for run={run_id}, task={task_id}"
            )

        candidate = (
            args[policy.approval_item_key]
            if policy.approval_item_key and policy.approval_item_key in args
            else args
        )
        candidate_digest = compute_payload_digest(candidate)
        batch_key = policy.approval_batch_key
        if batch_key and isinstance(proposed_action.get(batch_key), list):
            approved_item_digests = {
                compute_payload_digest(item) for item in proposed_action[batch_key]
            }
            if candidate_digest not in approved_item_digests:
                raise ApprovalRequiredError(
                    f"Payload for {policy.tool_name!r} does not match approved batch hash"
                )
            return

        if (
            candidate_digest != row["decision_digest"]
            and compute_payload_digest(args) != row["decision_digest"]
        ):
            raise ApprovalRequiredError(
                f"Payload digest {candidate_digest} does not match approved digest "
                f"{row['decision_digest']}"
            )
