from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent_orchestrator.agents import AGENT_REGISTRY, AgentContext, ReadOnlyMemoryContext
from agent_orchestrator.db import Database
from agent_orchestrator.email_sender import EmailSender
from agent_orchestrator.hitl import HITLGateManager
from agent_orchestrator.memory import (
    EpisodicMemory,
    EpisodicRecord,
    LongTermMemory,
    ShortTermMemory,
)
from agent_orchestrator.observability import MetricsAggregator, TraceLogger
from agent_orchestrator.providers import (
    DeterministicOfflineProvider,
    LeadSource,
    ProviderError,
    build_provider,
)
from agent_orchestrator.state_machine import compute_run_status, transition_task
from agent_orchestrator.tools import (
    ApprovalRequiredError,
    GuardedToolExecutor,
    KillSwitchActiveError,
    ToolCapExceededError,
    ToolPermissionError,
    UnknownToolError,
    build_default_registry,
    get_kill_switch,
)
from agent_orchestrator.types import (
    AgentRole,
    CampaignBrief,
    DomainName,
    EmailDraft,
    EnrichedLead,
    EventType,
    FaultSpec,
    QualifiedLead,
    RunId,
    RunState,
    RunStatus,
    SentReceipt,
    TaskId,
    TaskNode,
    TaskStatus,
    ToolPolicy,
    compute_payload_digest,
    new_run_id,
    utc_now,
)

RETRY_BACKOFF_SECONDS: tuple[float, ...] = (0.5, 1.0)


class Supervisor:
    """Plans, executes, checkpoints, and resumes the 20-lead batched orchestration DAG."""

    def __init__(
        self,
        db: Database | Path | str,
        traces_dir: Path | str,
        *,
        fault_specs: Sequence[FaultSpec] | dict[TaskId, FaultSpec] | None = None,
        max_steps_per_run: int = 200,
        max_retries: int = 2,
        policy_overrides: dict[str, ToolPolicy] | None = None,
        provider: DeterministicOfflineProvider | None = None,
        lead_source: LeadSource | None = None,
        campaign_brief: CampaignBrief | None = None,
        email_sender: EmailSender | None = None,
        exclude_recalled_domains: bool = True,
    ) -> None:
        self.db = db if isinstance(db, Database) else Database(db)
        self.trace_logger = TraceLogger(self.db, traces_dir)
        self.short_term = ShortTermMemory(self.db)
        self.episodic = EpisodicMemory(self.db)
        self.long_term = LongTermMemory(self.db)
        self.metrics = MetricsAggregator(self.db)
        self.exclude_recalled_domains = exclude_recalled_domains
        self.provider = provider or build_provider(
            fault_specs=fault_specs,
            lead_source=lead_source,
            campaign_brief=campaign_brief,
            email_sender=email_sender,
        )
        lead_count = len(self.provider.lead_source.list_records())
        call_budget = (
            max(50, lead_count + 10) if lead_source is not None and lead_count > 20 else None
        )
        self.registry = build_default_registry(
            self.provider,
            policy_overrides=policy_overrides,
            min_call_budget=call_budget,
        )
        self.executor = GuardedToolExecutor(
            self.db,
            self.registry,
            self.trace_logger,
            max_steps_per_run=max_steps_per_run,
        )
        self.hitl = HITLGateManager(self.db, self.short_term, self.trace_logger)
        self.default_max_steps_per_run = max_steps_per_run
        self.default_max_retries = max_retries
        self._last_task_failure: dict[tuple[RunId, TaskId], tuple[str, str, str]] = {}

    def start_run(
        self,
        goal: str,
        *,
        run_id: RunId | None = None,
        max_steps_per_run: int | None = None,
        max_retries: int | None = None,
    ) -> RunState:
        """Create a new RunState with recalled memory and execute until pause or completion."""
        rid = run_id or new_run_id()
        retries = self.default_max_retries if max_retries is None else max_retries
        step_cap = (
            self.default_max_steps_per_run if max_steps_per_run is None else max_steps_per_run
        )
        self.executor.max_steps_per_run = step_cap

        ks_enabled, ks_reason = get_kill_switch(self.db)
        if ks_enabled:
            aborted = self._build_initial_state(
                run_id=rid,
                goal=goal,
                max_steps_per_run=step_cap,
                max_retries=retries,
                recalled_domains=[],
                recalled_insights=[],
            ).model_copy(
                update={
                    "status": RunStatus.ABORTED,
                    "kill_switch_halted": True,
                    "error_message": f"Halted by persistent kill switch: {ks_reason}",
                    "completed_at": utc_now(),
                }
            )
            self.short_term.save_checkpoint(aborted)
            self.trace_logger.emit(
                run_id=rid,
                agent_role=AgentRole.SUPERVISOR,
                event_type=EventType.KILL_SWITCH_TRIGGERED,
                details={"reason": ks_reason},
            )
            self.trace_logger.emit(
                run_id=rid,
                agent_role=AgentRole.SUPERVISOR,
                event_type=EventType.RUN_FINISHED,
                details={"status": RunStatus.ABORTED.value, "reason": ks_reason},
            )
            return aborted

        prior_episodes = self.episodic.recall_recent(goal, limit=5)
        if self.exclude_recalled_domains:
            episodic_domains = self.episodic.list_contacted_domains()
            registry_domains = self.long_term.list_contacted_domains()
            recalled_domains = sorted(set(episodic_domains) | set(registry_domains))
        else:
            recalled_domains = []

        semantic_hits = self.long_term.search(
            goal,
            top_k=5,
            namespace="industry_insight",
        )
        lead_memory_hits = self.long_term.search(
            goal,
            top_k=5,
            namespace="contacted_lead",
        )
        recalled_insights: list[str] = []
        for hit in semantic_hits:
            if hit.content not in recalled_insights:
                recalled_insights.append(hit.content)
        for ep in prior_episodes:
            for insight in ep.insights:
                if insight not in recalled_insights:
                    recalled_insights.append(insight)

        state = self._build_initial_state(
            run_id=rid,
            goal=goal,
            max_steps_per_run=step_cap,
            max_retries=retries,
            recalled_domains=recalled_domains,
            recalled_insights=recalled_insights[:5],
        )
        self.short_term.save_checkpoint(state)

        self.trace_logger.emit(
            run_id=rid,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.SUPERVISOR_PLAN,
            details={
                "goal": goal,
                "task_order": list(state.task_order),
                "batch_target_leads": 20,
            },
        )
        self.trace_logger.emit(
            run_id=rid,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.MEMORY_RECALL,
            details={
                "episodic_runs_recalled": [ep.run_id for ep in prior_episodes],
                "excluded_domains_count": len(recalled_domains),
                "excluded_domains": recalled_domains,
                "semantic_hits": [
                    {"memory_id": h.memory_id, "score": h.score, "content": h.content}
                    for h in semantic_hits
                ],
                "lead_memory_hits": [
                    {
                        "memory_id": h.memory_id,
                        "domain": h.domain,
                        "score": h.score,
                        "content": h.content,
                    }
                    for h in lead_memory_hits
                ],
                "recalled_insights": state.recalled_insights,
            },
        )
        return self._execute_loop(state)

    def resume_run(self, run_id: RunId) -> RunState:
        """Resume an existing run from its latest Tier 1 checkpoint."""
        state = self.short_term.load_checkpoint(run_id)
        if state is None:
            raise KeyError(f"Run {run_id!r} not found")

        self.executor.max_steps_per_run = state.max_steps_per_run
        if state.status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.ABORTED}:
            return state
        if state.status == RunStatus.AWAITING_HUMAN:
            return state

        return self._execute_loop(state)

    def _build_initial_state(
        self,
        *,
        run_id: RunId,
        goal: str,
        max_steps_per_run: int,
        max_retries: int,
        recalled_domains: list[DomainName],
        recalled_insights: list[str],
    ) -> RunState:
        t_res1 = TaskId("research_batch_1")
        t_res2 = TaskId("research_batch_2")
        t_enr1 = TaskId("enrich_batch_1")
        t_enr2 = TaskId("enrich_batch_2")
        t_draft = TaskId("draft_emails")
        t_send = TaskId("send_outreach")

        target_a = (
            max(1, len(self.provider.lead_source.list_records(partition="A")))
            if not self.exclude_recalled_domains
            else 10
        )
        target_b = (
            max(1, len(self.provider.lead_source.list_records(partition="B")))
            if not self.exclude_recalled_domains
            else 10
        )

        tasks = {
            t_res1: TaskNode(
                task_id=t_res1,
                name="Research B2B Leads Batch 1",
                role=AgentRole.RESEARCH,
                max_retries=max_retries,
                input_payload={
                    "query": f"{goal} cloud infrastructure devtools",
                    "partition": "A",
                    "target_count": target_a,
                },
            ),
            t_res2: TaskNode(
                task_id=t_res2,
                name="Research B2B Leads Batch 2",
                role=AgentRole.RESEARCH,
                max_retries=max_retries,
                input_payload={
                    "query": f"{goal} fintech healthtech supply chain",
                    "partition": "B",
                    "target_count": target_b,
                },
            ),
            t_enr1: TaskNode(
                task_id=t_enr1,
                name="Enrich Leads 1-10",
                role=AgentRole.ENRICHMENT,
                depends_on=[t_res1, t_res2],
                max_retries=max_retries,
            ),
            t_enr2: TaskNode(
                task_id=t_enr2,
                name="Enrich Leads 11-20",
                role=AgentRole.ENRICHMENT,
                depends_on=[t_res1, t_res2],
                max_retries=max_retries,
            ),
            t_draft: TaskNode(
                task_id=t_draft,
                name="Draft 20 Outreach Emails",
                role=AgentRole.DRAFTING,
                depends_on=[t_enr1, t_enr2],
                max_retries=max_retries,
            ),
            t_send: TaskNode(
                task_id=t_send,
                name="Send 20 Approved Outreach Emails",
                role=AgentRole.DISPATCHER,
                depends_on=[t_draft],
                requires_approval=True,
                max_retries=max_retries,
            ),
        }
        return RunState(
            run_id=run_id,
            goal=goal,
            status=RunStatus.CREATED,
            tasks=tasks,
            task_order=[t_res1, t_res2, t_enr1, t_enr2, t_draft, t_send],
            recalled_domains=recalled_domains,
            recalled_insights=recalled_insights,
            max_steps_per_run=max_steps_per_run,
        )

    def _execute_loop(self, state: RunState) -> RunState:
        current = state
        while True:
            ks_enabled, ks_reason = get_kill_switch(self.db)
            if ks_enabled:
                return self._halt_on_kill_switch(current, ks_reason)

            current = self._prepare_downstream_batches(current)
            if current.status in {RunStatus.FAILED, RunStatus.ABORTED}:
                return current
            ready_task = self._next_ready_task(current)

            if ready_task is None:
                status = compute_run_status(current)
                if status == RunStatus.COMPLETED:
                    return self._finalize_completed_run(current)
                finalized = current.model_copy(
                    update={"status": status, "updated_at": utc_now()}
                )
                self.short_term.save_checkpoint(finalized)
                return finalized

            if current.steps_taken >= current.max_steps_per_run:
                return self._abort_on_step_cap(current)

            if ready_task.requires_approval and ready_task.status == TaskStatus.PENDING:
                drafts = ready_task.input_payload.get("drafts", [])
                proposed_action = {
                    "task_id": ready_task.task_id,
                    "tool": "send_email",
                    "draft_count": len(drafts),
                    "drafts": drafts,
                }
                digest = compute_payload_digest(proposed_action)
                if not self.hitl.has_valid_approval(current.run_id, ready_task.task_id, digest):
                    current, _gate = self.hitl.open_irreversible_gate(
                        current,
                        ready_task.task_id,
                        proposed_action,
                        summary=(
                            f"Approve external dispatch of {len(drafts)} outreach emails "
                            f"for run {current.run_id}"
                        ),
                    )
                    return current

            current = self._run_single_task(current, ready_task.task_id)
            if current.status in {
                RunStatus.AWAITING_HUMAN,
                RunStatus.FAILED,
                RunStatus.ABORTED,
            }:
                return current

    def _next_ready_task(self, state: RunState) -> TaskNode | None:
        for task_id in state.task_order:
            task = state.tasks[task_id]
            if task.status not in {TaskStatus.PENDING, TaskStatus.RETRYING}:
                continue
            if all(state.tasks[dep].status == TaskStatus.COMPLETED for dep in task.depends_on):
                return task
        return None

    def _prepare_downstream_batches(self, state: RunState) -> RunState:
        tasks = dict(state.tasks)
        changed = False

        res1 = tasks[TaskId("research_batch_1")]
        res2 = tasks[TaskId("research_batch_2")]
        enr1 = tasks[TaskId("enrich_batch_1")]
        enr2 = tasks[TaskId("enrich_batch_2")]

        if (
            res1.status == TaskStatus.COMPLETED
            and res2.status == TaskStatus.COMPLETED
            and enr1.status == TaskStatus.PENDING
            and not enr1.input_payload
        ):
            merged_leads = self._merge_and_dedupe_leads(
                res1.output_payload or {},
                res2.output_payload or {},
                excluded=set(state.recalled_domains),
            )
            if not merged_leads:
                self.trace_logger.emit(
                    run_id=state.run_id,
                    agent_role=AgentRole.SUPERVISOR,
                    event_type=EventType.AGENT_DECISION,
                    details={
                        "stage": "lead_merge_dedupe",
                        "merged_unique_leads": 0,
                        "enrich_batch_1_count": 0,
                        "enrich_batch_2_count": 0,
                        "excluded_domains_count": len(state.recalled_domains),
                        "halted": True,
                    },
                )
                if state.recalled_domains:
                    reason = (
                        "No uncontacted leads remaining after deduplication "
                        f"(0 leads; {len(state.recalled_domains)} previously contacted "
                        "domains excluded)."
                    )
                else:
                    reason = "No qualified leads returned by research batches (0 leads to enrich)."
                return self._fail_on_empty_yield(
                    state,
                    stage="lead_merge_dedupe",
                    reason=reason,
                )
            if self.exclude_recalled_domains and len(merged_leads) <= 20:
                batch1 = [lead.model_dump(mode="json") for lead in merged_leads[:10]]
                batch2 = [lead.model_dump(mode="json") for lead in merged_leads[10:20]]
            else:
                mid = (len(merged_leads) + 1) // 2
                batch1 = [lead.model_dump(mode="json") for lead in merged_leads[:mid]]
                batch2 = [lead.model_dump(mode="json") for lead in merged_leads[mid:]]
            tasks[enr1.task_id] = enr1.model_copy(update={"input_payload": {"leads": batch1}})
            tasks[enr2.task_id] = enr2.model_copy(update={"input_payload": {"leads": batch2}})
            changed = True
            self.trace_logger.emit(
                run_id=state.run_id,
                agent_role=AgentRole.SUPERVISOR,
                event_type=EventType.AGENT_DECISION,
                details={
                    "stage": "lead_merge_dedupe",
                    "merged_unique_leads": len(merged_leads),
                    "enrich_batch_1_count": len(batch1),
                    "enrich_batch_2_count": len(batch2),
                },
            )

        enr1 = tasks[TaskId("enrich_batch_1")]
        enr2 = tasks[TaskId("enrich_batch_2")]
        draft_task = tasks[TaskId("draft_emails")]
        if (
            enr1.status == TaskStatus.COMPLETED
            and enr2.status == TaskStatus.COMPLETED
            and draft_task.status == TaskStatus.PENDING
            and not draft_task.input_payload
        ):
            enriched = self._merge_enriched_leads(
                enr1.output_payload or {},
                enr2.output_payload or {},
            )
            if not enriched:
                self.trace_logger.emit(
                    run_id=state.run_id,
                    agent_role=AgentRole.SUPERVISOR,
                    event_type=EventType.AGENT_DECISION,
                    details={
                        "stage": "enrichment_merge",
                        "enriched_leads_count": 0,
                        "halted": True,
                    },
                )
                return self._fail_on_empty_yield(
                    state,
                    stage="enrichment_merge",
                    reason="No enriched leads available to draft outreach emails (0 leads).",
                )
            tasks[draft_task.task_id] = draft_task.model_copy(
                update={
                    "input_payload": {
                        "enriched_leads": [item.model_dump(mode="json") for item in enriched]
                    }
                }
            )
            changed = True
            self.trace_logger.emit(
                run_id=state.run_id,
                agent_role=AgentRole.SUPERVISOR,
                event_type=EventType.AGENT_DECISION,
                details={
                    "stage": "enrichment_merge",
                    "enriched_leads_count": len(enriched),
                },
            )

        draft_task = tasks[TaskId("draft_emails")]
        send_task = tasks[TaskId("send_outreach")]
        if (
            draft_task.status == TaskStatus.COMPLETED
            and send_task.status == TaskStatus.PENDING
            and not send_task.input_payload
        ):
            raw_drafts = (draft_task.output_payload or {}).get("drafts", [])
            validated_drafts = [
                EmailDraft.model_validate(item).model_dump(mode="json") for item in raw_drafts
            ]
            if not validated_drafts:
                return self._fail_on_empty_yield(
                    state,
                    stage="draft_merge",
                    reason="No email drafts generated (0 drafts to send).",
                )
            tasks[send_task.task_id] = send_task.model_copy(
                update={"input_payload": {"drafts": validated_drafts}}
            )
            changed = True

        if not changed:
            return state
        next_state = state.model_copy(update={"tasks": tasks, "updated_at": utc_now()})
        self.short_term.save_checkpoint(next_state)
        return next_state

    def _merge_and_dedupe_leads(
        self,
        out1: dict[str, Any],
        out2: dict[str, Any],
        *,
        excluded: set[DomainName],
    ) -> list[QualifiedLead]:
        seen: set[DomainName] = set()
        merged: list[QualifiedLead] = []
        for raw in [*out1.get("leads", []), *out2.get("leads", [])]:
            lead = QualifiedLead.model_validate(raw)
            if lead.domain in excluded or lead.domain in seen:
                continue
            seen.add(lead.domain)
            merged.append(lead)
        return merged

    def _merge_enriched_leads(
        self,
        out1: dict[str, Any],
        out2: dict[str, Any],
    ) -> list[EnrichedLead]:
        seen: set[DomainName] = set()
        merged: list[EnrichedLead] = []
        for raw in [*out1.get("enriched_leads", []), *out2.get("enriched_leads", [])]:
            lead = EnrichedLead.model_validate(raw)
            if lead.domain in seen:
                continue
            seen.add(lead.domain)
            merged.append(lead)
        return merged

    def _run_single_task(self, state: RunState, task_id: TaskId) -> RunState:
        prev_task = state.tasks[task_id]
        running_task = transition_task(prev_task, TaskStatus.RUNNING)
        state = self._update_task_and_checkpoint(
            state,
            running_task,
            from_status=prev_task.status,
            step_delta=1,
        )

        agent = AGENT_REGISTRY[running_task.role]
        ctx = AgentContext(
            run_id=state.run_id,
            task_id=running_task.task_id,
            attempt=running_task.attempt,
            input_payload=copy.deepcopy(running_task.input_payload),
            memory=ReadOnlyMemoryContext(
                recalled_domains=tuple(state.recalled_domains),
                recalled_insights=tuple(state.recalled_insights),
            ),
            executor=self.executor,
            provider=self.provider,
            trace_logger=self.trace_logger,
        )

        input_digest = compute_payload_digest(running_task.input_payload)
        attempt_started = time.perf_counter()
        try:
            result = agent.run(ctx)
        except KillSwitchActiveError as exc:
            self._last_task_failure.pop((state.run_id, task_id), None)
            return self._halt_on_kill_switch(state, str(exc))
        except (
            ToolPermissionError,
            ToolCapExceededError,
            ApprovalRequiredError,
            UnknownToolError,
        ) as exc:
            self._last_task_failure.pop((state.run_id, task_id), None)
            return self._fail_task_non_retryable(state, running_task, attempt_started, str(exc))
        except ProviderError as exc:
            if not exc.retryable:
                self._last_task_failure.pop((state.run_id, task_id), None)
                return self._fail_task_non_retryable(state, running_task, attempt_started, str(exc))
            return self._handle_retryable_failure(
                state,
                running_task,
                attempt_started,
                exc,
                input_digest=input_digest,
            )
        except Exception as exc:
            return self._handle_retryable_failure(
                state,
                running_task,
                attempt_started,
                exc,
                input_digest=input_digest,
            )

        self._last_task_failure.pop((state.run_id, task_id), None)
        completed_base = transition_task(
            running_task,
            TaskStatus.COMPLETED,
            output_payload=result.output_payload,
        )
        completed_task = completed_base.model_copy(
            update={
                "tokens_in": running_task.tokens_in + result.tokens_in,
                "tokens_out": running_task.tokens_out + result.tokens_out,
                "cost_usd": round(running_task.cost_usd + result.cost_usd, 6),
                "latency_ms": round(running_task.latency_ms + result.latency_ms, 3),
            }
        )
        return self._update_task_and_checkpoint(
            state,
            completed_task,
            from_status=running_task.status,
        )

    def _previous_retry_failure(
        self,
        run_id: RunId,
        task_id: TaskId,
        running_task: TaskNode,
    ) -> tuple[str, str, str] | None:
        key = (run_id, task_id)
        if key in self._last_task_failure:
            return self._last_task_failure[key]
        if running_task.retries_used <= 0:
            return None
        for event in reversed(self.trace_logger.read_trace(run_id)):
            if event.task_id != task_id:
                continue
            if event.event_type in {EventType.HITL_RESUMED, EventType.HITL_PAUSED}:
                return None
            if event.event_type == EventType.RETRY_SCHEDULED:
                err_type = event.details.get("error_type")
                err_msg = event.details.get("error")
                in_digest = event.details.get("input_digest")
                if (
                    isinstance(err_type, str)
                    and isinstance(err_msg, str)
                    and isinstance(in_digest, str)
                ):
                    return (err_type, err_msg, in_digest)
                return None
        return None

    def _fail_task_non_retryable(
        self,
        state: RunState,
        running_task: TaskNode,
        attempt_started: float,
        error_msg: str,
    ) -> RunState:
        attempt_latency_ms = round((time.perf_counter() - attempt_started) * 1000.0, 4)
        failed_task = transition_task(
            running_task,
            TaskStatus.FAILED,
            last_error=error_msg,
        ).model_copy(
            update={"latency_ms": round(running_task.latency_ms + attempt_latency_ms, 3)}
        )
        next_state = self._update_task_and_checkpoint(
            state,
            failed_task,
            from_status=running_task.status,
            error_message=error_msg,
        )
        self.trace_logger.emit(
            run_id=next_state.run_id,
            task_id=running_task.task_id,
            agent_role=running_task.role,
            event_type=EventType.RUN_FINISHED,
            details={"status": next_state.status.value, "reason": error_msg},
        )
        return next_state

    def _handle_retryable_failure(
        self,
        state: RunState,
        running_task: TaskNode,
        attempt_started: float,
        exc: Exception,
        *,
        input_digest: str,
    ) -> RunState:
        attempt_latency_ms = round((time.perf_counter() - attempt_started) * 1000.0, 4)
        error_type = type(exc).__name__
        error_msg = str(exc)
        current_sig = (error_type, error_msg, input_digest)
        prev_sig = self._previous_retry_failure(state.run_id, running_task.task_id, running_task)
        # HTTP 429 rate limits are expected to repeat identically until backoff elapses;
        # short-circuiting them after 1 retry would defeat RETRY_BACKOFF_SECONDS.
        is_rate_limit_429 = isinstance(exc, ProviderError) and exc.status_code == 429
        repeated_identical = (
            not is_rate_limit_429 and prev_sig is not None and prev_sig == current_sig
        )

        if running_task.retries_used < running_task.max_retries and not repeated_identical:
            self._last_task_failure[(state.run_id, running_task.task_id)] = current_sig
            retrying_task = transition_task(
                running_task,
                TaskStatus.RETRYING,
                last_error=error_msg,
            ).model_copy(
                update={"latency_ms": round(running_task.latency_ms + attempt_latency_ms, 3)}
            )
            next_state = self._update_task_and_checkpoint(
                state,
                retrying_task,
                from_status=running_task.status,
            )
            backoff_idx = min(retrying_task.retries_used - 1, len(RETRY_BACKOFF_SECONDS) - 1)
            backoff_s = RETRY_BACKOFF_SECONDS[backoff_idx]
            self.trace_logger.emit(
                run_id=next_state.run_id,
                task_id=running_task.task_id,
                agent_role=running_task.role,
                event_type=EventType.RETRY_SCHEDULED,
                details={
                    "attempt": retrying_task.attempt,
                    "retries_used": retrying_task.retries_used,
                    "max_retries": retrying_task.max_retries,
                    "backoff_seconds": backoff_s,
                    "latency_ms": attempt_latency_ms,
                    "error_type": error_type,
                    "error": error_msg,
                    "input_digest": input_digest,
                },
            )
            time.sleep(backoff_s)
            return next_state

        self._last_task_failure.pop((state.run_id, running_task.task_id), None)
        gate_error = error_msg
        if repeated_identical:
            gate_error = (
                f"Short-circuited after repeated identical failure ({error_type}): {error_msg}"
            )
            self.trace_logger.emit(
                run_id=state.run_id,
                task_id=running_task.task_id,
                agent_role=running_task.role,
                event_type=EventType.AGENT_DECISION,
                details={
                    "stage": "retry_short_circuit",
                    "attempt": running_task.attempt,
                    "retries_used": running_task.retries_used,
                    "max_retries": running_task.max_retries,
                    "error_type": error_type,
                    "error": error_msg,
                    "input_digest": input_digest,
                },
            )

        state_with_latency = state.model_copy(
            update={
                "tasks": {
                    **state.tasks,
                    running_task.task_id: running_task.model_copy(
                        update={
                            "latency_ms": round(
                                running_task.latency_ms + attempt_latency_ms, 3
                            )
                        }
                    ),
                }
            }
        )
        paused_state, _gate = self.hitl.open_retry_exhausted_gate(
            state_with_latency,
            running_task.task_id,
            last_error=gate_error,
        )
        return paused_state

    def _fail_on_empty_yield(
        self,
        state: RunState,
        *,
        stage: str,
        reason: str,
    ) -> RunState:
        now = utc_now()
        failed = state.model_copy(
            update={
                "status": RunStatus.FAILED,
                "error_message": reason,
                "updated_at": now,
                "completed_at": now,
            }
        )
        self.short_term.save_checkpoint(failed)
        self.trace_logger.emit(
            run_id=failed.run_id,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.RUN_FINISHED,
            details={
                "status": RunStatus.FAILED.value,
                "stage": stage,
                "reason": reason,
            },
        )
        return failed

    def _abort_on_step_cap(self, state: RunState) -> RunState:
        now = utc_now()
        reason = f"max_steps_per_run exceeded ({state.max_steps_per_run})"
        aborted = state.model_copy(
            update={
                "status": RunStatus.ABORTED,
                "error_message": reason,
                "updated_at": now,
                "completed_at": now,
            }
        )
        self.short_term.save_checkpoint(aborted)
        self.trace_logger.emit(
            run_id=aborted.run_id,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.RUN_FINISHED,
            details={
                "status": RunStatus.ABORTED.value,
                "reason": reason,
                "steps_taken": state.steps_taken,
                "max_steps_per_run": state.max_steps_per_run,
            },
        )
        return aborted

    def _update_task_and_checkpoint(
        self,
        state: RunState,
        updated_task: TaskNode,
        *,
        from_status: TaskStatus,
        step_delta: int = 0,
        error_message: str | None = None,
    ) -> RunState:
        now = utc_now()
        tasks = dict(state.tasks)
        tasks[updated_task.task_id] = updated_task
        draft = state.model_copy(
            update={
                "tasks": tasks,
                "steps_taken": state.steps_taken + step_delta,
                "error_message": error_message or state.error_message,
                "updated_at": now,
            }
        )
        next_status = compute_run_status(draft)
        is_terminal = next_status in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.ABORTED}
        next_state = draft.model_copy(
            update={
                "status": next_status,
                "completed_at": now if is_terminal else None,
            }
        )
        self.short_term.save_checkpoint(next_state)
        transition_details: dict[str, Any] = {
            "from_status": from_status.value,
            "to_status": updated_task.status.value,
            "attempt": updated_task.attempt,
            "retries_used": updated_task.retries_used,
        }
        if updated_task.status == TaskStatus.COMPLETED:
            transition_details.update(
                {
                    "tokens_in": updated_task.tokens_in,
                    "tokens_out": updated_task.tokens_out,
                    "cost_usd": updated_task.cost_usd,
                    "latency_ms": updated_task.latency_ms,
                }
            )
        self.trace_logger.emit(
            run_id=next_state.run_id,
            task_id=updated_task.task_id,
            agent_role=updated_task.role,
            event_type=EventType.STATE_TRANSITION,
            details=transition_details,
        )
        return next_state

    def _halt_on_kill_switch(self, state: RunState, reason: str) -> RunState:
        now = utc_now()
        halted = state.model_copy(
            update={
                "status": RunStatus.ABORTED,
                "kill_switch_halted": True,
                "error_message": f"Halted by kill switch: {reason}",
                "updated_at": now,
                "completed_at": now,
            }
        )
        self.short_term.save_checkpoint(halted)
        self.trace_logger.emit(
            run_id=halted.run_id,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.KILL_SWITCH_TRIGGERED,
            details={"reason": reason},
        )
        self.trace_logger.emit(
            run_id=halted.run_id,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.RUN_FINISHED,
            details={"status": RunStatus.ABORTED.value, "reason": reason},
        )
        return halted

    def _finalize_completed_run(self, state: RunState) -> RunState:
        now = utc_now()
        completed_state = state.model_copy(
            update={
                "status": RunStatus.COMPLETED,
                "updated_at": now,
                "completed_at": now,
            }
        )
        self.short_term.save_checkpoint(completed_state)

        enr1 = completed_state.tasks[TaskId("enrich_batch_1")].output_payload or {}
        enr2 = completed_state.tasks[TaskId("enrich_batch_2")].output_payload or {}
        enriched_leads = self._merge_enriched_leads(enr1, enr2)
        drafts = [
            EmailDraft.model_validate(item)
            for item in (completed_state.tasks[TaskId("draft_emails")].output_payload or {}).get(
                "drafts", []
            )
        ]
        receipts = [
            SentReceipt.model_validate(item)
            for item in (
                completed_state.tasks[TaskId("send_outreach")].output_payload or {}
            ).get("receipts", [])
        ]

        contacted_domains = sorted({receipt.domain for receipt in receipts})
        industries = sorted({lead.industry for lead in enriched_leads})
        insight = (
            f"Run {completed_state.run_id} contacted {len(contacted_domains)} B2B accounts across "
            f"{', '.join(industries[:4])}; tailored hooks around workflow reliability "
            f"and auditability."
        )

        for lead in enriched_leads:
            was_sent = any(r.domain == lead.domain for r in receipts)
            self.long_term.upsert_lead(
                lead,
                status="contacted" if was_sent else "enriched",
                run_id=completed_state.run_id,
                increment_contact=was_sent,
            )
            self.long_term.add_memory(
                f"{lead.company_name} ({lead.domain}) in {lead.industry}: "
                f"contacted {lead.decision_maker_name} ({lead.decision_maker_title}) "
                f"regarding {lead.personalization_hook}.",
                namespace="contacted_lead",
                domain=lead.domain,
                metadata={"run_id": completed_state.run_id, "industry": lead.industry},
            )

        insight_id = (
            self.long_term.add_memory(
                insight,
                namespace="industry_insight",
                metadata={
                    "run_id": completed_state.run_id,
                    "industries": industries,
                    "lead_count": len(enriched_leads),
                },
            )
            if insight.strip()
            else False
        )

        run_metrics = self.metrics.summarize(completed_state.run_id)
        episode = EpisodicRecord(
            run_id=completed_state.run_id,
            goal=completed_state.goal,
            status=RunStatus.COMPLETED,
            summary=(
                f"Qualified {len(enriched_leads)} leads, drafted {len(drafts)} emails, "
                f"dispatched {len(receipts)} approved emails."
            ),
            contacted_domains=contacted_domains,
            insights=[insight],
            lead_count=len(enriched_leads),
            drafts_count=len(drafts),
            sent_count=len(receipts),
            total_cost_usd=run_metrics.total_cost_usd,
        )
        self.episodic.record_run(episode)

        self.trace_logger.emit(
            run_id=completed_state.run_id,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.MEMORY_WRITE,
            details={
                "episodic_run_id": completed_state.run_id,
                "contacted_domains_count": len(contacted_domains),
                "insight_memory_id": insight_id,
            },
        )
        self.trace_logger.emit(
            run_id=completed_state.run_id,
            agent_role=AgentRole.SUPERVISOR,
            event_type=EventType.RUN_FINISHED,
            details={
                "status": RunStatus.COMPLETED.value,
                "leads": len(enriched_leads),
                "drafts": len(drafts),
                "sent": len(receipts),
                "total_cost_usd": run_metrics.total_cost_usd,
            },
        )
        return completed_state
