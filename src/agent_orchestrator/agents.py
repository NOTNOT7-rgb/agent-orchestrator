from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

from agent_orchestrator.observability import TraceLogger
from agent_orchestrator.providers import DeterministicOfflineProvider, ProviderUsage
from agent_orchestrator.tools import GuardedToolExecutor
from agent_orchestrator.types import (
    AgentRole,
    DomainName,
    EmailDraft,
    EnrichedLead,
    EventType,
    IdempotencyKey,
    QualifiedLead,
    RunId,
    SentReceipt,
    StrictModel,
    TaskId,
)


@dataclass(frozen=True)
class ReadOnlyMemoryContext:
    """Immutable snapshot of recalled memory handed to a specialist agent."""

    recalled_domains: tuple[DomainName, ...]
    recalled_insights: tuple[str, ...]


@dataclass(frozen=True)
class AgentContext:
    """Isolated execution context for one specialist task invocation."""

    run_id: RunId
    task_id: TaskId
    attempt: int
    input_payload: dict[str, Any]
    memory: ReadOnlyMemoryContext
    executor: GuardedToolExecutor
    provider: DeterministicOfflineProvider
    trace_logger: TraceLogger


class AgentResult(StrictModel):
    output_payload: dict[str, Any]
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float


def _accumulate_usage(usages: list[ProviderUsage], started: float) -> tuple[int, int, float, float]:
    tokens_in = sum(u.tokens_in for u in usages)
    tokens_out = sum(u.tokens_out for u in usages)
    cost_usd = round(sum(u.cost_usd for u in usages), 6)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
    return tokens_in, tokens_out, cost_usd, latency_ms


class BaseSpecialistAgent:
    role: AgentRole

    def run(self, context: AgentContext) -> AgentResult:
        raise NotImplementedError


class ResearchAgent(BaseSpecialistAgent):
    """Discovers and qualifies up to `target_count` B2B leads excluding recalled domains."""

    role = AgentRole.RESEARCH

    def run(self, context: AgentContext) -> AgentResult:
        started = time.perf_counter()
        payload = copy.deepcopy(context.input_payload)
        context.provider.check_fault(context.task_id, context.attempt)

        query = str(payload.get("query", "B2B SaaS platform"))
        partition = payload.get("partition")
        target_count = int(payload.get("target_count", 10))
        excluded = sorted(
            {
                *(str(d) for d in context.memory.recalled_domains),
                *payload.get("exclude_domains", []),
            }
        )

        search_res = context.executor.execute(
            run_id=context.run_id,
            task_id=context.task_id,
            agent_role=self.role,
            tool_name="search_companies",
            args={
                "query": query,
                "partition": partition,
                "exclude_domains": excluded,
                "limit": target_count,
            },
        )
        usages: list[ProviderUsage] = []
        if search_res.usage is not None:
            usages.append(search_res.usage)

        qualified: list[QualifiedLead] = []
        for raw_lead in search_res.output["leads"]:
            lead = QualifiedLead.model_validate(raw_lead)
            profile_res = context.executor.execute(
                run_id=context.run_id,
                task_id=context.task_id,
                agent_role=self.role,
                tool_name="fetch_company_profile",
                args={"domain": lead.domain},
            )
            if profile_res.usage is not None:
                usages.append(profile_res.usage)
            profile = profile_res.output["profile"]
            qualified.append(
                lead.model_copy(
                    update={
                        "fit_score": float(profile["fit_score"]),
                        "signals": list(profile["signals"]),
                        "source_url": str(profile["source_url"]),
                    }
                )
            )

        tokens_in, tokens_out, cost_usd, latency_ms = _accumulate_usage(usages, started)
        context.trace_logger.emit(
            run_id=context.run_id,
            task_id=context.task_id,
            agent_role=self.role,
            event_type=EventType.AGENT_DECISION,
            details={
                "partition": partition,
                "qualified_count": len(qualified),
                "excluded_recalled_count": len(context.memory.recalled_domains),
                "domains": [lead.domain for lead in qualified],
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
            },
        )
        return AgentResult(
            output_payload={"leads": [lead.model_dump(mode="json") for lead in qualified]},
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )


class EnrichmentAgent(BaseSpecialistAgent):
    """Enriches qualified leads with decision makers, pain points, and hooks."""

    role = AgentRole.ENRICHMENT

    def run(self, context: AgentContext) -> AgentResult:
        started = time.perf_counter()
        payload = copy.deepcopy(context.input_payload)
        context.provider.check_fault(context.task_id, context.attempt)

        leads = [QualifiedLead.model_validate(item) for item in payload.get("leads", [])]
        enriched: list[EnrichedLead] = []
        usages: list[ProviderUsage] = []

        for lead in leads:
            profile_res = context.executor.execute(
                run_id=context.run_id,
                task_id=context.task_id,
                agent_role=self.role,
                tool_name="fetch_company_profile",
                args={"domain": lead.domain},
            )
            if profile_res.usage is not None:
                usages.append(profile_res.usage)

            dm_res = context.executor.execute(
                run_id=context.run_id,
                task_id=context.task_id,
                agent_role=self.role,
                tool_name="find_decision_maker",
                args={"domain": lead.domain},
            )
            if dm_res.usage is not None:
                usages.append(dm_res.usage)

            profile = profile_res.output["profile"]
            contact = dm_res.output["contact"]
            enriched.append(
                EnrichedLead(
                    lead_id=lead.lead_id,
                    company_name=str(profile["company_name"]),
                    domain=lead.domain,
                    industry=str(profile["industry"]),
                    employee_count=int(profile["employee_count"]),
                    headquarters=str(profile["headquarters"]),
                    fit_score=float(profile["fit_score"]),
                    decision_maker_name=contact["decision_maker_name"],
                    decision_maker_title=contact["decision_maker_title"],
                    decision_maker_email=contact["decision_maker_email"],
                    linkedin_url=contact["linkedin_url"],
                    pain_points=list(profile["pain_points"]),
                    personalization_hook=str(profile["personalization_hook"]),
                    tech_stack=list(profile["tech_stack"]),
                )
            )

        tokens_in, tokens_out, cost_usd, latency_ms = _accumulate_usage(usages, started)
        context.trace_logger.emit(
            run_id=context.run_id,
            task_id=context.task_id,
            agent_role=self.role,
            event_type=EventType.AGENT_DECISION,
            details={
                "enriched_count": len(enriched),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
            },
        )
        return AgentResult(
            output_payload={
                "enriched_leads": [item.model_dump(mode="json") for item in enriched]
            },
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )


class DraftingAgent(BaseSpecialistAgent):
    """Writes personalized outreach email drafts incorporating recalled memory insights."""

    role = AgentRole.DRAFTING

    def run(self, context: AgentContext) -> AgentResult:
        started = time.perf_counter()
        payload = copy.deepcopy(context.input_payload)
        context.provider.check_fault(context.task_id, context.attempt)

        leads = [
            EnrichedLead.model_validate(item) for item in payload.get("enriched_leads", [])
        ]
        insights = list(context.memory.recalled_insights)
        drafts: list[EmailDraft] = []
        usages: list[ProviderUsage] = []

        for lead in leads:
            draft_res = context.executor.execute(
                run_id=context.run_id,
                task_id=context.task_id,
                agent_role=self.role,
                tool_name="compose_email_draft",
                args={
                    "lead": lead.model_dump(mode="json"),
                    "recalled_insights": insights,
                },
            )
            if draft_res.usage is not None:
                usages.append(draft_res.usage)
            drafts.append(EmailDraft.model_validate(draft_res.output["draft"]))

        tokens_in, tokens_out, cost_usd, latency_ms = _accumulate_usage(usages, started)
        context.trace_logger.emit(
            run_id=context.run_id,
            task_id=context.task_id,
            agent_role=self.role,
            event_type=EventType.AGENT_DECISION,
            details={
                "draft_count": len(drafts),
                "insights_used": len(insights),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
            },
        )
        return AgentResult(
            output_payload={"drafts": [draft.model_dump(mode="json") for draft in drafts]},
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )


class DispatchAgent(BaseSpecialistAgent):
    """Sends approved outreach emails idempotently through GuardedToolExecutor."""

    role = AgentRole.DISPATCHER

    def run(self, context: AgentContext) -> AgentResult:
        started = time.perf_counter()
        payload = copy.deepcopy(context.input_payload)
        context.provider.check_fault(context.task_id, context.attempt)

        drafts = [EmailDraft.model_validate(item) for item in payload.get("drafts", [])]
        receipts: list[SentReceipt] = []
        usages: list[ProviderUsage] = []

        for draft in drafts:
            ikey = IdempotencyKey(f"{context.run_id}:{context.task_id}:send_email:{draft.draft_id}")
            send_res = context.executor.execute(
                run_id=context.run_id,
                task_id=context.task_id,
                agent_role=self.role,
                tool_name="send_email",
                args={"draft": draft.model_dump(mode="json")},
                idempotency_key=ikey,
            )
            if send_res.usage is not None:
                usages.append(send_res.usage)
            receipts.append(SentReceipt.model_validate(send_res.output["receipt"]))

        tokens_in, tokens_out, cost_usd, latency_ms = _accumulate_usage(usages, started)
        context.trace_logger.emit(
            run_id=context.run_id,
            task_id=context.task_id,
            agent_role=self.role,
            event_type=EventType.AGENT_DECISION,
            details={
                "sent_count": len(receipts),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_usd": cost_usd,
                "latency_ms": latency_ms,
            },
        )
        return AgentResult(
            output_payload={
                "receipts": [receipt.model_dump(mode="json") for receipt in receipts]
            },
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )


AGENT_REGISTRY: dict[AgentRole, BaseSpecialistAgent] = {
    AgentRole.RESEARCH: ResearchAgent(),
    AgentRole.ENRICHMENT: EnrichmentAgent(),
    AgentRole.DRAFTING: DraftingAgent(),
    AgentRole.DISPATCHER: DispatchAgent(),
}
