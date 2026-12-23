from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field

from agent_orchestrator.db import Database
from agent_orchestrator.hitl import HITLGateManager
from agent_orchestrator.memory import ShortTermMemory
from agent_orchestrator.observability import TraceLogger
from agent_orchestrator.providers import (
    CampaignLeadSource,
    DeterministicOfflineProvider,
    ProviderConfigError,
    ProviderError,
    build_provider,
)
from agent_orchestrator.supervisor import Supervisor
from agent_orchestrator.types import (
    CampaignBrief,
    CampaignId,
    CampaignIdField,
    CampaignLeadInput,
    EmailDraft,
    EnrichedLead,
    GateReason,
    HumanAction,
    LeadId,
    RunId,
    RunState,
    RunStatus,
    SentReceipt,
    StrictModel,
    TaskId,
    TaskStatus,
    compute_payload_digest,
    new_campaign_id,
    normalize_domain,
    utc_now,
)
from agent_orchestrator.web.lead_importer import demo_campaign_leads
from agent_orchestrator.web.settings_store import AppSettings, SettingsStore


class CampaignError(RuntimeError):
    """Raised when a campaign action cannot proceed cleanly."""


class CampaignRecord(StrictModel):
    campaign_id: CampaignIdField
    name: str
    sender_name: str = ""
    sender_company: str = ""
    offer: str = ""
    tone: str = ""
    run_id: RunId | None = None
    selected_draft_ids: list[str] = Field(default_factory=list)
    skipped_count: int = 0
    approval_invalidated: bool = False
    last_error: str | None = None
    created_at: str
    updated_at: str


class SendSummary(StrictModel):
    delivery_mode: str
    sent_count: int
    replayed_count: int
    failed_count: int
    skipped_count: int
    receipts: list[SentReceipt] = Field(default_factory=list)
    run_status: RunStatus


def _friendly_error(raw: str | None) -> str:
    if not raw:
        return "Could not complete this step. Check Settings or try again."
    lowered = raw.lower()
    if "resend" in lowered and ("401" in lowered or "403" in lowered or "api key" in lowered):
        return "Your Resend API key was rejected — update it in Settings or switch to Dry run."
    if "smtp" in lowered and ("auth" in lowered or "password" in lowered or "login" in lowered):
        return "SMTP login failed — verify your username and password in Settings."
    if "401" in lowered or "403" in lowered or "api_key" in lowered or "api key" in lowered:
        return "Your AI API key was rejected — update it in Settings or switch to Offline mode."
    if "429" in lowered:
        return "Your provider rate-limited the request — wait a moment and try again."
    if "invalid json" in lowered or "missing expected fields" in lowered:
        return "The AI provider returned an unexpected format — try again or switch to Offline."
    return raw


class CampaignService:
    """Orchestrates human-friendly outreach campaigns over Supervisor and HITLGateManager."""

    def __init__(self, db: Database | Path | str, traces_dir: Path | str) -> None:
        self.db = db if isinstance(db, Database) else Database(db)
        self.traces_dir = Path(traces_dir)
        self.short_term = ShortTermMemory(self.db)
        self.trace_logger = TraceLogger(self.db, self.traces_dir)
        self.hitl = HITLGateManager(self.db, self.short_term, self.trace_logger)
        self.settings_store = SettingsStore(self.db)

    def create_campaign(self, name: str = "Outreach Campaign") -> CampaignRecord:
        cid = new_campaign_id()
        now_iso = utc_now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO campaigns (
                    campaign_id, name, sender_name, sender_company, offer, tone,
                    run_id, selected_draft_ids_json, skipped_count,
                    approval_invalidated, last_error, created_at, updated_at
                ) VALUES (?, ?, '', '', '', '', NULL, '[]', 0, 0, NULL, ?, ?);
                """,
                (cid, name, now_iso, now_iso),
            )
        loaded = self.get_campaign(cid)
        assert loaded is not None
        return loaded

    def get_campaign(self, campaign_id: CampaignId) -> CampaignRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM campaigns WHERE campaign_id = ?;",
                (campaign_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_campaign(row)

    def get_or_create_latest_campaign(self) -> CampaignRecord:
        campaigns = self.list_campaigns()
        if campaigns:
            return campaigns[0]
        return self.create_campaign()

    def list_campaigns(self) -> list[CampaignRecord]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM campaigns ORDER BY updated_at DESC;").fetchall()
        return [self._row_to_campaign(row) for row in rows]

    def _row_to_campaign(self, row: Any) -> CampaignRecord:
        return CampaignRecord(
            campaign_id=CampaignId(row["campaign_id"]),
            name=row["name"],
            sender_name=row["sender_name"],
            sender_company=row["sender_company"],
            offer=row["offer"],
            tone=row["tone"],
            run_id=RunId(row["run_id"]) if row["run_id"] else None,
            selected_draft_ids=json.loads(row["selected_draft_ids_json"]),
            skipped_count=int(row["skipped_count"]),
            approval_invalidated=bool(row["approval_invalidated"]),
            last_error=row["last_error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def save_leads(
        self,
        campaign_id: CampaignId,
        leads: list[CampaignLeadInput],
        *,
        is_demo: bool = False,
    ) -> list[CampaignLeadInput]:
        """Replace stored leads for a campaign in SQLite."""
        now_iso = utc_now().isoformat()
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM campaign_leads WHERE campaign_id = ?;", (campaign_id,))
            for idx, item in enumerate(leads):
                conn.execute(
                    """
                    INSERT INTO campaign_leads (
                        lead_row_id, campaign_id, row_index, company_name, website,
                        domain, contact_name, email, notes, is_demo, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        f"cl_{uuid4().hex[:12]}",
                        campaign_id,
                        idx,
                        item.company_name,
                        item.website,
                        item.domain,
                        item.contact_name,
                        item.email,
                        item.notes,
                        int(is_demo),
                        now_iso,
                    ),
                )
            conn.execute(
                """
                UPDATE campaigns
                SET run_id = NULL,
                    selected_draft_ids_json = '[]',
                    skipped_count = 0,
                    approval_invalidated = 0,
                    last_error = NULL,
                    updated_at = ?
                WHERE campaign_id = ?;
                """,
                (now_iso, campaign_id),
            )
        return leads

    def load_demo_leads(self, campaign_id: CampaignId) -> list[CampaignLeadInput]:
        return self.save_leads(campaign_id, demo_campaign_leads(), is_demo=True)

    def load_leads(self, campaign_id: CampaignId) -> list[CampaignLeadInput]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM campaign_leads WHERE campaign_id = ? ORDER BY row_index ASC;",
                (campaign_id,),
            ).fetchall()
        return [
            CampaignLeadInput(
                lead_id=LeadId(f"cmp_{idx + 1:03d}"),
                company_name=row["company_name"],
                website=row["website"],
                domain=normalize_domain(row["domain"]),
                contact_name=row["contact_name"],
                email=row["email"],
                notes=row["notes"],
            )
            for idx, row in enumerate(rows)
        ]

    def _build_provider_for_campaign(
        self,
        leads: list[CampaignLeadInput],
        brief: CampaignBrief | None,
        settings: AppSettings | None = None,
    ) -> DeterministicOfflineProvider:
        cfg = settings or self.settings_store.load()
        lead_source = CampaignLeadSource(leads)
        sender = self.settings_store.build_email_sender(cfg)
        has_live_ai = cfg.ai_provider in {"gemini", "openai"} and bool(cfg.ai_api_key)
        provider_name = cfg.ai_provider if has_live_ai else "none"
        return build_provider(
            provider_name=provider_name,
            api_key=cfg.ai_api_key or None,
            model_name=cfg.ai_model or None,
            lead_source=lead_source,
            campaign_brief=brief,
            email_sender=sender,
        )

    def save_offer_and_generate(
        self,
        campaign_id: CampaignId,
        brief: CampaignBrief,
    ) -> CampaignRecord:
        """Persist offer fields and run research -> enrich -> draft until HITL gate."""
        leads = self.load_leads(campaign_id)
        if not leads:
            raise CampaignError("Please upload leads or click 'Use demo leads' first.")

        now_iso = utc_now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE campaigns
                SET sender_name = ?, sender_company = ?, offer = ?, tone = ?,
                    last_error = NULL, approval_invalidated = 0, updated_at = ?
                WHERE campaign_id = ?;
                """,
                (
                    brief.sender_name,
                    brief.sender_company,
                    brief.offer,
                    brief.tone,
                    now_iso,
                    campaign_id,
                ),
            )

        settings = self.settings_store.load()
        try:
            provider = self._build_provider_for_campaign(leads, brief, settings)
        except ProviderConfigError as exc:
            self._set_error(campaign_id, str(exc))
            raise CampaignError(str(exc)) from exc

        sup = Supervisor(
            self.db,
            self.traces_dir,
            provider=provider,
            lead_source=provider.lead_source,
            campaign_brief=brief,
            email_sender=provider.email_sender,
            exclude_recalled_domains=False,
            max_steps_per_run=max(200, len(leads) * 6),
        )
        state = sup.start_run(f"Outreach campaign for {brief.sender_company}: {brief.offer}")

        if state.status in {RunStatus.FAILED, RunStatus.ABORTED}:
            msg = _friendly_error(state.error_message)
            self._set_error(campaign_id, msg)
            raise CampaignError(msg)

        if state.active_gate and state.active_gate.reason == GateReason.RETRY_EXHAUSTED:
            msg = _friendly_error(state.active_gate.last_error)
            self._set_error(campaign_id, msg)
            raise CampaignError(msg)

        drafts = self._drafts_from_state(state)
        selected_ids = [d.draft_id for d in drafts]
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE campaigns
                SET run_id = ?, selected_draft_ids_json = ?, skipped_count = 0,
                    approval_invalidated = 0, last_error = NULL, updated_at = ?
                WHERE campaign_id = ?;
                """,
                (state.run_id, json.dumps(selected_ids), utc_now().isoformat(), campaign_id),
            )
        updated = self.get_campaign(campaign_id)
        assert updated is not None
        return updated

    def _set_error(self, campaign_id: CampaignId, message: str | None) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE campaigns SET last_error = ?, updated_at = ? WHERE campaign_id = ?;",
                (message, utc_now().isoformat(), campaign_id),
            )

    def _drafts_from_state(self, state: RunState | None) -> list[EmailDraft]:
        if state is None:
            return []
        draft_task = state.tasks.get(TaskId("draft_emails"))
        if draft_task is None or not draft_task.output_payload:
            return []
        return [
            EmailDraft.model_validate(item)
            for item in draft_task.output_payload.get("drafts", [])
        ]

    def get_run_state(self, campaign: CampaignRecord) -> RunState | None:
        if campaign.run_id is None:
            return None
        return self.short_term.load_checkpoint(campaign.run_id)

    def get_drafts(self, campaign: CampaignRecord) -> list[EmailDraft]:
        return self._drafts_from_state(self.get_run_state(campaign))

    def is_approved(self, campaign: CampaignRecord) -> bool:
        state = self.get_run_state(campaign)
        if state is None:
            return False
        send_task = state.tasks.get(TaskId("send_outreach"))
        if send_task is None or send_task.status != TaskStatus.PENDING:
            return False
        drafts = send_task.input_payload.get("drafts", [])
        if not drafts:
            return False
        digest = compute_payload_digest(
            {
                "task_id": send_task.task_id,
                "tool": "send_email",
                "draft_count": len(drafts),
                "drafts": drafts,
            }
        )
        return self.hitl.has_valid_approval(state.run_id, send_task.task_id, digest)

    def edit_draft(
        self,
        campaign_id: CampaignId,
        draft_id: str,
        *,
        subject: str,
        body: str,
    ) -> CampaignRecord:
        """Update a draft's subject/body and force re-approval if already approved."""
        campaign = self._require_campaign(campaign_id)
        state = self._require_run_state(campaign)
        self._ensure_review_mutable(state)
        clean_subject = subject.strip()
        clean_body = body.strip()
        if not clean_subject or not clean_body:
            raise CampaignError("Email subject and body cannot be empty.")

        all_drafts = self._drafts_from_state(state)
        updated_all: list[EmailDraft] = []
        found = False
        for d in all_drafts:
            if d.draft_id == draft_id:
                found = True
                updated_all.append(
                    d.model_copy(update={"subject": clean_subject, "body": clean_body})
                )
            else:
                updated_all.append(d)
        if not found:
            raise CampaignError("Draft not found.")

        return self._apply_updated_drafts(campaign, state, updated_all)

    def regenerate_drafts(
        self,
        campaign_id: CampaignId,
        draft_ids: list[str],
    ) -> CampaignRecord:
        """Re-draft selected emails using the active provider and invalidate stale approvals."""
        campaign = self._require_campaign(campaign_id)
        state = self._require_run_state(campaign)
        self._ensure_review_mutable(state)
        if not draft_ids:
            raise CampaignError("Select at least one email to re-generate.")

        target_set = set(draft_ids)
        leads = self.load_leads(campaign_id)
        brief = self._brief_from_campaign(campaign)
        provider = self._build_provider_for_campaign(leads, brief)

        enr1 = state.tasks[TaskId("enrich_batch_1")].output_payload or {}
        enr2 = state.tasks[TaskId("enrich_batch_2")].output_payload or {}
        enriched_by_lead = {
            EnrichedLead.model_validate(item).lead_id: EnrichedLead.model_validate(item)
            for item in [*enr1.get("enriched_leads", []), *enr2.get("enriched_leads", [])]
        }

        all_drafts = self._drafts_from_state(state)
        updated_all: list[EmailDraft] = []
        for draft in all_drafts:
            if draft.draft_id not in target_set:
                updated_all.append(draft)
                continue
            enriched = enriched_by_lead.get(draft.lead_id)
            if enriched is None:
                updated_all.append(draft)
                continue
            try:
                new_draft, _ = provider.compose_email_draft(
                    enriched, recalled_insights=state.recalled_insights
                )
            except ProviderError as exc:
                msg = _friendly_error(str(exc))
                self._set_error(campaign_id, msg)
                raise CampaignError(msg) from exc
            updated_all.append(new_draft)

        return self._apply_updated_drafts(campaign, state, updated_all)

    def _apply_updated_drafts(
        self,
        campaign: CampaignRecord,
        state: RunState,
        updated_all: list[EmailDraft],
    ) -> CampaignRecord:
        draft_by_id = {d.draft_id: d for d in updated_all}
        tasks = dict(state.tasks)

        draft_task = tasks[TaskId("draft_emails")]
        tasks[TaskId("draft_emails")] = draft_task.model_copy(
            update={
                "output_payload": {
                    "drafts": [d.model_dump(mode="json") for d in updated_all]
                },
                "updated_at": utc_now(),
            }
        )

        send_task = tasks[TaskId("send_outreach")]
        existing_send_drafts = [
            EmailDraft.model_validate(item)
            for item in send_task.input_payload.get("drafts", [])
        ]
        if existing_send_drafts:
            next_send_drafts = [
                draft_by_id.get(d.draft_id, d).model_dump(mode="json")
                for d in existing_send_drafts
            ]
        else:
            next_send_drafts = [d.model_dump(mode="json") for d in updated_all]

        tasks[TaskId("send_outreach")] = send_task.model_copy(
            update={
                "input_payload": {"drafts": next_send_drafts},
                "updated_at": utc_now(),
            }
        )

        updated_state = state.model_copy(update={"tasks": tasks, "updated_at": utc_now()})
        self.short_term.save_checkpoint(updated_state)

        proposed_action = {
            "task_id": TaskId("send_outreach"),
            "tool": "send_email",
            "draft_count": len(next_send_drafts),
            "drafts": next_send_drafts,
        }
        _, _, invalidated = self.hitl.refresh_irreversible_gate(
            updated_state,
            TaskId("send_outreach"),
            proposed_action,
            summary=(
                f"Approve external dispatch of {len(next_send_drafts)} outreach emails "
                f"for campaign {campaign.campaign_id}"
            ),
        )

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE campaigns
                SET approval_invalidated = ?, last_error = NULL, updated_at = ?
                WHERE campaign_id = ?;
                """,
                (int(invalidated), utc_now().isoformat(), campaign.campaign_id),
            )
        refreshed = self.get_campaign(campaign.campaign_id)
        assert refreshed is not None
        return refreshed

    def approve_drafts(
        self,
        campaign_id: CampaignId,
        *,
        selected_draft_ids: list[str] | None = None,
    ) -> CampaignRecord:
        """Approve all or a selected subset of drafts via HITLGateManager."""
        campaign = self._require_campaign(campaign_id)
        state = self._require_run_state(campaign)
        self._ensure_review_mutable(state)
        all_drafts = self._drafts_from_state(state)
        if not all_drafts:
            raise CampaignError("No drafted emails found to approve.")

        if selected_draft_ids is None:
            chosen = all_drafts
        else:
            wanted = set(selected_draft_ids)
            chosen = [d for d in all_drafts if d.draft_id in wanted]
        if not chosen:
            raise CampaignError("Select at least one email before approving.")

        chosen_dicts = [d.model_dump(mode="json") for d in chosen]
        send_task_id = TaskId("send_outreach")
        send_task = state.tasks[send_task_id]

        current_send_dicts = send_task.input_payload.get("drafts", [])
        if current_send_dicts != chosen_dicts or send_task.status != TaskStatus.AWAITING_HUMAN:
            tasks = dict(state.tasks)
            tasks[send_task_id] = send_task.model_copy(
                update={"input_payload": {"drafts": chosen_dicts}, "updated_at": utc_now()}
            )
            state = state.model_copy(update={"tasks": tasks, "updated_at": utc_now()})
            self.short_term.save_checkpoint(state)
            proposed_action = {
                "task_id": send_task_id,
                "tool": "send_email",
                "draft_count": len(chosen_dicts),
                "drafts": chosen_dicts,
            }
            state, gate, _ = self.hitl.refresh_irreversible_gate(
                state,
                send_task_id,
                proposed_action,
                summary=(
                    f"Approve external dispatch of {len(chosen_dicts)} outreach emails "
                    f"for campaign {campaign.campaign_id}"
                ),
            )
        else:
            gate = self.hitl.inspect_gate(state.run_id)
            if gate is None or gate.status != "open":
                raise CampaignError("No open approval gate found.")

        self.hitl.submit_decision(
            state.run_id,
            HumanAction.APPROVE,
            gate_id=gate.gate_id,
            reviewer="campaign-owner",
            note="Approved in web UI",
            payload_digest=gate.payload_digest,
        )

        skipped = len(all_drafts) - len(chosen)
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE campaigns
                SET selected_draft_ids_json = ?, skipped_count = ?,
                    approval_invalidated = 0, last_error = NULL, updated_at = ?
                WHERE campaign_id = ?;
                """,
                (
                    json.dumps([d.draft_id for d in chosen]),
                    skipped,
                    utc_now().isoformat(),
                    campaign_id,
                ),
            )
        refreshed = self.get_campaign(campaign_id)
        assert refreshed is not None
        return refreshed

    def reject_drafts(self, campaign_id: CampaignId) -> CampaignRecord:
        """Reject the open HITL gate so zero emails are sent."""
        campaign = self._require_campaign(campaign_id)
        state = self._require_run_state(campaign)
        self._ensure_review_mutable(state)
        gate = self.hitl.inspect_gate(state.run_id)
        if gate is not None and gate.status == "open":
            self.hitl.submit_decision(
                state.run_id,
                HumanAction.REJECT,
                gate_id=gate.gate_id,
                reviewer="campaign-owner",
                note="Rejected in web UI",
            )
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE campaigns
                SET approval_invalidated = 0, last_error = NULL, updated_at = ?
                WHERE campaign_id = ?;
                """,
                (utc_now().isoformat(), campaign_id),
            )
        refreshed = self.get_campaign(campaign_id)
        assert refreshed is not None
        return refreshed

    def send_approved(self, campaign_id: CampaignId) -> SendSummary:
        """Execute send_outreach through GuardedToolExecutor and return per-row results."""
        campaign = self._require_campaign(campaign_id)
        state = self._require_run_state(campaign)
        send_task = state.tasks[TaskId("send_outreach")]

        if state.status == RunStatus.COMPLETED:
            return self._build_send_summary(campaign, state)
        if send_task.status == TaskStatus.RUNNING:
            raise CampaignError("Sending is already in progress — refresh this page in a moment.")
        if state.status == RunStatus.ABORTED:
            raise CampaignError(_friendly_error(state.error_message))
        if state.active_gate and state.active_gate.reason == GateReason.RETRY_EXHAUSTED:
            raise CampaignError(_friendly_error(state.active_gate.last_error))
        if send_task.status == TaskStatus.FAILED:
            raise CampaignError(
                _friendly_error(send_task.last_error or campaign.last_error or state.error_message)
            )

        approved_drafts = send_task.input_payload.get("drafts", [])
        proposed_action = {
            "task_id": send_task.task_id,
            "tool": "send_email",
            "draft_count": len(approved_drafts),
            "drafts": approved_drafts,
        }
        digest = compute_payload_digest(proposed_action)
        if (
            send_task.status != TaskStatus.PENDING
            or not self.hitl.has_valid_approval(state.run_id, send_task.task_id, digest)
        ):
            self.hitl.refresh_irreversible_gate(
                state,
                send_task.task_id,
                proposed_action,
                summary=f"Re-approve dispatch for campaign {campaign_id}",
            )
            with self.db.transaction() as conn:
                conn.execute(
                    "UPDATE campaigns SET approval_invalidated = 1, updated_at = ? "
                    "WHERE campaign_id = ?;",
                    (utc_now().isoformat(), campaign_id),
                )
            raise CampaignError("Draft changed — please approve again.")

        leads = self.load_leads(campaign_id)
        brief = self._brief_from_campaign(campaign)
        settings = self.settings_store.load()
        provider = self._build_provider_for_campaign(leads, brief, settings)
        sup = Supervisor(
            self.db,
            self.traces_dir,
            provider=provider,
            lead_source=provider.lead_source,
            campaign_brief=brief,
            email_sender=provider.email_sender,
            exclude_recalled_domains=False,
            max_steps_per_run=max(200, len(leads) * 6),
        )
        resumed = sup.resume_run(state.run_id)
        if resumed.status == RunStatus.RUNNING:
            raise CampaignError("Sending is already in progress — refresh this page in a moment.")
        if resumed.status in {RunStatus.FAILED, RunStatus.ABORTED}:
            msg = _friendly_error(resumed.error_message)
            self._set_error(campaign_id, msg)
            raise CampaignError(msg)
        if resumed.active_gate and resumed.active_gate.reason == GateReason.RETRY_EXHAUSTED:
            msg = _friendly_error(resumed.active_gate.last_error)
            self._set_error(campaign_id, msg)
            raise CampaignError(msg)
        self._set_error(campaign_id, None)
        return self._build_send_summary(campaign, resumed)

    def get_send_summary(self, campaign: CampaignRecord) -> SendSummary | None:
        state = self.get_run_state(campaign)
        if state is None:
            return None
        send_task = state.tasks.get(TaskId("send_outreach"))
        if send_task is None or send_task.output_payload is None:
            return None
        return self._build_send_summary(campaign, state)

    def _build_send_summary(self, campaign: CampaignRecord, state: RunState) -> SendSummary:
        receipts = [
            SentReceipt.model_validate(item)
            for item in (state.tasks[TaskId("send_outreach")].output_payload or {}).get(
                "receipts", []
            )
        ]
        settings = self.settings_store.load()
        sent_count = sum(1 for r in receipts if r.status == "sent")
        replayed_count = sum(1 for r in receipts if r.status == "replayed")
        failed_count = sum(1 for r in receipts if r.status == "failed")
        mode = receipts[0].delivery_mode if receipts else settings.email_provider
        return SendSummary(
            delivery_mode=mode,
            sent_count=sent_count,
            replayed_count=replayed_count,
            failed_count=failed_count,
            skipped_count=campaign.skipped_count,
            receipts=receipts,
            run_status=state.status,
        )

    def _ensure_review_mutable(self, state: RunState) -> None:
        send_task = state.tasks.get(TaskId("send_outreach"))
        if send_task is None:
            raise CampaignError("Send stage not found. Return to Step 2 to generate emails.")
        if send_task.status == TaskStatus.COMPLETED:
            raise CampaignError(
                "This campaign has already been sent. "
                "Start a new campaign or return to Step 2 to generate a fresh batch."
            )
        if send_task.status == TaskStatus.RUNNING:
            raise CampaignError("Sending is currently in progress.")
        if send_task.status == TaskStatus.FAILED or state.status == RunStatus.ABORTED:
            raise CampaignError(
                "This draft run has ended. Return to Step 2 and click 'Generate Emails' "
                "to start a new review."
            )
        if state.active_gate and state.active_gate.reason == GateReason.RETRY_EXHAUSTED:
            raise CampaignError(
                "Retries were exhausted during delivery. Return to Step 2 and click "
                "'Generate Emails' to start a new review."
            )

    def _require_campaign(self, campaign_id: CampaignId) -> CampaignRecord:
        campaign = self.get_campaign(campaign_id)
        if campaign is None:
            raise CampaignError("Campaign not found.")
        return campaign

    def _require_run_state(self, campaign: CampaignRecord) -> RunState:
        if campaign.run_id is None:
            raise CampaignError("Generate emails first before reviewing drafts.")
        state = self.short_term.load_checkpoint(campaign.run_id)
        if state is None:
            raise CampaignError("Campaign checkpoint not found.")
        return state

    def _brief_from_campaign(self, campaign: CampaignRecord) -> CampaignBrief:
        return CampaignBrief(
            sender_name=campaign.sender_name or "Your Name",
            sender_company=campaign.sender_company or "Your Company",
            offer=campaign.offer or "Workflow automation with built-in approval gates",
            tone=campaign.tone or "Short, friendly, under 90 words, ask for a 15-min call",
        )
