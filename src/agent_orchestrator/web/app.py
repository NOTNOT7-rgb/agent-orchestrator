from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote_plus, urlparse

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from agent_orchestrator.db import Database
from agent_orchestrator.types import (
    CampaignBrief,
    CampaignId,
    GateReason,
    RunStatus,
    TaskId,
    TaskStatus,
)
from agent_orchestrator.web.campaigns import CampaignError, CampaignRecord, CampaignService
from agent_orchestrator.web.lead_importer import parse_leads_file
from agent_orchestrator.web.settings_store import AppSettings, SettingsStore

_WEB_DIR = Path(__file__).resolve().parent
_TEMPLATES = Jinja2Templates(directory=str(_WEB_DIR / "templates"))


def _redirect(url: str, *, notice: str | None = None, error: str | None = None) -> RedirectResponse:
    params: list[str] = []
    if notice:
        params.append(f"notice={quote_plus(notice)}")
    if error:
        params.append(f"error={quote_plus(error)}")
    target = f"{url}?{'&'.join(params)}" if params else url
    return RedirectResponse(url=target, status_code=303)


def _nav_context(
    service: CampaignService,
    campaign: CampaignRecord | None = None,
    *,
    active_step: int = 1,
    active_page: str = "wizard",
    notice: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    settings = service.settings_store.load()
    ai_label = (
        f"{settings.ai_provider.capitalize()} AI"
        if settings.ai_provider in {"gemini", "openai"} and settings.ai_api_key.strip()
        else "Built-in offline drafter"
    )
    if settings.email_provider == "smtp":
        send_label = "Live SMTP"
    elif settings.email_provider == "resend":
        send_label = "Live Resend"
    else:
        send_label = "Dry run (safe)"
    return {
        "campaign": campaign,
        "campaigns": service.list_campaigns()[:8],
        "active_step": active_step,
        "active_page": active_page,
        "ai_label": ai_label,
        "send_label": send_label,
        "is_dry_run": settings.email_provider == "dry_run",
        "notice": notice,
        "error": error,
    }


def _merge_settings_from_form(
    existing: AppSettings,
    form: Any,
) -> AppSettings:
    ai_provider = str(form.get("ai_provider", "none")).strip().lower()
    if ai_provider not in {"none", "gemini", "openai"}:
        ai_provider = "none"

    clear_ai = form.get("clear_ai_api_key") == "on"
    submitted_ai_key = str(form.get("ai_api_key", "")).strip()
    ai_api_key = "" if clear_ai else (submitted_ai_key or existing.ai_api_key)

    email_provider = str(form.get("email_provider", "dry_run")).strip().lower()
    if email_provider not in {"dry_run", "smtp", "resend"}:
        email_provider = "dry_run"

    clear_smtp_pw = form.get("clear_smtp_password") == "on"
    submitted_smtp_pw = str(form.get("smtp_password", ""))
    smtp_password = "" if clear_smtp_pw else (submitted_smtp_pw or existing.smtp_password)

    clear_resend_key = form.get("clear_resend_api_key") == "on"
    submitted_resend_key = str(form.get("resend_api_key", "")).strip()
    resend_api_key = "" if clear_resend_key else (submitted_resend_key or existing.resend_api_key)

    port_raw = str(form.get("smtp_port", existing.smtp_port)).strip()
    try:
        smtp_port = max(1, min(65535, int(port_raw or "587")))
    except ValueError:
        smtp_port = 587

    return AppSettings(
        ai_provider=ai_provider,  # type: ignore[arg-type]
        ai_api_key=ai_api_key,
        ai_model=str(form.get("ai_model", "")).strip(),
        email_provider=email_provider,  # type: ignore[arg-type]
        smtp_host=str(form.get("smtp_host", "")).strip(),
        smtp_port=smtp_port,
        smtp_user=str(form.get("smtp_user", "")).strip(),
        smtp_password=smtp_password,
        smtp_from=str(form.get("smtp_from", "")).strip(),
        smtp_use_tls=form.get("smtp_use_tls") == "on",
        resend_api_key=resend_api_key,
        resend_from=str(form.get("resend_from", "")).strip(),
    )


def _csv_safe(value: object) -> str:
    """Neutralize spreadsheet formula injection in exported CSV cells."""
    text = "" if value is None else str(value)
    if text.startswith(("=", "+", "-", "@", "\t", "\r")):
        return f"'{text}"
    return text


def create_app(db_path: Path | str, traces_dir: Path | str) -> FastAPI:
    """Create the FastAPI web application backed by the existing SQLite orchestrator."""
    app = FastAPI(title="Agent Orchestrator", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=str(_WEB_DIR / "static")), name="static")

    @app.middleware("http")
    async def security_and_csrf_middleware(request: Request, call_next: Any) -> Response:
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
            if fetch_site == "cross-site":
                return JSONResponse(
                    {"ok": False, "error": "Cross-site request blocked for your security."},
                    status_code=403,
                )
            host = request.headers.get("host", "").strip().lower()
            origin = request.headers.get("origin", "").strip()
            referer = request.headers.get("referer", "").strip()
            source = origin or referer
            if source and host:
                source_netloc = urlparse(source).netloc.lower()
                if source_netloc and source_netloc != host:
                    return JSONResponse(
                        {"ok": False, "error": "Cross-origin request blocked for your security."},
                        status_code=403,
                    )
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    db = Database(db_path)
    traces_path = Path(traces_dir)

    def _service() -> CampaignService:
        return CampaignService(db, traces_path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def home() -> RedirectResponse:
        service = _service()
        campaign = service.get_or_create_latest_campaign()
        return RedirectResponse(url=f"/campaigns/{campaign.campaign_id}/step/1", status_code=303)

    @app.post("/campaigns/new")
    def new_campaign(name: str = Form("New Outreach Campaign")) -> RedirectResponse:
        service = _service()
        campaign = service.create_campaign(name=name.strip() or "New Outreach Campaign")
        return _redirect(f"/campaigns/{campaign.campaign_id}/step/1")

    @app.get("/campaigns/{campaign_id}/step/1", response_class=HTMLResponse)
    def step_1_leads(
        request: Request,
        campaign_id: str,
        notice: str | None = None,
        error: str | None = None,
    ) -> HTMLResponse:
        service = _service()
        campaign = service.get_campaign(CampaignId(campaign_id))
        if campaign is None:
            return RedirectResponse(url="/", status_code=303)  # type: ignore[return-value]
        leads = service.load_leads(campaign.campaign_id)
        ctx = _nav_context(service, campaign, active_step=1, notice=notice, error=error)
        ctx.update({"leads": leads, "row_errors": []})
        return _TEMPLATES.TemplateResponse(request, "wizard_step1.html", ctx)

    @app.post("/campaigns/{campaign_id}/leads/upload", response_class=HTMLResponse)
    async def upload_leads(
        request: Request,
        campaign_id: str,
        file: Annotated[UploadFile, File(...)],
    ) -> Any:
        service = _service()
        campaign = service.get_campaign(CampaignId(campaign_id))
        if campaign is None:
            return RedirectResponse(url="/", status_code=303)

        raw = await file.read()
        result = parse_leads_file(file.filename or "", raw)
        if result.leads:
            service.save_leads(campaign.campaign_id, result.leads, is_demo=False)
            if not result.errors:
                return _redirect(
                    f"/campaigns/{campaign.campaign_id}/step/1",
                    notice=f"Loaded {len(result.leads)} leads from {file.filename}.",
                )

        leads = service.load_leads(campaign.campaign_id)
        error_msg = (
            "No valid leads found in that file. Check the errors below."
            if not result.leads
            else f"Loaded {len(result.leads)} valid leads and skipped {len(result.errors)} row(s)."
        )
        ctx = _nav_context(service, campaign, active_step=1, error=error_msg)
        ctx.update({"leads": leads, "row_errors": result.errors})
        return _TEMPLATES.TemplateResponse(
            request,
            "wizard_step1.html",
            ctx,
            status_code=400 if not result.leads else 200,
        )

    @app.post("/campaigns/{campaign_id}/leads/demo")
    def use_demo_leads(campaign_id: str) -> RedirectResponse:
        service = _service()
        campaign = service.get_campaign(CampaignId(campaign_id))
        if campaign is None:
            return RedirectResponse(url="/", status_code=303)
        leads = service.load_demo_leads(campaign.campaign_id)
        return _redirect(
            f"/campaigns/{campaign.campaign_id}/step/1",
            notice=f"Loaded {len(leads)} sample demo leads.",
        )

    @app.get("/campaigns/{campaign_id}/step/2", response_class=HTMLResponse)
    def step_2_offer(
        request: Request,
        campaign_id: str,
        notice: str | None = None,
        error: str | None = None,
    ) -> Any:
        service = _service()
        campaign = service.get_campaign(CampaignId(campaign_id))
        if campaign is None:
            return RedirectResponse(url="/", status_code=303)
        leads = service.load_leads(campaign.campaign_id)
        if not leads:
            return _redirect(
                f"/campaigns/{campaign.campaign_id}/step/1",
                error="Add your leads or click 'Use demo leads' before writing your offer.",
            )
        ctx = _nav_context(
            service,
            campaign,
            active_step=2,
            notice=notice,
            error=error or campaign.last_error,
        )
        ctx.update({"lead_count": len(leads)})
        return _TEMPLATES.TemplateResponse(request, "wizard_step2.html", ctx)

    @app.post("/campaigns/{campaign_id}/generate")
    def generate_emails(
        campaign_id: str,
        sender_name: str = Form(...),
        sender_company: str = Form(...),
        offer: str = Form(...),
        tone: str = Form("Short, friendly, under 90 words, ask for a 15-min call"),
    ) -> RedirectResponse:
        service = _service()
        cid = CampaignId(campaign_id)
        if not sender_name.strip() or not sender_company.strip() or not offer.strip():
            return _redirect(
                f"/campaigns/{campaign_id}/step/2",
                error="Please fill in your name, your company, and what you offer.",
            )
        brief = CampaignBrief(
            sender_name=sender_name.strip(),
            sender_company=sender_company.strip(),
            offer=offer.strip(),
            tone=tone.strip() or "Short, friendly, under 90 words, ask for a 15-min call",
        )
        try:
            service.save_offer_and_generate(cid, brief)
        except CampaignError as exc:
            return _redirect(f"/campaigns/{campaign_id}/step/2", error=str(exc))
        return _redirect(
            f"/campaigns/{campaign_id}/step/3",
            notice="Draft emails are ready for your review.",
        )

    @app.get("/campaigns/{campaign_id}/step/3", response_class=HTMLResponse)
    def step_3_review(
        request: Request,
        campaign_id: str,
        notice: str | None = None,
        error: str | None = None,
    ) -> Any:
        service = _service()
        campaign = service.get_campaign(CampaignId(campaign_id))
        if campaign is None:
            return RedirectResponse(url="/", status_code=303)
        state = service.get_run_state(campaign)
        drafts = service.get_drafts(campaign)
        if state is None or not drafts:
            return _redirect(
                f"/campaigns/{campaign.campaign_id}/step/2",
                error="Click 'Generate Emails' to create drafts first.",
            )

        approved = service.is_approved(campaign)
        send_task = state.tasks.get(TaskId("send_outreach"))
        rejected = send_task is not None and send_task.status == TaskStatus.FAILED
        completed = send_task is not None and send_task.status == TaskStatus.COMPLETED
        retry_exhausted = (
            state.active_gate is not None
            and state.active_gate.reason == GateReason.RETRY_EXHAUSTED
        )
        can_modify = not (
            rejected or completed or retry_exhausted or state.status == RunStatus.ABORTED
        )
        effective_notice = notice
        if campaign.approval_invalidated and not effective_notice:
            effective_notice = "Draft changed — please approve again."

        ctx = _nav_context(
            service,
            campaign,
            active_step=3,
            notice=effective_notice,
            error=error or campaign.last_error,
        )
        ctx.update(
            {
                "drafts": drafts,
                "selected_ids": set(campaign.selected_draft_ids or [d.draft_id for d in drafts]),
                "is_approved": approved,
                "is_rejected": rejected,
                "is_completed": completed,
                "can_modify": can_modify,
                "approval_invalidated": campaign.approval_invalidated,
            }
        )
        return _TEMPLATES.TemplateResponse(request, "wizard_step3.html", ctx)

    @app.post("/campaigns/{campaign_id}/drafts/{draft_id}/edit")
    def edit_draft_route(
        campaign_id: str,
        draft_id: str,
        subject: str = Form(...),
        body: str = Form(...),
    ) -> RedirectResponse:
        service = _service()
        try:
            updated = service.edit_draft(
                CampaignId(campaign_id),
                draft_id,
                subject=subject,
                body=body,
            )
        except CampaignError as exc:
            return _redirect(f"/campaigns/{campaign_id}/step/3", error=str(exc))

        if updated.approval_invalidated:
            return _redirect(
                f"/campaigns/{campaign_id}/step/3",
                error="Draft changed — please approve again.",
            )
        return _redirect(f"/campaigns/{campaign_id}/step/3", notice="Draft updated.")

    @app.post("/campaigns/{campaign_id}/review")
    async def review_action(request: Request, campaign_id: str) -> RedirectResponse:
        service = _service()
        form = await request.form()
        action = str(form.get("action", "")).strip()
        selected_ids = [str(v) for v in form.getlist("draft_ids")]
        cid = CampaignId(campaign_id)

        try:
            if action == "approve_all":
                service.approve_drafts(cid, selected_draft_ids=None)
                return _redirect(
                    f"/campaigns/{campaign_id}/step/4",
                    notice="All drafts approved and ready.",
                )
            if action == "approve_selected":
                service.approve_drafts(cid, selected_draft_ids=selected_ids)
                return _redirect(
                    f"/campaigns/{campaign_id}/step/4",
                    notice=f"Approved {len(selected_ids)} selected draft(s).",
                )
            if action == "regenerate_selected":
                updated = service.regenerate_drafts(cid, selected_ids)
                if updated.approval_invalidated:
                    return _redirect(
                        f"/campaigns/{campaign_id}/step/3",
                        error="Draft changed — please approve again.",
                    )
                return _redirect(
                    f"/campaigns/{campaign_id}/step/3",
                    notice=f"Re-generated {len(selected_ids)} selected draft(s).",
                )
            if action == "reject":
                service.reject_drafts(cid)
                return _redirect(
                    f"/campaigns/{campaign_id}/step/3",
                    notice="Drafts rejected — no emails will be sent.",
                )
        except CampaignError as exc:
            return _redirect(f"/campaigns/{campaign_id}/step/3", error=str(exc))

        return _redirect(f"/campaigns/{campaign_id}/step/3", error="Unknown review action.")

    @app.get("/campaigns/{campaign_id}/step/4", response_class=HTMLResponse)
    def step_4_send(
        request: Request,
        campaign_id: str,
        notice: str | None = None,
        error: str | None = None,
    ) -> Any:
        service = _service()
        campaign = service.get_campaign(CampaignId(campaign_id))
        if campaign is None:
            return RedirectResponse(url="/", status_code=303)
        state = service.get_run_state(campaign)
        if state is None:
            return _redirect(f"/campaigns/{campaign.campaign_id}/step/2")

        summary = service.get_send_summary(campaign)
        approved = service.is_approved(campaign)
        send_task = state.tasks[TaskId("send_outreach")]
        approved_count = len(send_task.input_payload.get("drafts", []))
        err_text = error or campaign.last_error
        is_terminal_or_halted = (
            send_task.status in {TaskStatus.FAILED, TaskStatus.RUNNING}
            or state.status == RunStatus.ABORTED
            or (
                state.active_gate is not None
                and state.active_gate.reason == GateReason.RETRY_EXHAUSTED
            )
        )

        if summary is None and not approved and not (is_terminal_or_halted and err_text):
            return _redirect(
                f"/campaigns/{campaign.campaign_id}/step/3",
                error=err_text
                or (
                    "Draft changed — please approve again."
                    if campaign.approval_invalidated
                    else "Please review and approve your drafts first."
                ),
            )

        ctx = _nav_context(
            service,
            campaign,
            active_step=4,
            notice=notice,
            error=err_text,
        )
        ctx.update(
            {
                "approved_count": approved_count,
                "is_approved": approved,
                "can_send": approved and not is_terminal_or_halted,
                "summary": summary,
            }
        )
        return _TEMPLATES.TemplateResponse(request, "wizard_step4.html", ctx)

    @app.post("/campaigns/{campaign_id}/send")
    def send_campaign_emails(campaign_id: str) -> RedirectResponse:
        service = _service()
        cid = CampaignId(campaign_id)
        try:
            summary = service.send_approved(cid)
        except CampaignError as exc:
            msg = str(exc)
            if "approve again" in msg.lower():
                return _redirect(f"/campaigns/{campaign_id}/step/3", error=msg)
            return _redirect(f"/campaigns/{campaign_id}/step/4", error=msg)

        if summary.delivery_mode == "dry_run":
            total_sim = summary.sent_count + summary.replayed_count
            return _redirect(
                f"/campaigns/{campaign_id}/step/4",
                notice=f"Dry run: {total_sim} emails simulated",
            )
        return _redirect(
            f"/campaigns/{campaign_id}/step/4",
            notice=(
                f"Finished sending: {summary.sent_count + summary.replayed_count} sent, "
                f"{summary.failed_count} failed, {summary.skipped_count} skipped."
            ),
        )

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(
        request: Request,
        notice: str | None = None,
        error: str | None = None,
    ) -> HTMLResponse:
        service = _service()
        campaign = service.get_or_create_latest_campaign()
        ctx = _nav_context(
            service,
            campaign,
            active_step=1,
            active_page="settings",
            notice=notice,
            error=error,
        )
        ctx["settings"] = service.settings_store.public_view()
        return _TEMPLATES.TemplateResponse(request, "settings.html", ctx)

    @app.post("/settings")
    async def save_settings(request: Request) -> RedirectResponse:
        service = _service()
        store: SettingsStore = service.settings_store
        form = await request.form()
        updated = _merge_settings_from_form(store.load(), form)
        store.save(updated)
        return _redirect("/settings", notice="Settings saved.")

    @app.post("/settings/test-ai")
    async def test_ai(request: Request) -> JSONResponse:
        service = _service()
        store = service.settings_store
        form = await request.form()
        candidate = _merge_settings_from_form(store.load(), form)
        ok, message = store.test_ai_connection(candidate)
        return JSONResponse({"ok": ok, "message": message})

    @app.post("/settings/test-email")
    async def test_email(request: Request) -> JSONResponse:
        service = _service()
        store = service.settings_store
        form = await request.form()
        candidate = _merge_settings_from_form(store.load(), form)
        ok, message = store.test_email_connection(candidate)
        return JSONResponse({"ok": ok, "message": message})

    @app.get("/campaigns/sample-leads.csv")
    def download_sample_leads() -> Response:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["company", "website", "contact_name", "email", "notes"])
        writer.writerow([
            "Northstar Ops",
            "northstarops.example",
            "Maya Patel",
            "maya@northstarops.example",
            "Scaling regional dispatch team",
        ])
        writer.writerow([
            "Cedar Labs",
            "cedarlabs.example",
            "Jordan Lee",
            "jordan@cedarlabs.example",
            "Evaluating automated QA workflows",
        ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="sample-leads.csv"'},
        )

    @app.get("/campaigns/{campaign_id}/receipts.csv")
    def download_receipts_csv(campaign_id: str) -> Response:
        service = _service()
        campaign = service.get_campaign(CampaignId(campaign_id))
        if campaign is None:
            return Response(content="Campaign not found.", status_code=404)
        summary = service.get_send_summary(campaign)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["recipient_email", "domain", "status", "delivery_mode", "error_message"])
        if summary is not None:
            for item in summary.receipts:
                writer.writerow([
                    _csv_safe(item.recipient_email),
                    _csv_safe(item.domain),
                    _csv_safe(item.status),
                    _csv_safe(item.delivery_mode),
                    _csv_safe(item.error_message or ""),
                ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="receipts-{campaign_id}.csv"'
            },
        )

    return app


def create_app_from_env() -> FastAPI:
    """Factory used if uvicorn is invoked with an ASGI import string."""
    db_path = Path(os.environ.get("AGENT_ORCHESTRATOR_DB", ".agent_orchestrator/orchestrator.db"))
    traces_dir = Path(
        os.environ.get("AGENT_ORCHESTRATOR_TRACES_DIR", ".agent_orchestrator/traces")
    )
    return create_app(db_path, traces_dir)
