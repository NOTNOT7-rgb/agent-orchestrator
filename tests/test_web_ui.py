from __future__ import annotations

import io
import json
import re
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from agent_orchestrator.cli import main as cli_main
from agent_orchestrator.db import Database
from agent_orchestrator.types import CampaignId, RunStatus, TaskId
from agent_orchestrator.web.app import create_app
from agent_orchestrator.web.campaigns import CampaignService
from agent_orchestrator.web.lead_importer import parse_leads_file


def _make_xlsx_bytes(rows: list[list[object]]) -> bytes:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_csv_and_xlsx_parsing_with_forgiving_headers_and_row_errors() -> None:
    csv_bytes = (
        b"Organization,URL,Full Name,Work Email,Context\n"
        b"Acme Robotics,https://www.acmerobotics.io/about,"
        b"Maya Lin,maya@acmerobotics.io,Scaling QA\n"
        b"Beta Cloud,,Samir Rao,samir@betacloud.dev,Needs CI speed\n"
        b"Bad Email Co,bademail.io,Tim Lee,not-an-email,Missing at sign\n"
        b"Acme Dup,acmerobotics.io,Dup Person,dup@acmerobotics.io,Duplicate domain\n"
        b",missingco.io,No Company,a@missingco.io,No name\n"
    )

    csv_res = parse_leads_file("prospects.csv", csv_bytes)
    assert [lead.domain for lead in csv_res.leads] == ["acmerobotics.io", "betacloud.dev"]
    assert csv_res.leads[0].contact_name == "Maya Lin"
    assert len(csv_res.errors) == 3
    assert csv_res.errors[0].row_number == 4
    assert "Invalid email" in csv_res.errors[0].message
    assert "Duplicate company domain" in csv_res.errors[1].message
    assert "Missing company name" in csv_res.errors[2].message

    xlsx_bytes = _make_xlsx_bytes(
        [
            ["Company Name", "Website", "First Name", "Last Name", "E-mail", "Notes"],
            ["Delta AI", "delta.ai", "Nina", "Patel", "nina@delta.ai", "SOC2 rollout"],
            ["Broken Row", "broken.io", "Bob", "Jones", "bad@@email", "Bad"],
        ]
    )
    xlsx_res = parse_leads_file("leads.xlsx", xlsx_bytes)
    assert len(xlsx_res.leads) == 1
    assert xlsx_res.leads[0].company_name == "Delta AI"
    assert xlsx_res.leads[0].contact_name == "Nina Patel"
    assert len(xlsx_res.errors) == 1
    assert xlsx_res.errors[0].row_number == 3


def test_demo_leads_pipeline_drafts_shown_without_raw_digest(tmp_path: Path) -> None:
    app = create_app(tmp_path / "web.db", tmp_path / "traces")
    client = TestClient(app)

    home = client.get("/", follow_redirects=False)
    assert home.status_code == 303
    step1_url = home.headers["location"]
    cid = step1_url.split("/")[2]

    demo_resp = client.post(f"/campaigns/{cid}/leads/demo", follow_redirects=True)
    assert demo_resp.status_code == 200
    assert "Loaded 5 sample demo leads" in demo_resp.text
    assert "aetherscale.io" in demo_resp.text

    gen_resp = client.post(
        f"/campaigns/{cid}/generate",
        data={
            "sender_name": "Tejas Patil",
            "sender_company": "Orbit Ops",
            "offer": "We automate multi-step engineering handoffs with built-in approval gates.",
            "tone": "Short, friendly, under 90 words",
        },
        follow_redirects=True,
    )
    assert gen_resp.status_code == 200
    assert "Step 3: Review &amp; Approve" in gen_resp.text
    assert "Approve All" in gen_resp.text
    assert "Orbit Ops" in gen_resp.text
    assert "aetherscale.io" in gen_resp.text
    assert not re.search(r"[0-9a-f]{64}", gen_resp.text)


def test_edit_after_approval_invalidates_approval_and_forces_reapproval(tmp_path: Path) -> None:
    db_path = tmp_path / "edit.db"
    traces_dir = tmp_path / "traces"
    app = create_app(db_path, traces_dir)
    client = TestClient(app)

    cid = client.get("/", follow_redirects=False).headers["location"].split("/")[2]
    client.post(f"/campaigns/{cid}/leads/demo")
    client.post(
        f"/campaigns/{cid}/generate",
        data={
            "sender_name": "Tejas",
            "sender_company": "Orbit Ops",
            "offer": "Automation platform",
            "tone": "Friendly",
        },
    )

    approve_resp = client.post(
        f"/campaigns/{cid}/review",
        data={"action": "approve_all"},
        follow_redirects=True,
    )
    assert approve_resp.status_code == 200
    assert "Step 4: Send / Results" in approve_resp.text

    svc = CampaignService(db_path, traces_dir)
    campaign = svc.get_campaign(CampaignId(cid))
    assert campaign is not None
    assert svc.is_approved(campaign) is True
    drafts = svc.get_drafts(campaign)
    first_draft = drafts[0]

    edit_resp = client.post(
        f"/campaigns/{cid}/drafts/{first_draft.draft_id}/edit",
        data={
            "subject": "Updated subject after approval",
            "body": "Updated body text requiring fresh approval.",
        },
        follow_redirects=True,
    )
    assert edit_resp.status_code == 200
    assert "Draft changed — please approve again." in edit_resp.text

    refreshed = svc.get_campaign(CampaignId(cid))
    assert refreshed is not None
    assert svc.is_approved(refreshed) is False

    blocked_send = client.post(f"/campaigns/{cid}/send", follow_redirects=True)
    assert blocked_send.status_code == 200
    assert "Draft changed — please approve again." in blocked_send.text
    assert "Step 3: Review &amp; Approve" in blocked_send.text

    reapprove = client.post(
        f"/campaigns/{cid}/review",
        data={"action": "approve_all"},
        follow_redirects=True,
    )
    assert reapprove.status_code == 200
    sent_resp = client.post(f"/campaigns/{cid}/send", follow_redirects=True)
    assert sent_resp.status_code == 200
    assert "Dry run: 5 emails simulated" in sent_resp.text


def test_dry_run_send_writes_receipts_without_calling_external_adapters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import smtplib

    def _boom(*args: object, **kwargs: object) -> object:
        raise AssertionError("External mail adapter must not run in dry-run mode")

    monkeypatch.setattr(smtplib, "SMTP", _boom)
    monkeypatch.setattr(urllib.request, "urlopen", _boom)

    db_path = tmp_path / "dry.db"
    traces_dir = tmp_path / "traces"
    app = create_app(db_path, traces_dir)
    client = TestClient(app)

    cid = client.get("/", follow_redirects=False).headers["location"].split("/")[2]
    client.post(f"/campaigns/{cid}/leads/demo")
    client.post(
        f"/campaigns/{cid}/generate",
        data={"sender_name": "Sam", "sender_company": "Acme", "offer": "Ops tool"},
    )
    svc = CampaignService(db_path, traces_dir)
    campaign = svc.get_campaign(CampaignId(cid))
    assert campaign is not None
    drafts = svc.get_drafts(campaign)

    client.post(
        f"/campaigns/{cid}/review",
        data={
            "action": "approve_selected",
            "draft_ids": [drafts[0].draft_id, drafts[1].draft_id],
        },
    )
    send_resp = client.post(f"/campaigns/{cid}/send", follow_redirects=True)
    assert send_resp.status_code == 200
    assert "Dry run: 2 emails simulated" in send_resp.text

    updated = svc.get_campaign(CampaignId(cid))
    assert updated is not None
    summary = svc.get_send_summary(updated)
    assert summary is not None
    assert summary.sent_count == 2
    assert summary.skipped_count == 3
    assert all(r.delivery_mode == "dry_run" for r in summary.receipts)


def test_real_send_uses_guarded_idempotency_and_never_double_sends_on_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    db_path = tmp_path / "real_send.db"
    traces_dir = tmp_path / "traces"
    app = create_app(db_path, traces_dir)
    client = TestClient(app)

    save_settings = client.post(
        "/settings",
        data={
            "ai_provider": "none",
            "email_provider": "resend",
            "resend_api_key": "re_test_secret_9999",
            "resend_from": "founder@orbitops.io",
        },
        follow_redirects=True,
    )
    assert save_settings.status_code == 200
    assert "re_test_secret_9999" not in save_settings.text
    assert "9999" in save_settings.text

    csv_payload = (
        b"company,website,contact_name,email,notes\n"
        b"Alpha One,alphaone.io,Alice One,alice@alphaone.io,Scaling builds\n"
        b"Beta Two,betatwo.io,Bob Two,bob@betatwo.io,CI bottlenecks\n"
    )
    cid = client.get("/", follow_redirects=False).headers["location"].split("/")[2]
    client.post(
        f"/campaigns/{cid}/leads/upload",
        files={"file": ("leads.csv", csv_payload, "text/csv")},
    )
    client.post(
        f"/campaigns/{cid}/generate",
        data={"sender_name": "Tejas", "sender_company": "Orbit Ops", "offer": "Fast CI"},
    )
    client.post(f"/campaigns/{cid}/review", data={"action": "approve_all"})

    calls_by_recipient: dict[str, int] = {}

    class _OkResp:
        def __init__(self, msg_id: str) -> None:
            self._msg_id = msg_id

        def __enter__(self) -> _OkResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"id": self._msg_id}).encode("utf-8")

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _OkResp:
        payload = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        recipient = payload["to"][0]
        calls_by_recipient[recipient] = calls_by_recipient.get(recipient, 0) + 1
        if recipient == "bob@betatwo.io" and calls_by_recipient[recipient] == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                503,
                "Service Unavailable",
                Message(),
                io.BytesIO(b"temporary outage"),
            )
        return _OkResp(f"resend_{recipient}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    send_resp = client.post(f"/campaigns/{cid}/send", follow_redirects=True)
    assert send_resp.status_code == 200
    assert "Finished sending: 2 sent, 0 failed, 0 skipped." in send_resp.text

    # Alpha succeeded on attempt 1 and was replayed from SQLite on retry without a 2nd HTTP POST.
    assert calls_by_recipient["alice@alphaone.io"] == 1
    assert calls_by_recipient["bob@betatwo.io"] == 2

    svc = CampaignService(db_path, traces_dir)
    campaign = svc.get_campaign(CampaignId(cid))
    assert campaign is not None
    state = svc.get_run_state(campaign)
    assert state is not None
    assert state.status == RunStatus.COMPLETED
    assert state.tasks[TaskId("send_outreach")].retries_used == 1

    with Database(db_path).connect() as conn:
        rows = conn.execute(
            "SELECT status FROM tool_executions WHERE tool_name = 'send_email';"
        ).fetchall()
    assert len(rows) == 2
    assert all(r["status"] == "completed" for r in rows)


def test_real_send_malformed_response_produces_per_row_error_without_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "malformed_send.db"
    traces_dir = tmp_path / "traces"
    app = create_app(db_path, traces_dir)
    client = TestClient(app)

    client.post(
        "/settings",
        data={
            "ai_provider": "none",
            "email_provider": "resend",
            "resend_api_key": "re_test_1234",
            "resend_from": "founder@orbitops.io",
        },
    )

    csv_payload = (
        b"company,website,contact_name,email,notes\n"
        b"Alpha One,alphaone.io,Alice One,alice@alphaone.io,Valid\n"
    )
    cid = client.get("/", follow_redirects=False).headers["location"].split("/")[2]
    client.post(
        f"/campaigns/{cid}/leads/upload",
        files={"file": ("leads.csv", csv_payload, "text/csv")},
    )
    client.post(
        f"/campaigns/{cid}/generate",
        data={"sender_name": "Tejas", "sender_company": "Orbit Ops", "offer": "Fast CI"},
    )
    client.post(f"/campaigns/{cid}/review", data={"action": "approve_all"})

    class _GarbageResp:
        def __enter__(self) -> _GarbageResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b"not json"

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: _GarbageResp())
    send_resp = client.post(f"/campaigns/{cid}/send", follow_redirects=True)
    assert send_resp.status_code == 200
    assert "0 sent, 1 failed, 0 skipped" in send_resp.text
    assert "Unexpected response from Resend API" in send_resp.text


def test_cli_start_and_web_alias_launch_uvicorn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import uvicorn

    launched: dict[str, object] = {}

    def _fake_run(app: object, host: str, port: int, log_level: str = "info") -> None:
        launched["app"] = app
        launched["host"] = host
        launched["port"] = port

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    rc = cli_main(
        [
            "start",
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
            "--no-browser",
            "--db",
            str(tmp_path / "cli_web.db"),
            "--traces-dir",
            str(tmp_path / "traces"),
        ]
    )
    assert rc == 0
    assert launched["host"] == "127.0.0.1"
    assert launched["port"] == 8123
    out = capsys.readouterr().out
    assert "Agent Orchestrator is running at http://127.0.0.1:8123 — press Ctrl+C to stop." in out

    launched.clear()
    rc2 = cli_main(
        [
            "web",
            "--no-browser",
            "--db",
            str(tmp_path / "cli_web2.db"),
            "--traces-dir",
            str(tmp_path / "traces2"),
        ]
    )
    assert rc2 == 0
    assert launched["port"] == 8000


def test_cli_start_uses_host_and_port_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    launched: dict[str, object] = {}

    def _fake_run(app: object, host: str, port: int, log_level: str = "info") -> None:
        launched["host"] = host
        launched["port"] = port

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    monkeypatch.setenv("HOST", "0.0.0.0")
    monkeypatch.setenv("PORT", "9091")

    rc = cli_main(
        [
            "start",
            "--no-browser",
            "--db",
            str(tmp_path / "cli_env.db"),
            "--traces-dir",
            str(tmp_path / "traces_env"),
        ]
    )
    assert rc == 0
    assert launched["host"] == "0.0.0.0"
    assert launched["port"] == 9091


def test_settings_test_connection_endpoints_use_header_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(tmp_path / "settings_test.db", tmp_path / "traces")
    client = TestClient(app)

    off_ai = client.post("/settings/test-ai", data={"ai_provider": "none"})
    assert off_ai.status_code == 200
    assert off_ai.json()["ok"] is True
    assert "offline drafter" in off_ai.json()["message"]

    dry_email = client.post("/settings/test-email", data={"email_provider": "dry_run"})
    assert dry_email.status_code == 200
    assert dry_email.json()["ok"] is True
    assert "Dry run" in dry_email.json()["message"]

    seen_requests: list[tuple[str, dict[str, str]]] = []

    class _OkHttpResp:
        def __init__(self, body: dict[str, object]) -> None:
            self._body = json.dumps(body).encode("utf-8")

        def __enter__(self) -> _OkHttpResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return self._body

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _OkHttpResp:
        seen_requests.append((req.full_url, dict(req.header_items())))
        if "generativelanguage.googleapis.com" in req.full_url:
            return _OkHttpResp({"candidates": [{"content": {"parts": [{"text": "OK"}]}}]})
        return _OkHttpResp({"data": []})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    gem_resp = client.post(
        "/settings/test-ai",
        data={
            "ai_provider": "gemini",
            "ai_api_key": "gem_secret_123",
            "ai_model": "gemini-2.5-flash",
        },
    )
    assert gem_resp.status_code == 200
    assert gem_resp.json()["ok"] is True
    assert "Connected to gemini" in gem_resp.json()["message"]

    res_resp = client.post(
        "/settings/test-email",
        data={
            "email_provider": "resend",
            "resend_api_key": "re_secret_456",
            "resend_from": "founder@orbitops.io",
        },
    )
    assert res_resp.status_code == 200
    assert res_resp.json()["ok"] is True

    gemini_url, gemini_headers = seen_requests[0]
    assert "key=" not in gemini_url
    assert {k.lower(): v for k, v in gemini_headers.items()}["x-goog-api-key"] == "gem_secret_123"
    resend_url, resend_headers = seen_requests[1]
    assert "api.resend.com" in resend_url
    assert {k.lower(): v for k, v in resend_headers.items()}["authorization"] == (
        "Bearer re_secret_456"
    )


def test_malformed_gemini_response_on_generate_shows_friendly_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(tmp_path / "bad_gemini.db", tmp_path / "traces")
    client = TestClient(app)

    client.post(
        "/settings",
        data={
            "ai_provider": "gemini",
            "ai_api_key": "gem_secret_789",
            "ai_model": "gemini-2.5-flash",
            "email_provider": "dry_run",
        },
    )

    cid = client.get("/", follow_redirects=False).headers["location"].split("/")[2]
    csv_payload = (
        b"company,website,contact_name,email,notes\n"
        b"Alpha One,alphaone.io,Alice One,alice@alphaone.io,CI latency\n"
    )
    client.post(
        f"/campaigns/{cid}/leads/upload",
        files={"file": ("leads.csv", csv_payload, "text/csv")},
    )

    class _GarbageGeminiResp:
        def __enter__(self) -> _GarbageGeminiResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b"<html>not valid json</html>"

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: _GarbageGeminiResp())
    resp = client.post(
        f"/campaigns/{cid}/generate",
        data={
            "sender_name": "Tejas",
            "sender_company": "Orbit Ops",
            "offer": "Faster CI builds",
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert f"/campaigns/{cid}/step/2" in str(resp.url)
    assert "unexpected format" in resp.text
    assert "gem_secret_789" not in resp.text
