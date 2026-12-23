from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import Field

from agent_orchestrator.db import Database
from agent_orchestrator.email_sender import (
    DryRunEmailSender,
    EmailDeliveryFatalError,
    EmailDeliveryTransientError,
    EmailSender,
    ResendEmailSender,
    SmtpEmailSender,
)
from agent_orchestrator.providers import EnvAdapterProvider, ProviderConfigError, ProviderError
from agent_orchestrator.types import StrictModel, utc_now

_SETTINGS_KEY = "web_app_settings"


class AppSettings(StrictModel):
    """Persisted configuration for optional AI drafting and email sending."""

    ai_provider: Literal["none", "gemini", "openai"] = "none"
    ai_api_key: str = ""
    ai_model: str = ""
    email_provider: Literal["dry_run", "smtp", "resend"] = "dry_run"
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_use_tls: bool = True
    resend_api_key: str = ""
    resend_from: str = ""


def _mask_secret(secret: str) -> str:
    cleaned = secret.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 4:
        return "••••"
    return f"••••{cleaned[-4:]}"


class SettingsStore:
    """SQLite persistence for UI settings with masked public projections."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def load(self) -> AppSettings:
        """Load persisted AppSettings or return safe defaults."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?;",
                (_SETTINGS_KEY,),
            ).fetchone()
        if row is None:
            return AppSettings()
        return AppSettings.model_validate(json.loads(row["value_json"]))

    def save(self, settings: AppSettings) -> AppSettings:
        """Persist validated AppSettings to SQLite."""
        now_iso = utc_now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at;
                """,
                (_SETTINGS_KEY, settings.model_dump_json(), now_iso),
            )
        return settings

    def public_view(self, settings: AppSettings | None = None) -> dict[str, Any]:
        """Return template-safe settings without exposing raw API keys or passwords."""
        cfg = settings or self.load()
        return {
            "ai_provider": cfg.ai_provider,
            "ai_model": cfg.ai_model,
            "has_ai_key": bool(cfg.ai_api_key.strip()),
            "ai_key_masked": _mask_secret(cfg.ai_api_key),
            "email_provider": cfg.email_provider,
            "smtp_host": cfg.smtp_host,
            "smtp_port": cfg.smtp_port,
            "smtp_user": cfg.smtp_user,
            "has_smtp_password": bool(cfg.smtp_password.strip()),
            "smtp_password_masked": _mask_secret(cfg.smtp_password),
            "smtp_from": cfg.smtp_from,
            "smtp_use_tls": cfg.smtp_use_tls,
            "has_resend_key": bool(cfg.resend_api_key.strip()),
            "resend_key_masked": _mask_secret(cfg.resend_api_key),
            "resend_from": cfg.resend_from,
        }

    def build_email_sender(self, settings: AppSettings | None = None) -> EmailSender:
        """Build the configured EmailSender, defaulting to DryRunEmailSender."""
        cfg = settings or self.load()
        if cfg.email_provider == "smtp":
            return SmtpEmailSender(
                host=cfg.smtp_host,
                port=cfg.smtp_port,
                username=cfg.smtp_user,
                password=cfg.smtp_password,
                from_address=cfg.smtp_from,
                use_tls=cfg.smtp_use_tls,
            )
        if cfg.email_provider == "resend":
            return ResendEmailSender(
                api_key=cfg.resend_api_key,
                from_address=cfg.resend_from,
            )
        return DryRunEmailSender()

    def test_ai_connection(self, settings: AppSettings | None = None) -> tuple[bool, str]:
        """Test AI drafting configuration safely and return plain-English feedback."""
        cfg = settings or self.load()
        if cfg.ai_provider == "none" or not cfg.ai_api_key.strip():
            return True, "Using built-in offline drafter (no API key needed)."
        try:
            adapter = EnvAdapterProvider(
                cfg.ai_provider,
                api_key=cfg.ai_api_key,
                model_name=cfg.ai_model or None,
            )
            return True, adapter.test_connection()
        except (ProviderConfigError, ProviderError, ValueError) as exc:
            return False, str(exc)

    def test_email_connection(self, settings: AppSettings | None = None) -> tuple[bool, str]:
        """Test email delivery settings without sending any external message."""
        cfg = settings or self.load()
        if cfg.email_provider == "dry_run":
            return True, "Dry run mode is active — emails will be simulated locally."
        try:
            sender = self.build_email_sender(cfg)
            if isinstance(sender, (SmtpEmailSender, ResendEmailSender)):
                return True, sender.test_connection()
            return True, "Dry run mode is active."
        except (EmailDeliveryFatalError, EmailDeliveryTransientError, ValueError) as exc:
            return False, str(exc)
