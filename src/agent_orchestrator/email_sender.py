from __future__ import annotations

import json
import smtplib
import urllib.error
import urllib.request
from email.message import EmailMessage
from typing import Literal, Protocol

from agent_orchestrator.types import EmailDraft, IdempotencyKey, StrictModel, is_valid_email


class EmailDeliveryTransientError(RuntimeError):
    """Raised when external mail delivery hits a temporary network or 429/5xx error."""


class EmailDeliveryFatalError(RuntimeError):
    """Raised when external mail delivery fails due to invalid credentials or config."""


class DeliveryResult(StrictModel):
    provider_message_id: str
    status: Literal["sent", "failed"] = "sent"
    delivery_mode: Literal["dry_run", "smtp", "resend"] = "dry_run"
    error_message: str | None = None


class EmailSender(Protocol):
    """Protocol implemented by dry-run and real email dispatch adapters."""

    mode: Literal["dry_run", "smtp", "resend"]

    def send(self, draft: EmailDraft, idempotency_key: IdempotencyKey) -> DeliveryResult:
        """Dispatch a single approved email draft or return a per-row failure."""


class DryRunEmailSender:
    """Simulates sending without contacting any external mail server."""

    mode: Literal["dry_run", "smtp", "resend"] = "dry_run"

    def send(self, draft: EmailDraft, idempotency_key: IdempotencyKey) -> DeliveryResult:
        if not is_valid_email(draft.recipient_email):
            return DeliveryResult(
                provider_message_id=f"invalid_{draft.draft_id}",
                status="failed",
                delivery_mode="dry_run",
                error_message=f"Invalid recipient email address: {draft.recipient_email}",
            )
        return DeliveryResult(
            provider_message_id=f"msg_{draft.draft_id}_{idempotency_key[-8:]}",
            status="sent",
            delivery_mode="dry_run",
        )


class SmtpEmailSender:
    """Real email sender backed by stdlib smtplib with TLS and per-row validation."""

    mode: Literal["dry_run", "smtp", "resend"] = "smtp"

    def __init__(
        self,
        *,
        host: str,
        port: int,
        username: str,
        password: str,
        from_address: str,
        use_tls: bool = True,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.host = host.strip()
        self.port = int(port)
        self.username = username.strip()
        self.password = password
        self.from_address = from_address.strip()
        self.use_tls = use_tls
        self.timeout_seconds = timeout_seconds
        if "\r" in self.host or "\n" in self.host:
            raise EmailDeliveryFatalError("SMTP host must not contain newline characters.")
        if "\r" in self.from_address or "\n" in self.from_address:
            raise EmailDeliveryFatalError(
                "SMTP From address must not contain newline characters."
            )
        if "\r" in self.username or "\n" in self.username:
            raise EmailDeliveryFatalError("SMTP username must not contain newline characters.")

    def _open_client(self) -> smtplib.SMTP:
        if not self.host:
            raise EmailDeliveryFatalError("SMTP host is required.")
        if not is_valid_email(self.from_address):
            raise EmailDeliveryFatalError("SMTP From address must be a valid email address.")
        client: smtplib.SMTP = (
            smtplib.SMTP_SSL(self.host, self.port, timeout=self.timeout_seconds)
            if self.port == 465
            else smtplib.SMTP(self.host, self.port, timeout=self.timeout_seconds)
        )
        client.ehlo()
        if self.use_tls and self.port != 465:
            client.starttls()
            client.ehlo()
        if self.username:
            client.login(self.username, self.password)
        return client

    def test_connection(self) -> str:
        """Verify SMTP connectivity and authentication without sending an email."""
        try:
            with self._open_client() as client:
                client.noop()
            return f"Connected to SMTP server {self.host}:{self.port}."
        except smtplib.SMTPAuthenticationError as exc:
            raise EmailDeliveryFatalError(
                "SMTP username or password was rejected by the server."
            ) from exc
        except (smtplib.SMTPException, OSError) as exc:
            raise EmailDeliveryTransientError(f"Could not connect to SMTP server: {exc}") from exc

    def send(self, draft: EmailDraft, idempotency_key: IdempotencyKey) -> DeliveryResult:
        if not is_valid_email(draft.recipient_email):
            return DeliveryResult(
                provider_message_id=f"invalid_{draft.draft_id}",
                status="failed",
                delivery_mode="smtp",
                error_message=f"Invalid recipient email address: {draft.recipient_email}",
            )

        msg = EmailMessage()
        msg["Subject"] = draft.subject.replace("\r", " ").replace("\n", " ").strip()
        msg["From"] = self.from_address
        msg["To"] = draft.recipient_email.strip()
        msg["X-Idempotency-Key"] = str(idempotency_key)
        msg.set_content(draft.body)

        try:
            with self._open_client() as client:
                client.send_message(msg)
            return DeliveryResult(
                provider_message_id=f"smtp_{draft.draft_id}_{idempotency_key[-8:]}",
                status="sent",
                delivery_mode="smtp",
            )
        except smtplib.SMTPAuthenticationError as exc:
            raise EmailDeliveryFatalError(
                "SMTP authentication failed — verify username and password in Settings."
            ) from exc
        except smtplib.SMTPRecipientsRefused:
            return DeliveryResult(
                provider_message_id=f"refused_{draft.draft_id}",
                status="failed",
                delivery_mode="smtp",
                error_message=f"Recipient refused by mail server: {draft.recipient_email}",
            )
        except smtplib.SMTPDataError as exc:
            if 500 <= exc.smtp_code < 600:
                return DeliveryResult(
                    provider_message_id=f"rejected_{draft.draft_id}",
                    status="failed",
                    delivery_mode="smtp",
                    error_message=f"Mail server rejected message ({exc.smtp_code}).",
                )
            raise EmailDeliveryTransientError(
                f"Temporary SMTP error ({exc.smtp_code}): {exc}"
            ) from exc
        except (smtplib.SMTPException, OSError, TimeoutError) as exc:
            raise EmailDeliveryTransientError(f"Temporary SMTP delivery failure: {exc}") from exc


class ResendEmailSender:
    """Real email sender backed by the Resend HTTP API using Bearer authentication."""

    mode: Literal["dry_run", "smtp", "resend"] = "resend"

    def __init__(
        self,
        *,
        api_key: str,
        from_address: str,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.from_address = from_address.strip()
        self.timeout_seconds = timeout_seconds
        if "\r" in self.api_key or "\n" in self.api_key:
            raise EmailDeliveryFatalError("Resend API key must not contain newline characters.")
        if "\r" in self.from_address or "\n" in self.from_address:
            raise EmailDeliveryFatalError(
                "Resend From address must not contain newline characters."
            )

    def test_connection(self) -> str:
        """Check Resend API authentication cleanly via GET /domains."""
        if not self.api_key:
            raise EmailDeliveryFatalError("Resend API key is required.")
        if not is_valid_email(self.from_address):
            raise EmailDeliveryFatalError("Resend From address must be a valid email address.")
        req = urllib.request.Request(
            "https://api.resend.com/domains",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                resp.read()
            return "Resend API key verified."
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                raise EmailDeliveryFatalError("Resend API key was rejected (401/403).") from exc
            raise EmailDeliveryTransientError(f"Resend returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise EmailDeliveryTransientError(f"Could not reach Resend API: {exc}") from exc

    def send(self, draft: EmailDraft, idempotency_key: IdempotencyKey) -> DeliveryResult:
        if not is_valid_email(draft.recipient_email):
            return DeliveryResult(
                provider_message_id=f"invalid_{draft.draft_id}",
                status="failed",
                delivery_mode="resend",
                error_message=f"Invalid recipient email address: {draft.recipient_email}",
            )
        if not self.api_key:
            raise EmailDeliveryFatalError("Resend API key is required.")
        if not is_valid_email(self.from_address):
            raise EmailDeliveryFatalError("Resend From address must be a valid email address.")

        payload = {
            "from": self.from_address,
            "to": [draft.recipient_email.strip()],
            "subject": draft.subject.replace("\r", " ").replace("\n", " ").strip(),
            "text": draft.body,
        }
        req = urllib.request.Request(
            "https://api.resend.com/emails",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Idempotency-Key": str(idempotency_key),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:200]
            if exc.code in {401, 403}:
                raise EmailDeliveryFatalError(
                    "Resend rejected the API key — check Settings."
                ) from exc
            if exc.code == 429 or 500 <= exc.code < 600:
                raise EmailDeliveryTransientError(
                    f"Resend temporary error (HTTP {exc.code}): {err_body}"
                ) from exc
            return DeliveryResult(
                provider_message_id=f"rejected_{draft.draft_id}",
                status="failed",
                delivery_mode="resend",
                error_message=f"Resend rejected recipient ({exc.code}): {err_body or exc.reason}",
            )
        except (urllib.error.URLError, TimeoutError) as exc:
            raise EmailDeliveryTransientError(f"Resend network failure: {exc}") from exc

        try:
            data = json.loads(raw_body)
            message_id = str(data["id"]).strip()
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            return DeliveryResult(
                provider_message_id=f"malformed_{draft.draft_id}",
                status="failed",
                delivery_mode="resend",
                error_message=f"Unexpected response from Resend API: {exc}",
            )

        return DeliveryResult(
            provider_message_id=message_id,
            status="sent",
            delivery_mode="resend",
        )
