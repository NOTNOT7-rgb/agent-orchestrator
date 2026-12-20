from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from agent_orchestrator.providers import OFFLINE_CATALOG
from agent_orchestrator.types import (
    CampaignLeadInput,
    LeadId,
    StrictModel,
    extract_domain,
    is_valid_email,
)

_COLUMN_ALIASES: dict[str, set[str]] = {
    "company": {
        "company",
        "company_name",
        "organization",
        "org",
        "account",
        "business",
        "client",
        "companyname",
    },
    "website": {
        "website",
        "web",
        "url",
        "site",
        "domain",
        "company_website",
        "homepage",
        "link",
        "company_url",
    },
    "contact_name": {
        "contact_name",
        "contact",
        "name",
        "full_name",
        "person",
        "recipient",
        "recipient_name",
        "contactname",
    },
    "first_name": {"first_name", "firstname", "first"},
    "last_name": {"last_name", "lastname", "last"},
    "email": {
        "email",
        "email_address",
        "e_mail",
        "work_email",
        "contact_email",
        "recipient_email",
        "mail",
    },
    "notes": {
        "notes",
        "note",
        "context",
        "details",
        "pain_points",
        "hook",
        "comments",
        "description",
    },
}


class RowValidationError(StrictModel):
    row_number: int
    message: str


class LeadImportResult(StrictModel):
    leads: list[CampaignLeadInput]
    errors: list[RowValidationError]


def _normalize_header(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def _map_headers(raw_headers: list[Any]) -> dict[str, int]:
    mapped: dict[str, int] = {}
    for idx, raw in enumerate(raw_headers):
        norm = _normalize_header(raw)
        if not norm:
            continue
        for canonical, aliases in _COLUMN_ALIASES.items():
            if norm in aliases and canonical not in mapped:
                mapped[canonical] = idx
                break
    return mapped


def _cell(row: list[Any], idx: int | None) -> str:
    if idx is None or idx >= len(row):
        return ""
    val = row[idx]
    return "" if val is None else str(val).strip()


def _read_csv_rows(content: bytes) -> list[list[Any]]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    sample = text[:2048]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    return [list(row) for row in reader]


def _read_xlsx_rows(content: bytes) -> list[list[Any]]:
    wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    try:
        ws = wb.active
        if ws is None:
            return []
        return [list(row) for row in ws.iter_rows(values_only=True)]
    finally:
        wb.close()


def parse_leads_file(filename: str, content: bytes) -> LeadImportResult:
    """Parse a CSV or XLSX file forgivingly and report row-level validation errors."""
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".csv":
        raw_rows = _read_csv_rows(content)
    elif suffix in {".xlsx", ".xlsm"}:
        try:
            raw_rows = _read_xlsx_rows(content)
        except Exception as exc:
            return LeadImportResult(
                leads=[],
                errors=[
                    RowValidationError(
                        row_number=1,
                        message=f"Could not read Excel file: {exc}",
                    )
                ],
            )
    else:
        return LeadImportResult(
            leads=[],
            errors=[
                RowValidationError(
                    row_number=1,
                    message="Please upload a .csv or .xlsx spreadsheet file.",
                )
            ],
        )

    non_empty_rows = [row for row in raw_rows if any(str(c or "").strip() for c in row)]
    if not non_empty_rows:
        return LeadImportResult(
            leads=[],
            errors=[RowValidationError(row_number=1, message="The uploaded file is empty.")],
        )

    header_map = _map_headers(non_empty_rows[0])
    missing_cols: list[str] = []
    if "company" not in header_map:
        missing_cols.append("company")
    if "email" not in header_map:
        missing_cols.append("email")
    if "contact_name" not in header_map and "first_name" not in header_map:
        missing_cols.append("contact_name")
    if missing_cols:
        return LeadImportResult(
            leads=[],
            errors=[
                RowValidationError(
                    row_number=1,
                    message=(
                        "Missing required column(s): "
                        f"{', '.join(missing_cols)}. Expected columns: company, website, "
                        "contact_name, email, notes."
                    ),
                )
            ],
        )

    leads: list[CampaignLeadInput] = []
    errors: list[RowValidationError] = []
    seen_domains: set[str] = set()

    for row_idx, row in enumerate(non_empty_rows[1:], start=2):
        if not any(str(c or "").strip() for c in row):
            continue

        company = _cell(row, header_map.get("company"))
        website = _cell(row, header_map.get("website"))
        contact_name = _cell(row, header_map.get("contact_name"))
        if not contact_name:
            first = _cell(row, header_map.get("first_name"))
            last = _cell(row, header_map.get("last_name"))
            contact_name = f"{first} {last}".strip()
        email = _cell(row, header_map.get("email"))
        notes = _cell(row, header_map.get("notes"))

        if not company:
            errors.append(RowValidationError(row_number=row_idx, message="Missing company name."))
            continue
        if not contact_name:
            errors.append(
                RowValidationError(
                    row_number=row_idx,
                    message=f"Missing contact name for {company}.",
                )
            )
            continue
        if not email:
            errors.append(
                RowValidationError(
                    row_number=row_idx,
                    message=f"Missing email address for {contact_name} ({company}).",
                )
            )
            continue
        if not is_valid_email(email):
            errors.append(
                RowValidationError(
                    row_number=row_idx,
                    message=f"Invalid email address {email!r} for {company}.",
                )
            )
            continue

        domain_source = website or email
        try:
            domain = extract_domain(domain_source)
        except ValueError:
            errors.append(
                RowValidationError(
                    row_number=row_idx,
                    message=f"Invalid website or domain {domain_source!r} for {company}.",
                )
            )
            continue

        if domain in seen_domains:
            errors.append(
                RowValidationError(
                    row_number=row_idx,
                    message=f"Duplicate company domain {domain!r} skipped.",
                )
            )
            continue
        seen_domains.add(domain)

        canonical_website = website if "://" in website else f"https://{domain}"
        leads.append(
            CampaignLeadInput(
                lead_id=LeadId(f"csv_lead_{len(leads) + 1:03d}"),
                company_name=company,
                website=canonical_website,
                domain=domain,
                contact_name=contact_name,
                email=email,
                notes=notes,
            )
        )

    return LeadImportResult(leads=leads, errors=errors)


def demo_campaign_leads(limit: int = 5) -> list[CampaignLeadInput]:
    """Return a clean sample lead set derived from OFFLINE_CATALOG."""
    sample = list(OFFLINE_CATALOG.values())[:limit]
    return [
        CampaignLeadInput(
            lead_id=rec.lead_id,
            company_name=rec.company_name,
            website=rec.source_url,
            domain=rec.domain,
            contact_name=rec.decision_maker_name,
            email=rec.decision_maker_email,
            notes=rec.personalization_hook,
        )
        for rec in sample
    ]
