"""Load the supplied dataset into exact tables and source-linked text chunks."""

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from zipfile import ZipFile

import pandas as pd
from pydantic import ValidationError

from app.config import DEFAULT_DATA_DIR
from app.schemas import EmailThread, SourceMetadata, TextChunk


TABLE_FILES = {
    "customers": "crm_records/customers.csv",
    "leads": "crm_records/leads.csv",
    "sales_notes": "sales/sales_notes.csv",
    "tickets": "tickets/support_tickets_80.csv",
}
TABLE_COLUMNS = {
    "customers": (
        "customer_id company_name industry country contact_name contact_email phone "
        "company_size current_status plan_interest lead_source created_at assigned_sales_rep"
    ).split(),
    "leads": (
        "lead_id company_name contact_name email interest_area budget_range urgency "
        "lead_source status notes"
    ).split(),
    "sales_notes": "note_id customer_id company_name sales_rep meeting_date note_text".split(),
    "tickets": (
        "ticket_id customer_id company_name issue_type priority subject description "
        "status created_at assigned_to resolution_note"
    ).split(),
}
TABLE_KINDS = {
    "customers": "customer", "leads": "lead", "sales_notes": "sales_note", "tickets": "ticket",
}
DATE_COLUMNS = {"customers": "created_at", "sales_notes": "meeting_date", "tickets": "created_at"}
REQUIRED_ARCHIVES = {
    "meeting_notes_15_files.zip", "faq_knowledge_docs.zip",
    "services_knowledge_docs.zip", "internal_policy_docs.zip",
    "proposal_and_feature_docs.zip",
}


@dataclass
class IngestedData:
    """Collect normalized tables, their source catalog, text chunks and warnings."""

    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    sources: dict[str, SourceMetadata] = field(default_factory=dict)
    chunks: list[TextChunk] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_date(value: str | None, location: str) -> datetime | None:
    """Parse an ISO date without inventing a timezone or replacing bad input."""
    if value is None:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{location}: invalid ISO date") from exc


def chunk_text(text: str, source: SourceMetadata, max_chars: int = 1200) -> list[TextChunk]:
    """Split at nearby text boundaries, retaining exact offsets and all words."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            for separator in ("\n\n", "\n", " "):
                boundary = text.rfind(separator, start, end)
                if boundary > start + max_chars // 2:
                    end = boundary
                    break
        span = text[start:end]
        clean = span.strip()
        if clean:
            offset = start + len(span) - len(span.lstrip())
            index = len(chunks) + 1
            chunks.append(TextChunk(
                chunk_id=f"{source.source_id}::chars:{max_chars}::chunk:{index}", source=source,
                text=clean, chunk_index=index, start_char=offset,
                end_char=offset + len(clean),
            ))
        start = end
    return chunks


def add_source(result: IngestedData, source: SourceMetadata, text: str, max_chars: int) -> None:
    """Register a unique source and produce its chunks without losing provenance."""
    if source.source_id in result.sources:
        raise ValueError(f"{source.file_path}: duplicate source identifier")
    if not text.strip():
        raise ValueError(f"{source.source_id}: empty source text")
    result.sources[source.source_id] = source
    result.chunks.extend(chunk_text(text, source, max_chars))


def load_table(root: Path, name: str, result: IngestedData, max_chars: int) -> None:
    """Validate CSV shape and keys, normalize values and retain row provenance."""
    relative = TABLE_FILES[name]
    rows = []
    seen = set()
    primary_key = TABLE_COLUMNS[name][0]
    with (root / relative).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or "source_id" in headers:
            raise ValueError(f"{relative}: duplicate or reserved column name")
        missing = set(TABLE_COLUMNS[name]) - set(headers)
        if missing:
            raise ValueError(f"{relative}: missing columns: {', '.join(sorted(missing))}")
        for row_number, raw in enumerate(reader, start=2):
            location = f"{relative}: row {row_number}"
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError(f"{location}: inconsistent CSV field count")
            row = {key: value.strip() or None for key, value in raw.items()}
            record_id = row[primary_key]
            if not record_id or record_id in seen:
                raise ValueError(f"{location}: missing or duplicate {primary_key}")
            seen.add(record_id)
            if "customer_id" in row and not row["customer_id"]:
                raise ValueError(f"{location}: missing customer_id")
            date_column = DATE_COLUMNS.get(name)
            date = parse_date(row[date_column], location) if date_column else None
            if date_column:
                row[date_column] = date
                if date is None:
                    result.warnings.append(f"{location}: missing {date_column}; date left unknown")
            if name == "customers" and row["company_size"] is not None:
                try:
                    row["company_size"] = int(row["company_size"])
                except ValueError as exc:
                    raise ValueError(f"{location}: company_size must be an integer") from exc
                if row["company_size"] < 0:
                    raise ValueError(f"{location}: company_size cannot be negative")
            if name == "tickets" and row["resolution_note"] == "-":
                row["resolution_note"] = None
            source = SourceMetadata(
                source_id=f"{relative}#{quote(record_id, safe='')}",
                kind=TABLE_KINDS[name], file_path=relative, record_id=record_id,
                customer_id=row.get("customer_id"), company_name=row["company_name"],
                date=date, row_number=row_number,
            )
            text = "\n".join(
                f"{key}: {value.isoformat() if isinstance(value, datetime) else value}"
                for key, value in row.items() if value is not None
            )
            add_source(result, source, text, max_chars)
            row["source_id"] = source.source_id
            rows.append(row)
    if not rows:
        raise ValueError(f"{relative}: no records")
    table = pd.DataFrame(rows, columns=[*headers, "source_id"], dtype=object)
    if name == "customers":
        table["company_size"] = pd.array(table["company_size"], dtype="Int64")
    result.tables[name] = table


def load_emails(root: Path, result: IngestedData, max_chars: int) -> None:
    """Load email messages in file order with thread and message-level sources."""
    relative = "emails/email_threads.json"
    raw = json.loads((root / relative).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{relative}: expected a nonempty list of threads")
    seen = set()
    for position, item in enumerate(raw, start=1):
        try:
            thread = EmailThread.model_validate(item)
        except ValidationError as exc:
            raise ValueError(f"{relative}: invalid structure in thread {position}") from exc
        if thread.thread_id in seen:
            raise ValueError(f"{relative}: duplicate thread_id")
        seen.add(thread.thread_id)
        previous_date = None
        for index, message in enumerate(thread.messages, start=1):
            date = parse_date(message.timestamp, f"{relative}: thread {position}, message {index}")
            if previous_date and date:
                if (previous_date.tzinfo is None) != (date.tzinfo is None):
                    raise ValueError(f"{relative}: mixed timezone conventions in thread {position}")
                if date < previous_date:
                    result.warnings.append(
                        f"{relative}: thread {position} has out-of-order messages; file order retained"
                    )
            previous_date = date
            source = SourceMetadata(
                source_id=f"{relative}#{quote(thread.thread_id, safe='')}/message:{index}",
                kind="email", file_path=relative, record_id=thread.thread_id,
                customer_id=thread.customer_id, company_name=thread.company_name,
                date=date, message_index=index,
            )
            text = (
                f"Subject: {thread.subject}\nThread ID: {thread.thread_id}\n"
                f"Customer ID: {thread.customer_id}\nCompany: {thread.company_name}\n"
                f"From: {message.from_name} <{message.from_email}>\n"
                f"To: {message.to_name} <{message.to_email}>\n"
                f"Date: {message.timestamp}\n\n{message.body}"
            )
            add_source(result, source, text, max_chars)


def load_archive(root: Path, path: Path, result: IngestedData, max_chars: int) -> None:
    """Read ZIP text in memory and extract explicit meeting metadata only."""
    relative = path.relative_to(root).as_posix()
    with ZipFile(path) as archive:
        seen = set()
        for member in sorted(archive.infolist(), key=lambda entry: entry.filename):
            name = member.filename
            parts = PurePosixPath(name)
            if member.is_dir() or "__MACOSX" in parts.parts or parts.name.startswith("."):
                continue
            if parts.is_absolute() or ".." in parts.parts or "\\" in name:
                raise ValueError(f"{relative}: unsafe archive member path")
            if name in seen:
                raise ValueError(f"{relative}: duplicate archive member")
            seen.add(name)
            if parts.suffix.lower() != ".txt":
                raise ValueError(f"{relative}: unsupported archive member format: {name}")
            if member.file_size > 10_000_000:
                raise ValueError(f"{relative}: text member exceeds 10 MB limit")
            text = archive.read(member).decode("utf-8-sig")
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            meeting = path.name == "meeting_notes_15_files.zip"
            header = text.split("\n\n", 1)[0]
            fields = re.findall(r"^(Client|Customer ID|Date):[ \t]*(.*)$", header, re.MULTILINE)
            metadata = dict(fields) if meeting else {}
            if meeting and len(fields) != len(metadata):
                raise ValueError(f"{relative}!{name}: duplicate meeting metadata field")
            if meeting and any(
                not metadata.get(key, "").strip() for key in ("Client", "Customer ID", "Date")
            ):
                raise ValueError(f"{relative}!{name}: missing meeting identity or date")
            source = SourceMetadata(
                source_id=f"{relative}!{quote(name, safe='/')}",
                kind="meeting_note" if meeting else "document",
                file_path=relative, archive_member=name,
                customer_id=metadata.get("Customer ID", "").strip() or None,
                company_name=metadata.get("Client", "").strip() or None,
                date=parse_date(metadata["Date"].strip(), f"{relative}!{name}") if meeting else None,
            )
            add_source(result, source, text, max_chars)
        if not seen:
            raise ValueError(f"{relative}: no text documents")


def validate_relationships(result: IngestedData) -> None:
    """Reject orphan references and flag ambiguous names without merging records."""
    customers = result.tables["customers"]
    names = dict(zip(customers["customer_id"], customers["company_name"]))
    for source in result.sources.values():
        if source.customer_id is None:
            continue
        if source.customer_id not in names:
            raise ValueError(f"{source.source_id}: unknown customer_id")
        if source.company_name != names[source.customer_id]:
            result.warnings.append(
                f"{source.source_id}: company name differs from customer record; ID link retained"
            )
    for ids in customers.groupby("company_name", dropna=True)["customer_id"].agg(list):
        if len(ids) > 1:
            result.warnings.append(
                f"Duplicate customer company name for {', '.join(ids)}; records kept separate"
            )
    customer_names = set(names.values())
    for row in result.tables["leads"].to_dict(orient="records"):
        if row["company_name"] is not None and row["company_name"] in customer_names:
            result.warnings.append(
                f"{row['source_id']}: company name overlaps a customer; lead remains unlinked"
            )


def load_dataset(data_dir: str | Path = DEFAULT_DATA_DIR, max_chars: int = 1200) -> IngestedData:
    """Load the complete supplied dataset or fail explicitly on invalid input."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    root = Path(data_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    archives = sorted(root.rglob("*.zip"))
    missing = REQUIRED_ARCHIVES - {path.name for path in archives}
    if missing:
        raise FileNotFoundError(f"Missing dataset archives: {', '.join(sorted(missing))}")
    result = IngestedData()
    for name in TABLE_FILES:
        load_table(root, name, result, max_chars)
    load_emails(root, result, max_chars)
    for path in archives:
        load_archive(root, path, result, max_chars)
    validate_relationships(result)
    return result
