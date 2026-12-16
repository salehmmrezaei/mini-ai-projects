"""Validated ingestion, structured-query and text-retrieval contracts."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


SourceKind = Literal["customer", "lead", "sales_note", "ticket", "email", "meeting_note", "document"]
InformationRequest = Literal[
    "Confirmed project scope and selected modules",
    "An approved pricing quote and currency",
    "A confirmed implementation timeline",
    "Estimated onboarding effort and responsibilities",
    "Required integrations and data readiness",
    "Decision-maker and approval status",
    "Applicable contract or support agreement",
    "Actual first-response and resolution timestamps",
    "Support hours, timezone and holiday calendar",
    "A source explicitly providing the requested details",
]


class SourceMetadata(BaseModel):
    """Locate one original record, email message or archived document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(min_length=1)
    kind: SourceKind
    file_path: str = Field(min_length=1)
    record_id: str | None = None
    customer_id: str | None = None
    company_name: str | None = None
    date: datetime | None = None
    archive_member: str | None = None
    row_number: int | None = Field(default=None, ge=2)
    message_index: int | None = Field(default=None, ge=1)


class TextChunk(BaseModel):
    """Keep a bounded text span attached to its original source and offsets."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    source: SourceMetadata
    text: str = Field(min_length=1)
    chunk_index: int = Field(ge=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)


class EmailMessage(BaseModel):
    """Validate the required message fields without reordering a conversation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    from_name: str = Field(min_length=1)
    from_email: str = Field(min_length=1)
    to_name: str = Field(min_length=1)
    to_email: str = Field(min_length=1)
    timestamp: str = Field(min_length=1)
    body: str = Field(min_length=1)


class EmailThread(BaseModel):
    """Validate a thread's identity, customer reference and ordered messages."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    thread_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)
    company_name: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    messages: list[EmailMessage] = Field(min_length=1)


class RecordFilter(BaseModel):
    """Describe one allowed comparison; field and value types are checked at execution."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    field: str = Field(min_length=1)
    operator: Literal["eq", "ne", "in", "contains", "gt", "gte", "lt", "lte", "is_missing"] = "eq"
    value: str | int | float | bool | None | list[str | int | float | bool | None] = None


class StructuredQuery(BaseModel):
    """Restrict exact queries to known tables, AND filters and a customer-ID join."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    table: Literal["customers", "leads", "sales_notes", "tickets"]
    operation: Literal["select", "count"] = "select"
    filters: tuple[RecordFilter, ...] = ()
    include_customer: bool = False
    distinct: str | None = Field(default=None, min_length=1)


class StructuredResult(BaseModel):
    """Return complete exact counts and the source IDs supporting the result."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]]
    total_count: int = Field(ge=0)
    source_ids: list[str]


class SearchScope(BaseModel):
    """Limit text retrieval by explicit customer, source kinds or source locators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    customer_id: str | None = Field(default=None, min_length=1)
    kinds: tuple[SourceKind, ...] = ()
    source_ids: tuple[str, ...] = ()


class SearchHit(BaseModel):
    """Carry retrieved evidence and a ranking score, which is not answer confidence."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    chunk: TextChunk
    score: float = Field(ge=0)
    method: Literal["keyword", "semantic", "hybrid"]


class TextSearch(BaseModel):
    """Describe a bounded read-only search with a controller-defined scope."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=600)
    scope: Literal["documents", "customer", "all"] = "documents"


class QueryPlan(BaseModel):
    """Route a task to a bounded list of existing retrieval operations."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    task: Literal["account_brief", "question", "record_query", "email_draft"]
    customer_reference: str | None = Field(default=None, min_length=1)
    thread_id: str | None = Field(default=None, min_length=1)
    structured_queries: tuple[StructuredQuery, ...] = Field(default=(), max_length=3)
    searches: tuple[TextSearch, ...] = Field(default=(), max_length=3)
    clarification: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def require_operations(self) -> "QueryPlan":
        """Reject empty routes instead of inventing an answer or fallback operation."""
        if self.clarification:
            if self.structured_queries or self.searches:
                raise ValueError("A clarification plan must not contain retrieval operations")
            return self
        if self.task == "record_query" and not self.structured_queries:
            raise ValueError("record_query requires at least one structured query")
        if self.task in {"account_brief", "email_draft"} and not (
            self.customer_reference or self.thread_id
        ):
            raise ValueError("This task needs a customer reference, thread ID, or clarification")
        if self.task == "question" and not (
            self.customer_reference or self.thread_id or self.structured_queries or self.searches
        ):
            raise ValueError("question requires evidence retrieval or clarification")
        return self


class ModelUsage(BaseModel):
    """Report observed local inference usage without estimating unavailable counts."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: str
    input_tokens: int | None = Field(default=None, ge=0, strict=True)
    output_tokens: int | None = Field(default=None, ge=0, strict=True)
    elapsed_ms: float = Field(ge=0)
    cost_usd: float = 0.0


class LLMResult(BaseModel):
    """Keep provider text separate from the usage required by orchestration."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1)
    usage: ModelUsage


class StructuredEvidence(BaseModel):
    """Preserve the effective filters and complete exact result for one query."""

    query: StructuredQuery
    result: StructuredResult


class EvidenceContext(BaseModel):
    """Expose bounded evidence and explicit omissions before answer generation."""

    text: str
    sources: tuple[SourceMetadata, ...] = ()
    included_chunk_ids: tuple[str, ...] = ()
    omitted_chunks: int = Field(default=0, ge=0)
    omitted_records: int = Field(default=0, ge=0)
    token_upper_bound: int = Field(ge=0)
    token_budget: int = Field(ge=1)


class PreparedRequest(BaseModel):
    """Return a retrieval trace or clarification, without a generated final answer."""

    question: str
    status: Literal["ready", "clarification"]
    plan: QueryPlan | None = None
    customer_id: str | None = None
    thread_id: str | None = None
    structured: tuple[StructuredEvidence, ...] = ()
    context: EvidenceContext | None = None
    clarification: str | None = None
    warnings: tuple[str, ...] = ()
    usage: ModelUsage | None = None
    planner_attempts: int = 0


class EvidenceCitation(BaseModel):
    """Require a visible evidence identifier and an excerpt copied from that evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    evidence_id: str = Field(min_length=1, max_length=20)
    quote: str = Field(min_length=3, max_length=300)


class GroundedClaim(BaseModel):
    """Attach supporting evidence to each generated factual statement or paragraph."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=500)
    citations: tuple[EvidenceCitation, ...] = Field(min_length=1, max_length=2)


class GeneratedAnswer(BaseModel):
    """Constrain factual output while allowing explicit gaps and uncertainty."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    status: Literal["answered", "insufficient_data"]
    claims: tuple[GroundedClaim, ...] = Field(default=(), max_length=6)
    missing_information: tuple[InformationRequest, ...] = Field(default=(), max_length=6)
    uncertainties: tuple[str, ...] = Field(default=(), max_length=6)

    @model_validator(mode="after")
    def require_supported_content(self) -> "GeneratedAnswer":
        """Disallow an answered response without facts or an unexplained abstention."""
        if self.status == "answered" and not self.claims:
            raise ValueError("An answered response requires cited claims")
        if self.status == "insufficient_data" and not self.missing_information:
            raise ValueError("Explain what information is missing")
        return self


class SupportReview(BaseModel):
    """Record independent semantic checks rather than equating valid IDs with support."""

    model_config = ConfigDict(extra="forbid", strict=True)

    supported_claims: list[bool]
    auxiliary_supported: bool
    addresses_request: bool
    conflicts_handled: bool


class StructuredReview(BaseModel):
    """Check whether exact query filters actually represent the user's requested condition."""

    model_config = ConfigDict(extra="forbid", strict=True)

    matches_request: bool
    missing_fields: list[str] = Field(default_factory=list, max_length=6)


class CitedSource(BaseModel):
    """Map a rendered numeric reference to an original file or record locator."""

    number: int = Field(ge=1)
    source: SourceMetadata
    evidence_ids: tuple[str, ...] = ()


class AnswerResponse(BaseModel):
    """Return validated prose, optional reply text, sources and observed usage."""

    status: Literal["answered", "partial", "insufficient_data", "clarification", "validation_failed"]
    answer: str
    email_draft: str | None = None
    claims: tuple[GroundedClaim, ...] = ()
    sources: tuple[CitedSource, ...] = ()
    missing_information: tuple[str, ...] = ()
    uncertainties: tuple[str, ...] = ()
    structured: tuple[StructuredEvidence, ...] = ()
    warnings: tuple[str, ...] = ()
    verification: Literal["deterministic", "model_reviewed", "not_applicable", "failed"]
    usage: ModelUsage | None = None
    generation_attempts: int = 0
