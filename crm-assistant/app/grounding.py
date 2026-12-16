"""Build generation evidence, validate citations and render sourced responses."""

import json
import re
from dataclasses import dataclass

from app.config import AppSettings
from app.ingestion import TABLE_FILES, TABLE_KINDS, chunk_text
from app.prompts import ANSWER_SYSTEM, REVIEW_SYSTEM
from app.retrieval import keyword_search
from app.schemas import (
    AnswerResponse, CitedSource, EvidenceCitation, GeneratedAnswer, GroundedClaim,
    PreparedRequest, SourceMetadata, SupportReview,
)


class GroundingError(ValueError):
    """Reject unchecked facts, invalid citations or an oversized verification input."""


@dataclass(frozen=True)
class EvidenceUnit:
    """Map a short model-facing identifier to visible text and original source locations."""

    text: str
    sources: tuple[SourceMetadata, ...]
    excerpted: bool = False

    def payload(self) -> dict:
        """Include source scope and date without repeating large provenance sidecars."""
        source = self.sources[0]
        return {"text": self.text, "kind": source.kind, "customer_id": source.customer_id,
                "date": source.date.isoformat() if source.date else None,
                "label": source.archive_member or source.record_id or source.file_path,
                "message_index": source.message_index, "excerpted": self.excerpted}


def evidence_units(prepared: PreparedRequest) -> dict[str, EvidenceUnit]:
    """Use only included chunks/rows while preserving authoritative exact query counts."""
    if prepared.context is None:
        return {}
    context = json.loads(prepared.context.text)
    catalog = {source.source_id: source for source in prepared.context.sources}
    units = {}
    for index, (summary, entry) in enumerate(zip(context["structured"], prepared.structured), start=1):
        query = entry.query
        tables = [query.table, "customers"] if query.include_customer else [query.table]
        sources = tuple(SourceMetadata(
            source_id=TABLE_FILES[table], kind=TABLE_KINDS[table], file_path=TABLE_FILES[table],
        ) for table in tables)
        rows = [{key: value for key, value in row.items()
                 if key not in {"source_id", "customer_source_id"}} for row in summary["records"]]
        text = (
            f"Table: {query.table}\nOperation: {query.operation}\n"
            f"Filters: {json.dumps([rule.model_dump(mode='json') for rule in query.filters])}\n"
            f"Distinct field: {query.distinct}\nTotal matching results: {entry.result.total_count}\n"
            f"Visible rows: {json.dumps(rows, ensure_ascii=False)}"
        )
        units[f"Q{index}"] = EvidenceUnit(text=text, sources=sources)
    for index, entry in enumerate(context["evidence"], start=1):
        source = catalog[entry["source_id"]]
        text = entry["text"]
        excerpted = source.kind == "document" and len(text) > 480
        if excerpted:
            query = prepared.question
            if prepared.plan.task == "email_draft":
                query += " " + " ".join(item["text"] for item in context["evidence"]
                                        if catalog[item["source_id"]].kind == "email")
            passages = chunk_text(text, source, max_chars=480)
            ranked = keyword_search(passages, query, top_k=1)
            text = ranked[0].chunk.text if ranked else passages[0].text
        units[f"E{index}"] = EvidenceUnit(text=text, sources=(source,), excerpted=excerpted)
    return units


def message_size(messages: list[dict[str, str]]) -> int:
    """Bound input tokens conservatively by UTF-8 bytes plus chat-framing allowance."""
    return sum(len(message["content"].encode("utf-8")) for message in messages) + 128


def generation_messages(
    prepared: PreparedRequest, units: dict[str, EvidenceUnit], settings: AppSettings,
    correction: str | None = None, previous_response: dict | None = None,
) -> tuple[list[dict[str, str]], dict[str, EvidenceUnit]]:
    """Fit whole evidence units and instructions without appending unbudgeted source catalogs."""
    selected = dict(units)
    system = ANSWER_SYSTEM
    if correction:
        system += "\nPrevious response failed validation: " + correction + ". Use fewer, shorter supported claims."
    while True:
        payload = {
            "question": prepared.question, "task": prepared.plan.task,
            "evidence": {key: unit.payload() for key, unit in selected.items()},
        }
        if previous_response:
            payload["rejected_response_data"] = previous_response
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
        if message_size(messages) + settings.answer_num_predict <= settings.ollama_num_ctx:
            return messages, selected
        if not selected:
            raise GroundingError("Question and instructions exceed the generation input budget")
        selected.pop(next(reversed(selected)))


def normalize_quote(text: str) -> str:
    """Permit whitespace differences while preserving the wording, numbers and case."""
    return re.sub(r"\s+", " ", text).strip()


def answer_schema(units: dict[str, EvidenceUnit]) -> dict:
    """Constrain generated citations to real identifiers and exact extractive spans."""
    schema = GeneratedAnswer.model_json_schema()
    choices = []
    for evidence_id, unit in units.items():
        excerpts = []
        for line in unit.text.splitlines():
            line = re.sub(r"^(?:[•*-]\s+|A:\s*)", "", line.strip())
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                excerpts.extend(chunk.text for chunk in chunk_text(sentence, unit.sources[0], max_chars=240)
                                if len(chunk.text) >= 3)
        excerpts = list(dict.fromkeys(excerpts))
        if excerpts:
            choices.append({
                "type": "object", "additionalProperties": False,
                "properties": {"quote": {"enum": excerpts}, "evidence_id": {"const": evidence_id}},
                "required": ["quote", "evidence_id"],
            })
    if not choices:
        raise GroundingError("No source excerpts are available for citation")
    schema["$defs"]["EvidenceCitation"] = {"oneOf": choices}
    return schema


def claim_numbers(text: str) -> set[str]:
    """Compare quantities conservatively, excluding record identifiers and normalizing small number words."""
    text = re.sub(r"\b(?:CUST|LEAD|NOTE|TKT|THREAD)-\d+\b", "", text, flags=re.IGNORECASE)
    words = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
             "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
    for word, number in words.items():
        text = re.sub(r"\b" + word + r"\b", number, text, flags=re.IGNORECASE)
    return {str(float(value.replace(",", ""))) for value in re.findall(r"\d+(?:[.,]\d+)*", text)
            if value.count(".") <= 1}


def validate_citations(draft: GeneratedAnswer, units: dict[str, EvidenceUnit]) -> None:
    """Check visible references, actual excerpts, quantities and unsupported currency tags."""
    for index, claim in enumerate(draft.claims, start=1):
        quotes = []
        dates = []
        for citation in claim.citations:
            if citation.evidence_id not in units:
                raise GroundingError(f"Claim {index} cites unavailable evidence")
            if normalize_quote(citation.quote) not in normalize_quote(units[citation.evidence_id].text):
                raise GroundingError(f"Claim {index} quote is not present in the cited evidence")
            quotes.append(citation.quote)
            dates.extend(source.date.isoformat() for source in units[citation.evidence_id].sources if source.date)
        combined = " ".join(quotes)
        cited_context = " ".join(units[citation.evidence_id].text + " " + " ".join(
            str(value) for source in units[citation.evidence_id].sources
            for value in (source.record_id, source.customer_id) if value
        ) for citation in claim.citations)
        identifiers = set(re.findall(r"\b(?:CUST|LEAD|NOTE|TKT|THREAD)-\d+\b", claim.text, re.IGNORECASE))
        if any(identifier.casefold() not in cited_context.casefold() for identifier in identifiers):
            raise GroundingError(f"Claim {index} refers to a record absent from its cited evidence")
        if not claim_numbers(claim.text) <= claim_numbers(combined + " " + " ".join(dates)):
            raise GroundingError(f"Claim {index} contains a quantity absent from its excerpts or source dates")
        for currency in re.findall(r"\b(?:USD|AED|EUR|GBP|SAR)\b|[$€£]", claim.text, re.IGNORECASE):
            amount = r"(?:\d[\d,.]*|one|two|three|four|five|six|seven|eight|nine|ten)"
            monetary = re.search(re.escape(currency) + r"\s*" + amount + "|" + amount + r"\s*" + re.escape(currency),
                                 claim.text, re.IGNORECASE)
            if monetary and currency.casefold() not in combined.casefold():
                raise GroundingError(f"Claim {index} contains an unsupported currency")


def filter_cited_claims(
    draft: GeneratedAnswer, units: dict[str, EvidenceUnit],
) -> tuple[GeneratedAnswer, int]:
    """Exclude invalid claims while retaining a subset that still needs semantic review."""
    valid = []
    errors = []
    for claim in draft.claims:
        try:
            validate_citations(draft.model_copy(update={"claims": (claim,)}), units)
            valid.append(claim)
        except GroundingError as exc:
            errors.append(str(exc))
    if draft.claims and not valid:
        raise GroundingError(errors[0])
    return draft.model_copy(update={"claims": tuple(valid)}), len(errors)


def review_messages(
    prepared: PreparedRequest, draft: GeneratedAnswer, units: dict[str, EvidenceUnit], settings: AppSettings,
) -> list[dict[str, str]]:
    """Check all supplied evidence, including uncited material that could conflict with a claim."""
    payload = {"question": prepared.question, "task": prepared.plan.task,
               "response": draft.model_dump(mode="json"),
               "evidence": {key: unit.payload() for key, unit in units.items()}}
    messages = [{"role": "system", "content": REVIEW_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}]
    if message_size(messages) + 512 > settings.ollama_num_ctx:
        raise GroundingError("Response and evidence are too long to verify; shorten the response")
    return messages


def validate_review(review: SupportReview, draft: GeneratedAnswer) -> None:
    """Require every factual and auxiliary check to pass before releasing prose."""
    if len(review.supported_claims) != len(draft.claims):
        raise GroundingError("Support review returned the wrong claim count")
    if not all(review.supported_claims):
        index = review.supported_claims.index(False) + 1
        raise GroundingError(f"Claim {index} is not entailed by its cited evidence; remove unsupported conclusions")
    if draft.uncertainties and not review.auxiliary_supported:
        raise GroundingError("Remove unsupported missing-information statements or speculative uncertainty; empty lists are allowed")
    if not review.addresses_request:
        raise GroundingError("Respond directly to the requested fact or explain the specific missing evidence")
    if not review.conflicts_handled:
        raise GroundingError("Explain relevant source differences; do not invent a conflict or silently choose one estimate")


def render_response(
    prepared: PreparedRequest, draft: GeneratedAnswer, units: dict[str, EvidenceUnit],
    verification: str, *, extra_uncertainties: tuple[str, ...] = (),
) -> AnswerResponse:
    """Render claim references and list only original sources used by released claims."""
    references = {}
    paragraphs = []
    for claim in draft.claims:
        numbers = []
        for citation in claim.citations:
            for source in units[citation.evidence_id].sources:
                if source.source_id not in references:
                    references[source.source_id] = CitedSource(
                        number=len(references) + 1, source=source, evidence_ids=(citation.evidence_id,),
                    )
                reference = references[source.source_id]
                if citation.evidence_id not in reference.evidence_ids:
                    reference.evidence_ids += (citation.evidence_id,)
                numbers.append(reference.number)
        markers = " ".join(f"[{number}]" for number in dict.fromkeys(numbers))
        paragraphs.append(f"{claim.text} {markers}")
    answer = "\n\n".join(paragraphs)
    if draft.status == "insufficient_data":
        if not paragraphs:
            for evidence_id, unit in units.items():
                for source in unit.sources:
                    if source.source_id not in references:
                        references[source.source_id] = CitedSource(
                            number=len(references) + 1, source=source, evidence_ids=(evidence_id,),
                        )
            answer = " ".join(f"[{reference.number}]" for reference in references.values())
        answer = "The retrieved data is not enough to fully answer this request.\n\n" + answer
    email = None
    if prepared.plan.task == "email_draft":
        body = "\n\n".join(paragraphs)
        if draft.missing_information:
            body += "\n\nCould you clarify the following?\n" + "\n".join(
                f"- {item}" for item in draft.missing_information
            )
        email = f"Hello,\n\nThank you for your message.\n\n{body}\n\nBest regards,"
    return AnswerResponse(
        status=draft.status, answer=answer.strip(), email_draft=email, claims=draft.claims,
        sources=tuple(references.values()), missing_information=draft.missing_information,
        uncertainties=tuple(dict.fromkeys((*draft.uncertainties, *extra_uncertainties))),
        structured=prepared.structured, warnings=prepared.warnings, verification=verification,
    )


def structured_response(prepared: PreparedRequest) -> AnswerResponse:
    """Render exact query counts and complete matching rows without model arithmetic."""
    units = evidence_units(prepared)
    claims = []
    for index, entry in enumerate(prepared.structured, start=1):
        noun = ("customers" if entry.query.distinct == "customer_id" else
                f"distinct {entry.query.distinct} values" if entry.query.distinct else entry.query.table.replace("_", " "))
        if entry.result.total_count == 1 and noun.endswith("s"):
            noun = noun[:-1]
        claims.append(GroundedClaim(
            text=f"{entry.result.total_count} {noun} match the applied filters in the supplied dataset.",
            citations=(EvidenceCitation(evidence_id=f"Q{index}",
                                        quote=f"Total matching results: {entry.result.total_count}"),),
        ))
    result = render_response(prepared, GeneratedAnswer(status="answered", claims=tuple(claims)),
                             units, "deterministic")
    sections = []
    for index, entry in enumerate(prepared.structured, start=1):
        query = entry.query
        filters = "; ".join(f"{rule.field} {rule.operator} {rule.value}" for rule in query.filters) or "none"
        sections.append(f"Query {index} filters: {filters}.")
        if entry.result.records:
            rows = entry.result.model_dump(mode="json")["records"]
            sections.extend("- " + "; ".join(f"{key}: {value}" for key, value in row.items()
                                              if key not in {"source_id", "customer_source_id"}) for row in rows)
    return result.model_copy(update={"answer": result.answer + "\n\n" + "\n".join(sections),
                                     "usage": prepared.usage})
