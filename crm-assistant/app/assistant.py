"""Orchestrate read-only retrieval, grounded generation and response validation."""

import json
import re
from collections import defaultdict

from pydantic import ValidationError

from app.config import AppSettings
from app.grounding import (
    GroundingError, answer_schema, evidence_units, filter_cited_claims, generation_messages, render_response, review_messages,
    structured_response, validate_citations, validate_review,
)
from app.ingestion import IngestedData, TABLE_COLUMNS
from app.llm import LLMError, chat
from app.prompts import STRUCTURED_REVIEW_SYSTEM, planning_messages
from app.retrieval import (
    TextIndex, customer_history, hybrid_search, open_index, query_structured, resolve_customer,
)
from app.schemas import (
    AnswerResponse, EvidenceContext, GeneratedAnswer, ModelUsage, PreparedRequest, QueryPlan,
    RecordFilter, SearchScope, StructuredEvidence, StructuredReview, SupportReview, TextChunk,
)


class PlanError(ValueError):
    """Reject an invalid executable plan while allowing one bounded correction."""


class ClarificationNeeded(ValueError):
    """Stop retrieval when the user's customer or email target is ambiguous."""


def question_customer(question: str, data: IngestedData) -> str | None:
    """Find explicit IDs or complete recorded names, preserving ambiguity."""
    identifiers = list(dict.fromkeys(re.findall(r"\bCUST-\d+\b", question, re.IGNORECASE)))
    if len(identifiers) > 1:
        raise ClarificationNeeded("Specify one customer for this account-scoped request.")
    if identifiers:
        return identifiers[0]
    names = {source.company_name for source in data.sources.values()
             if source.customer_id and source.company_name}
    matches = []
    for name in sorted(names, key=lambda value: (-len(value), value)):
        match = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", question, re.IGNORECASE)
        if match:
            matches.append(match.group())
    if not matches:
        return None
    try:
        ids = {resolve_customer(data, reference) for reference in matches}
    except ValueError as exc:
        raise ClarificationNeeded(str(exc)) from exc
    if len(ids) > 1:
        raise ClarificationNeeded("Specify one customer for this account-scoped request.")
    return matches[0]


def bind_targets(question: str, plan: QueryPlan, data: IngestedData) -> tuple[str | None, str | None]:
    """Bind only explicit customer references and recorded email relationships."""
    lead_only = bool(plan.structured_queries) and all(q.table == "leads" for q in plan.structured_queries)
    if lead_only and plan.customer_reference:
        raise PlanError("Leads are unlinked; use lead filters and a null customer_reference")
    if lead_only and re.search(r"\bCUST-\d+\b", question, re.IGNORECASE):
        raise ClarificationNeeded("Leads have no customer-ID relationship; specify lead fields instead.")
    reference = None if lead_only else question_customer(question, data)
    if plan.customer_reference:
        if plan.customer_reference.casefold() not in question.casefold():
            raise PlanError("customer_reference must quote the user's question, not a catalog ID")
        reference = reference or plan.customer_reference
    try:
        customer_id = resolve_customer(data, reference) if reference else None
    except ValueError as exc:
        raise ClarificationNeeded(str(exc)) from exc
    if customer_id and plan.customer_reference:
        try:
            planned_id = resolve_customer(data, plan.customer_reference)
        except ValueError as exc:
            raise ClarificationNeeded(str(exc)) from exc
        if customer_id != planned_id:
            raise PlanError("Planned customer conflicts with the explicit customer in the question")
    mentioned_threads = set(value.upper() for value in re.findall(
        r"\bTHREAD-\d+\b", question, re.IGNORECASE,
    ))
    if len(mentioned_threads) > 1:
        raise ClarificationNeeded("Specify one email thread for this request.")
    if plan.thread_id and plan.thread_id.upper() not in mentioned_threads:
        raise PlanError("thread_id must be copied from the question; do not choose a thread")
    thread_id = next(iter(mentioned_threads), None)
    emails = [source for source in data.sources.values() if source.kind == "email"]
    if plan.task == "email_draft" and not thread_id:
        candidates = sorted({source.record_id for source in emails if source.customer_id == customer_id})
        if len(candidates) != 1:
            choices = ", ".join(candidates) if candidates else "no recorded thread for this customer"
            raise ClarificationNeeded(f"Specify an email thread: {choices}.")
        thread_id = candidates[0]
    if thread_id:
        thread_sources = [source for source in emails if source.record_id == thread_id]
        if not thread_sources:
            raise ClarificationNeeded("That email thread is not in the dataset; specify a recorded THREAD ID.")
        thread_customer = thread_sources[0].customer_id
        if customer_id and customer_id != thread_customer:
            raise ClarificationNeeded("The email thread belongs to a different customer; clarify the target.")
        customer_id = thread_customer
    if plan.task == "account_brief" and not customer_id:
        raise ClarificationNeeded("Specify a customer ID or complete company name for the account brief.")
    return customer_id, thread_id


def prioritize_history(chunks: list[TextChunk]) -> list[TextChunk]:
    """Prefer identity and recent recorded dates while keeping thread messages together."""
    groups = defaultdict(list)
    for chunk in chunks:
        key = (chunk.source.file_path, chunk.source.record_id or chunk.source.source_id)
        groups[key].append(chunk)
    ordered = sorted(groups.values(), key=lambda group: (
        group[0].source.kind != "customer",
        -max(chunk.source.date.toordinal() if chunk.source.date else 0 for chunk in group),
        group[0].source.source_id,
    ))
    return [chunk for group in ordered for chunk in sorted(
        group, key=lambda item: (item.source.message_index or 0, item.chunk_index),
    )]


def build_context(
    data: IngestedData, structured: list[StructuredEvidence], chunks: list[TextChunk], token_budget: int,
) -> EvidenceContext:
    """Keep exact summaries and whole evidence items within a UTF-8 byte upper bound."""
    payload = {"structured": [{
        "query_index": index, "query": entry.query.model_dump(mode="json"),
        "total_count": entry.result.total_count, "records": [],
    } for index, entry in enumerate(structured, start=1)], "evidence": []}
    sources = {}
    for entry in structured:
        for source_id in entry.result.source_ids:
            sources[source_id] = data.sources[source_id]
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > token_budget:
        raise ValueError("Context budget is too small to preserve exact query summaries")
    unique = {chunk.chunk_id: chunk for chunk in chunks}
    included = []
    omitted_chunks = 0
    for chunk in unique.values():
        payload["evidence"].append({
            "source_id": chunk.source.source_id, "text": chunk.text,
        })
        candidate = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(candidate.encode("utf-8")) > token_budget:
            payload["evidence"].pop()
            omitted_chunks += 1
        else:
            text = candidate
            included.append(chunk.chunk_id)
            sources[chunk.source.source_id] = chunk.source
    omitted_records = 0
    for summary, entry in zip(payload["structured"], structured):
        for record in entry.result.model_dump(mode="json")["records"]:
            summary["records"].append(record)
            candidate = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            if len(candidate.encode("utf-8")) > token_budget:
                summary["records"].pop()
                omitted_records += 1
            else:
                text = candidate
    return EvidenceContext(
        text=text, sources=tuple(sources.values()), included_chunk_ids=tuple(included),
        omitted_chunks=omitted_chunks, omitted_records=omitted_records,
        token_upper_bound=len(text.encode("utf-8")), token_budget=token_budget,
    )


def prepare_request(
    question: str, plan: QueryPlan, data: IngestedData, settings: AppSettings,
    *, index: TextIndex | None = None, rebuild_index: bool = False,
) -> PreparedRequest:
    """Execute a validated read-only route and expose evidence or a clarification."""
    plan = QueryPlan.model_validate(plan)
    if plan.clarification:
        return PreparedRequest(question=question, status="clarification", plan=plan,
                               clarification=plan.clarification)
    try:
        customer_id, thread_id = bind_targets(question, plan, data)
    except ClarificationNeeded as exc:
        return PreparedRequest(question=question, status="clarification", plan=plan, clarification=str(exc))
    effective_queries = []
    structured = []
    for query in plan.structured_queries:
        if customer_id:
            if query.table == "leads":
                raise PlanError("Leads have no customer-ID relationship; do not link them to an account")
            query = query.model_copy(update={
                "filters": (*query.filters, RecordFilter(field="customer_id", value=customer_id)),
            })
        try:
            result = query_structured(data, query)
        except ValueError as exc:
            raise PlanError(str(exc)) from exc
        effective_queries.append(query)
        structured.append(StructuredEvidence(query=query, result=result))
    searches = []
    for search in plan.searches:
        if search.scope == "customer" and not customer_id:
            raise PlanError("A customer-scoped search needs an explicit customer reference or thread")
        if customer_id and search.scope == "all":
            search = search.model_copy(update={"scope": "customer"})
        searches.append(search)
    plan = plan.model_copy(update={
        "thread_id": thread_id, "structured_queries": tuple(effective_queries), "searches": tuple(searches),
    })
    chunks = [chunk for chunk in data.chunks
              if thread_id and chunk.source.kind == "email" and chunk.source.record_id == thread_id]
    thread_chunks = list(chunks)
    if customer_id and plan.task in {"question", "email_draft"}:
        chunks.extend(chunk for chunk in data.chunks
                      if chunk.source.kind == "customer" and chunk.source.customer_id == customer_id)
    if customer_id and (plan.task == "account_brief"
                        or (plan.task == "question" and not searches)):
        chunks.extend(prioritize_history(customer_history(data, customer_id)))
    if searches or (plan.task == "email_draft" and thread_chunks):
        index = index or open_index(
            data, settings.storage_dir, rebuild=rebuild_index, model_dir=settings.model_dir,
        )
        for search in searches:
            scope = (SearchScope(kinds=("document",)) if search.scope == "documents" else
                     SearchScope(customer_id=customer_id) if search.scope == "customer" else SearchScope())
            chunks.extend(hit.chunk for hit in hybrid_search(
                index, search.query, settings.retrieval_top_k, scope,
            ))
        if plan.task == "email_draft" and thread_chunks:
            # The message is a search input only; it is never sent back to the planner.
            chunks.extend(hit.chunk for hit in hybrid_search(
                index, thread_chunks[0].text, settings.retrieval_top_k,
                SearchScope(kinds=("document",)),
            ))
    if customer_id and plan.task == "email_draft":
        chunks.extend(prioritize_history(customer_history(data, customer_id)))
    context = build_context(data, structured, chunks, settings.context_token_budget)
    warnings = list(data.warnings)
    if context.omitted_chunks or context.omitted_records:
        warnings.append(
            f"Context omitted {context.omitted_chunks} chunks and {context.omitted_records} rows; "
            "exact structured counts and complete query results are retained."
        )
    if not structured and not context.included_chunk_ids:
        warnings.append("No evidence was retrieved; do not infer an answer from general knowledge.")
    return PreparedRequest(
        question=question, status="ready", plan=plan, customer_id=customer_id, thread_id=thread_id,
        structured=tuple(structured), context=context, warnings=tuple(warnings),
    )


def run_request(
    question: str, data: IngestedData, settings: AppSettings,
    *, index: TextIndex | None = None, rebuild_index: bool = False,
) -> PreparedRequest:
    """Plan once, allow one invalid-plan correction, then execute without an agent loop."""
    if not isinstance(question, str) or not question.strip() or len(question.encode("utf-8")) > 4000:
        raise ValueError("Question must contain 1–4000 UTF-8 bytes")
    question = question.strip()
    messages = planning_messages(question, data)
    responses = []
    for attempt in range(1, 3):
        response = chat(settings, messages, QueryPlan.model_json_schema())
        responses.append(response)
        try:
            plan = QueryPlan.model_validate_json(response.content)
            prepared = prepare_request(question, plan, data, settings, index=index, rebuild_index=rebuild_index)
        except (ValidationError, PlanError) as exc:
            if isinstance(exc, ValidationError):
                error = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['type']}"
                                  for item in exc.errors(include_input=False))
            else:
                error = str(exc)
            if attempt == 2:
                raise LLMError(f"Planner returned an invalid plan after two attempts: {error}") from exc
            messages.extend([
                {"role": "assistant", "content": response.content},
                {"role": "user", "content": f"The plan is invalid: {error}. Return corrected schema JSON only."},
            ])
            continue
        inputs = [item.usage.input_tokens for item in responses]
        outputs = [item.usage.output_tokens for item in responses]
        usage = ModelUsage(
            model=settings.ollama_model,
            input_tokens=sum(inputs) if all(value is not None for value in inputs) else None,
            output_tokens=sum(outputs) if all(value is not None for value in outputs) else None,
            elapsed_ms=sum(item.usage.elapsed_ms for item in responses),
        )
        return prepared.model_copy(update={"usage": usage, "planner_attempts": attempt})
    raise LLMError("Planner did not produce a valid plan")


def combined_usage(usages: list[ModelUsage]) -> ModelUsage | None:
    """Sum observed usage across planning, generation, correction and review calls."""
    if not usages:
        return None
    inputs = [usage.input_tokens for usage in usages]
    outputs = [usage.output_tokens for usage in usages]
    return ModelUsage(
        model=usages[0].model,
        input_tokens=sum(inputs) if all(value is not None for value in inputs) else None,
        output_tokens=sum(outputs) if all(value is not None for value in outputs) else None,
        elapsed_ms=sum(usage.elapsed_ms for usage in usages), cost_usd=sum(usage.cost_usd for usage in usages),
    )


def generate_answer(prepared: PreparedRequest, settings: AppSettings) -> AnswerResponse:
    """Release checked claims, exact query results, clarification or an explicit safe failure."""
    if prepared.status == "clarification":
        return AnswerResponse(status="clarification", answer=prepared.clarification,
                              verification="not_applicable", usage=prepared.usage)
    if prepared.plan.task == "record_query" and prepared.structured and not prepared.plan.searches:
        messages = [
            {"role": "system", "content": STRUCTURED_REVIEW_SYSTEM},
            {"role": "user", "content": json.dumps({
                "question": prepared.question, "schemas": TABLE_COLUMNS,
                "queries": [entry.query.model_dump(mode="json") for entry in prepared.structured],
            })},
        ]
        reviewed = chat(settings, messages, StructuredReview.model_json_schema(), num_predict=256)
        try:
            review = StructuredReview.model_validate_json(reviewed.content)
        except ValidationError as exc:
            raise LLMError("Structured-query review returned invalid JSON") from exc
        usage = combined_usage(([prepared.usage] if prepared.usage else []) + [reviewed.usage])
        if not review.matches_request:
            existing = {column for entry in prepared.structured for column in TABLE_COLUMNS[entry.query.table]}
            missing = tuple(field for field in review.missing_fields
                            if re.fullmatch(r"[a-z][a-z_]{0,59}", field) and field not in existing)
            if missing:
                result = structured_response(prepared)
                return AnswerResponse(
                    status="insufficient_data", answer="The available structured fields are not enough to evaluate the requested condition.",
                    missing_information=missing, sources=result.sources, verification="model_reviewed", usage=usage,
                    warnings=prepared.warnings,
                )
            return AnswerResponse(
                status="validation_failed", answer="The planned filters could not be verified against the request; please clarify the conditions.",
                verification="failed", usage=usage,
            )
        if review.missing_fields:
            raise LLMError("Structured-query review returned inconsistent missing fields")
        return structured_response(prepared).model_copy(update={"usage": usage})
    units = evidence_units(prepared)
    usages = [prepared.usage] if prepared.usage else []
    if not units:
        return AnswerResponse(
            status="insufficient_data", answer="The retrieved data does not contain evidence for this request.",
            missing_information=("Relevant records or documents supporting the requested facts.",),
            verification="not_applicable", usage=prepared.usage, warnings=prepared.warnings,
        )
    correction = None
    previous_response = None
    for attempt in range(1, 3):
        draft = None
        support_review = None
        try:
            messages, selected = generation_messages(prepared, units, settings, correction, previous_response)
            if not selected:
                raise GroundingError("No evidence fits within the generation input budget")
            response = chat(settings, messages, answer_schema(selected),
                            num_predict=settings.answer_num_predict)
            usages.append(response.usage)
            draft = GeneratedAnswer.model_validate_json(response.content)
            previous_response = draft.model_dump(mode="json")
            draft, excluded_claims = filter_cited_claims(draft, selected)
            messages = review_messages(prepared, draft, selected, settings)
            review_schema = SupportReview.model_json_schema()
            review_schema["properties"]["supported_claims"].update({
                "minItems": len(draft.claims), "maxItems": len(draft.claims),
            })
            reviewed = chat(settings, messages, review_schema, num_predict=512)
            usages.append(reviewed.usage)
            support_review = SupportReview.model_validate_json(reviewed.content)
            validate_review(support_review, draft)
            incomplete = (prepared.context.omitted_chunks or prepared.context.omitted_records
                          or len(selected) != len(units) or any(unit.excerpted for unit in selected.values()))
            limitations = (("Some retrieved evidence was omitted to fit the context budget.",)
                           if incomplete else ())
            if excluded_claims:
                limitations += (f"{excluded_claims} generated statements were excluded because their citations did not support them.",)
            result = render_response(prepared, draft, selected, "model_reviewed", extra_uncertainties=limitations)
            status = "partial" if excluded_claims and result.status == "answered" else result.status
            return result.model_copy(update={"status": status, "usage": combined_usage(usages), "generation_attempts": attempt})
        except (ValidationError, GroundingError) as exc:
            if (attempt == 2 and draft and support_review and prepared.plan.task == "question"
                    and draft.status == "insufficient_data"
                    and len(support_review.supported_claims) == len(draft.claims)
                    and all(support_review.supported_claims)
                    and support_review.addresses_request and support_review.conflicts_handled
                    and not support_review.auxiliary_supported):
                # Discard every generated statement; the replacement only asks for a source.
                abstention = GeneratedAnswer(status="insufficient_data", missing_information=(
                    "A source explicitly providing the requested details",
                ))
                result = render_response(prepared, abstention, selected, "not_applicable")
                return result.model_copy(update={"usage": combined_usage(usages), "generation_attempts": attempt})
            if isinstance(exc, ValidationError):
                correction = "Response structure does not conform to the answer or review schema"
            else:
                correction = str(exc)
            index = re.search(r"Claim (\d+)", correction)
            if index and previous_response and "claims" in previous_response:
                position = int(index.group(1)) - 1
                if position < len(previous_response["claims"]):
                    previous_response = {"claim_index": position + 1,
                                         "rejected_claim": previous_response["claims"][position]}
    return AnswerResponse(
        status="validation_failed", answer="I could not produce a reliably supported response from the retrieved evidence.",
        uncertainties=("The generated response failed grounding checks; no unchecked claims were returned.",),
        structured=prepared.structured, warnings=(*prepared.warnings, correction), verification="failed",
        usage=combined_usage(usages), generation_attempts=2,
    )


def answer_request(
    question: str, data: IngestedData, settings: AppSettings,
    *, index: TextIndex | None = None, rebuild_index: bool = False,
) -> AnswerResponse:
    """Run the complete local pipeline without exposing unchecked generated text."""
    prepared = run_request(question, data, settings, index=index, rebuild_index=rebuild_index)
    return generate_answer(prepared, settings)
