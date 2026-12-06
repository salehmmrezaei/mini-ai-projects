"""Page-level extraction, evidence filtering and document reconciliation."""
from typing import Literal
from pydantic import BaseModel, Field

from financial_document_intelligence.schemas import ExtractedField, DOCUMENT_SCHEMAS, InvoiceData
from financial_document_intelligence.extraction.invoice_rule_extractor import InvoiceRuleExtractor, HybridIssue, reconcile_invoice
from financial_document_intelligence.llm.llm_entity_extractor import (
    LLMEntityExtractor, FinancialData, ExtractionDiagnostics, ExtractionIssue,
)
from financial_document_intelligence.validation.evidence_tracker import EvidenceTracker, EvidenceIssue
from financial_document_intelligence.extraction.document_merger import DocumentMerger, MergeIssue


class PageExtractionResult(BaseModel):
    page_number: int
    status: Literal["processed", "skipped", "failed"]
    raw_response: dict | None = None
    raw_data: FinancialData | None = None
    verified_data: FinancialData | None = None
    extraction_issues: list[ExtractionIssue] = Field(default_factory=list)
    evidence_issues: list[EvidenceIssue] = Field(default_factory=list)
    rule_data: InvoiceData | None = None
    llm_verified_data: FinancialData | None = None
    rule_evidence_issues: list[EvidenceIssue] = Field(default_factory=list)
    hybrid_issues: list[HybridIssue] = Field(default_factory=list)
    error: str | None = None


class DocumentExtractionResult(BaseModel):
    document_type: str
    data: FinancialData | None = None
    page_results: list[PageExtractionResult] = Field(default_factory=list)
    merge_issues: list[MergeIssue] = Field(default_factory=list)


class PageExtractor:
    def __init__(self, extractor: LLMEntityExtractor | None = None,
                 evidence_tracker: EvidenceTracker | None = None,
                 merger: DocumentMerger | None = None,
                 invoice_rules: InvoiceRuleExtractor | None = None):
        self.extractor = extractor if extractor is not None else LLMEntityExtractor()
        self.evidence_tracker = evidence_tracker if evidence_tracker is not None else EvidenceTracker()
        self.merger = merger if merger is not None else DocumentMerger()
        self.invoice_rules = invoice_rules

    def has_content(self, page: dict) -> bool:
        return any(self.evidence_tracker.get_source_candidates(page, source)
                   for source in ("text", "ocr_text", "native_text", "tables"))

    def retain_supported_fields(self, obj, unsupported_paths: set[str], path: str = ""):
        if isinstance(obj, ExtractedField):
            return None if path in unsupported_paths else obj
        if isinstance(obj, BaseModel):
            data = {}
            for name, info in type(obj).model_fields.items():
                original = getattr(obj, name)
                field_path = f"{path}.{name}" if path else name
                verified = self.retain_supported_fields(original, unsupported_paths, field_path)
                if original is not None and verified is None and info.is_required():
                    return None
                data[name] = verified
            return type(obj).model_validate(data)
        if isinstance(obj, list):
            result = []
            for index, item in enumerate(obj):
                verified = self.retain_supported_fields(item, unsupported_paths, f"{path}[{index}]")
                if verified is not None:
                    result.append(verified)
            return result
        return obj

    def process_single_page(self, page: dict, document_type: str) -> PageExtractionResult:
        page_number = page["page_number"]
        if not self.has_content(page):
            return PageExtractionResult(page_number=page_number, status="skipped")

        diagnostics = ExtractionDiagnostics()
        raw_data = None
        evidence_issues = []
        llm_verified = None
        error = None
        try:
            raw_data = self.extractor.process_document(
                pages=[page], document_type=document_type, diagnostics=diagnostics,
            )
            evidence_issues = self.evidence_tracker.verify_document(raw_data, [page])
            llm_verified = self.retain_supported_fields(
                raw_data, {issue.field_path for issue in evidence_issues})
            if llm_verified is None:
                raise ValueError("Required top-level data failed evidence verification.")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        verified_data = llm_verified
        rule_data = None
        rule_evidence_issues = []
        hybrid_issues = []
        if document_type == "invoice" and self.invoice_rules is not None:
            try:
                rule_data = self.invoice_rules.extract(page)
                rule_evidence_issues = self.evidence_tracker.verify_document(rule_data, [page])
                verified_rules = self.retain_supported_fields(
                    rule_data, {issue.field_path for issue in rule_evidence_issues})
                if verified_rules is None:
                    raise ValueError("Rule output could not be verified.")
                verified_data, hybrid_issues = reconcile_invoice(
                    llm_verified if isinstance(llm_verified, InvoiceData) else InvoiceData(),
                    verified_rules,
                )
                if error and not any(self.evidence_tracker.iter_extracted_fields(verified_data)):
                    verified_data = None
            except Exception as exc:
                hybrid_issues.append(HybridIssue(field_path="$", code="rule_error",
                    message=f"{type(exc).__name__}: {exc}"))

        return PageExtractionResult(
            page_number=page_number, status="failed" if error else "processed",
            raw_response=diagnostics.raw_response, raw_data=raw_data,
            llm_verified_data=llm_verified, verified_data=verified_data,
            rule_data=rule_data, rule_evidence_issues=rule_evidence_issues,
            hybrid_issues=hybrid_issues, extraction_issues=diagnostics.issues,
            evidence_issues=evidence_issues, error=error,
        )

    def process_document(self, pages: list[dict], document_type: str) -> DocumentExtractionResult:
        if document_type not in DOCUMENT_SCHEMAS:
            raise ValueError(f"Unsupported document type: {document_type}")
        results = []
        verified_documents = []
        for page in sorted(pages, key=lambda p: p["page_number"]):
            result = self.process_single_page(page, document_type)
            results.append(result)
            if result.verified_data is not None:
                verified_documents.append(result.verified_data)
        merged, merge_issues = self.merger.merge(verified_documents, document_type)
        return DocumentExtractionResult(document_type=document_type, data=merged,
                                        page_results=results, merge_issues=merge_issues)
