"""Local financial-document processing CLI.

Exit codes: 0 complete, 1 needs review/incomplete/inconsistent, 2 failed.
The default export contains only consolidated data and the validation report.
Full document text and intermediate model responses are opt-in diagnostics.
"""
import argparse
import math
import sys
from pathlib import Path

from financial_document_intelligence.exporter import JSONExporter


SUPPORTED_TYPES = {"invoice", "payslip", "financial_report"}


def positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive number.") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number.")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract and validate financial documents locally.")
    parser.add_argument("input", type=Path, help="Input PDF path")
    parser.add_argument("-o", "--output", type=Path, help="Final JSON path (default: INPUT.pdf.result.json beside input)")
    parser.add_argument("--diagnostics", type=Path, help="Optional full diagnostic JSON (contains sensitive source data)")
    parser.add_argument("--model", help="Installed local Ollama model (default: config.MODEL_NAME)")
    parser.add_argument("--timeout", type=positive_float, help="Ollama request timeout in seconds (default: config.TIMEOUT)")
    dates = parser.add_mutually_exclusive_group()
    dates.add_argument("--day-first", dest="day_first", action="store_true", help="DD/MM/YYYY dates (default)")
    dates.add_argument("--month-first", dest="day_first", action="store_false", help="MM/DD/YYYY dates")
    parser.set_defaults(day_first=True)
    parser.add_argument("--blank-discount-is-zero", action="store_true", help="Allow zero discounts in arithmetic when blank (only for known formats)")
    parser.add_argument("--overwrite", action="store_true", help="Permit replacement of existing output files")
    return parser.parse_args(argv)


def build_components(args):
    # Lazy imports: help, path checks and export tests do not require OCR or Ollama.
    from financial_document_intelligence.config import MODEL_NAME, TIMEOUT
    from financial_document_intelligence.processing.orchestrator import Orchestrator
    from financial_document_intelligence.llm.document_classifier import DocumentClassifier
    from financial_document_intelligence.llm.llm_client import LLMClient
    from financial_document_intelligence.llm.llm_entity_extractor import LLMEntityExtractor
    from financial_document_intelligence.validation.evidence_tracker import EvidenceTracker
    from financial_document_intelligence.extraction.normalizer import Normalizer
    from financial_document_intelligence.extraction.document_merger import DocumentMerger
    from financial_document_intelligence.extraction.page_extractor import PageExtractor
    from financial_document_intelligence.extraction.invoice_rule_extractor import InvoiceRuleExtractor
    from financial_document_intelligence.validation.validator import FinancialValidator

    model = args.model if args.model is not None else MODEL_NAME
    timeout = args.timeout if args.timeout is not None else TIMEOUT
    # Keep the application pointed at the local Ollama server.
    llm = LLMClient(model=model, host="http://localhost:11434", timeout=timeout)
    normalizer = Normalizer(day_first=args.day_first)
    tracker = EvidenceTracker(normalizer=normalizer)
    return (Orchestrator(), DocumentClassifier(llm=llm),
            PageExtractor(extractor=LLMEntityExtractor(llm=llm), evidence_tracker=tracker,
                          merger=DocumentMerger(), invoice_rules=InvoiceRuleExtractor(normalizer)),
            tracker, FinancialValidator(blank_discount_is_zero=args.blank_discount_is_zero), model)


def flatten_issues(result, *attributes):
    return [{"extraction_page": page.page_number, **issue.model_dump(mode="json")}
            for page in result.page_results for attribute in attributes
            for issue in getattr(page, attribute)]


def failure_report(source, stage, message, *, classification=None, model=None):
    return {
        "schema_version": "1.0", "source_file": source.name, "model": model,
        "status": "failed", "classification": classification, "data": None,
        "validation": {"status": "failed", "checks": [], "missing_fields": [],
                       "review_reasons": [message]},
        "error": {"stage": stage, "message": message},
    }


def run_pipeline(source: Path, args):
    """Return (final payload, optional diagnostics payload). Never mutate source."""
    stage = "input_validation"
    pages = []
    classification = None
    model = None
    result = None
    try:
        if not source.is_file():
            raise ValueError("Input must be an existing regular file.")
        if source.suffix.lower() != ".pdf":
            raise ValueError("Unsupported file type. This version accepts PDF files only.")
        stage = "initialization"
        orchestrator, classifier, extractor, tracker, validator, model = build_components(args)
        stage = "document_processing"
        pages = orchestrator.process_document(str(source))
        if not pages:
            raise ValueError("Document contains no pages.")
        if not any(any(tracker.get_source_candidates(page, key) for key in
                       ("text", "ocr_text", "native_text", "tables")) for page in pages):
            raise ValueError("Document contains no usable extracted content.")
        stage = "classification"
        classification = classifier.classify(pages).model_dump(mode="json")
        document_type = classification["document_type"]
        if document_type not in SUPPORTED_TYPES:
            raise ValueError("Document type is unknown or unsupported.")
        stage = "extraction"
        result = extractor.process_document(pages, document_type)
        extraction_issues = flatten_issues(result, "extraction_issues")
        evidence_issues = flatten_issues(result, "evidence_issues", "rule_evidence_issues")
        hybrid_issues = flatten_issues(result, "hybrid_issues")
        merge_issues = [issue.model_dump(mode="json") for issue in result.merge_issues]
        failed_pages = [p.page_number for p in result.page_results if p.status == "failed"]
        stage = "financial_validation"
        validation = validator.validate(result.data, pages=pages, failed_pages=failed_pages,
                                        merge_issues=merge_issues, hybrid_issues=hybrid_issues,
                                        page_results=result.page_results)
        summary = {
            "total_pages": len(pages),
            "processed_pages": sum(p.status == "processed" for p in result.page_results),
            "skipped_pages": sum(p.status == "skipped" for p in result.page_results),
            "failed_pages": len(failed_pages),
            "failed_page_numbers": failed_pages,
            "supported_fields": sum(1 for _ in tracker.iter_extracted_fields(result.data)) if result.data is not None else 0,
            "extraction_issues": len(extraction_issues), "evidence_issues": len(evidence_issues),
            "merge_issues": len(merge_issues), "hybrid_issues": len(hybrid_issues),
            "financial_checks_passed": sum(c.status == "passed" for c in validation.checks),
            "financial_checks_failed": sum(c.status == "failed" for c in validation.checks),
            "financial_checks_skipped": sum(c.status == "skipped" for c in validation.checks),
        }
        final = {
            "schema_version": "1.0", "source_file": source.name, "model": model,
            "status": validation.status,
            "classification": classification,
            "data": result.data.model_dump(mode="json") if result.data is not None else None,
            "validation": validation.model_dump(mode="json"),
            "summary": summary,
            "policies": {"day_first": args.day_first, "blank_discount_is_zero": args.blank_discount_is_zero,
                         "net_line_totals": validator.net_line_totals, "simple_payroll": validator.simple_payroll,
                         "tolerance": str(validator.tolerance), "rounding_unit": str(validator.rounding_unit)},
        }
        diagnostics = None
        if args.diagnostics is not None:
            diagnostics = {**final, "extraction": result.model_dump(mode="json"), "page_contexts": pages}
        return final, diagnostics
    except Exception as exc:
        # Do not expose arbitrary model response text in the default report.
        messages = {
            "input_validation": str(exc),
            "initialization": "Could not initialize local processing components.",
            "document_processing": "Could not read or extract usable content from the PDF.",
            "classification": "Document classification failed or is unsupported.",
            "extraction": "Financial extraction failed.",
            "financial_validation": "Financial validation could not be completed.",
        }
        final = failure_report(source, stage, messages[stage], classification=classification, model=model)
        diagnostics = None
        if args.diagnostics is not None:
            diagnostics = {**final, "exception": {"type": type(exc).__name__, "message": str(exc)},
                           "page_contexts": pages, "extraction": result.model_dump(mode="json") if result is not None else None}
        return final, diagnostics


def output_paths(args):
    source = args.input.expanduser().resolve()
    # Preserve the input extension in the default name to avoid stem collisions.
    output = (args.output.expanduser() if args.output is not None else source.with_name(source.name + ".result.json")).resolve()
    diagnostics = args.diagnostics.expanduser().resolve() if args.diagnostics is not None else None
    targets = [output] + ([diagnostics] if diagnostics is not None else [])
    if source in targets or len(set(targets)) != len(targets):
        raise ValueError("Input, result and diagnostics must have distinct paths.")
    for target in targets:
        if target.exists() and (not args.overwrite or not target.is_file()):
            raise FileExistsError(f"Output already exists or is not a regular file: {target}")
        if source.exists() and target.exists() and source.samefile(target):
            raise ValueError("An output path aliases the input file.")
    return source, output, diagnostics


def main(argv=None):
    args = parse_args(argv)
    try:
        source, output, diagnostics_path = output_paths(args)
        final, diagnostics = run_pipeline(source, args)
        exporter = JSONExporter()
        exporter.write(final, output, overwrite=args.overwrite)
        if diagnostics_path is not None and diagnostics is not None:
            exporter.write(diagnostics, diagnostics_path, overwrite=args.overwrite)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(f"Status: {final['status']}")
    print(f"Result: {output}")
    if diagnostics_path is not None:
        print(f"Diagnostics: {diagnostics_path}")
    if final.get("error"):
        print(final["error"]["message"], file=sys.stderr)
    if final["status"] == "complete":
        return 0
    return 2 if final["status"] == "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
