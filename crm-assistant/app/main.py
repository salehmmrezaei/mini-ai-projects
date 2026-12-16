"""CLI for grounded answers, email drafts and optional evidence inspection."""

import argparse
import csv
import sys
from zipfile import BadZipFile

from app.assistant import answer_request, run_request
from app.config import AppSettings
from app.ingestion import load_dataset
from app.llm import LLMError


def main(argv: list[str] | None = None) -> int:
    """Answer from the dataset or explicitly inspect the intermediate evidence contract."""
    parser = argparse.ArgumentParser(description="Query company data with grounded answers and sources.")
    parser.add_argument("question", help="Natural-language request about the supplied dataset")
    parser.add_argument("--json", action="store_true", help="Print the complete response contract")
    parser.add_argument("--prepare-only", action="store_true", help="Inspect the Phase 4 plan/evidence without answering")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild the index when text search is needed")
    args = parser.parse_args(argv)
    try:
        settings = AppSettings()
        data = load_dataset(settings.data_dir)
        handler = run_request if args.prepare_only else answer_request
        result = handler(args.question, data, settings, rebuild_index=args.rebuild_index)
    except (ValueError, OSError, csv.Error, BadZipFile, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(result.model_dump_json(indent=2))
    elif args.prepare_only and result.status == "clarification":
        print(result.clarification)
    elif args.prepare_only:
        print(f"Evidence prepared for {result.plan.task}.")
        if result.customer_id:
            print(f"Customer: {result.customer_id}")
        if result.thread_id:
            print(f"Email thread: {result.thread_id}")
        for index, evidence in enumerate(result.structured, start=1):
            print(f"Query {index}: {evidence.result.total_count} matching results.")
        print(result.context.text)
        print("Sources:")
        for source in result.context.sources:
            print(f"- {source.source_id}")
        for warning in result.warnings:
            print(f"Note: {warning}")
    else:
        print(result.email_draft or result.answer)
        if result.missing_information:
            print("\nMissing information:")
            for item in result.missing_information:
                print(f"- {item}")
        if result.uncertainties:
            print("\nUncertainty:")
            for item in result.uncertainties:
                print(f"- {item}")
        if result.sources:
            print("\nSources:")
            for reference in result.sources:
                print(f"[{reference.number}] {reference.source.source_id}")
    return 1 if not args.prepare_only and result.status == "validation_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
