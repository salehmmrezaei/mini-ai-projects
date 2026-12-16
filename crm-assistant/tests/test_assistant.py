"""Check local planning boundaries, deterministic routing and bounded evidence."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from app.assistant import PlanError, build_context, prepare_request, run_request
from app.config import AppSettings, DEFAULT_DATA_DIR, DEFAULT_MODEL_DIR, PROJECT_ROOT
from app.ingestion import IngestedData, chunk_text, load_dataset
from app.llm import LLMError, chat
from app.schemas import (
    LLMResult, ModelUsage, QueryPlan, SourceMetadata, StructuredEvidence,
    StructuredQuery, StructuredResult,
)


class RuntimeBoundaryTests(unittest.TestCase):
    """Use small transport responses to exercise errors without a running model."""

    def test_settings_precedence_and_limits(self):
        """Load .env settings, honor environment overrides and reject invalid budgets."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text("OLLAMA_MODEL=file-model\nDATA_DIR=data\nRETRIEVAL_TOP_K=3\n")
            with patch.dict(os.environ, {"OLLAMA_MODEL": "environment-model"}, clear=True):
                settings = AppSettings(_env_file=path)
            self.assertEqual(settings.ollama_model, "environment-model")
            self.assertEqual(settings.data_dir, PROJECT_ROOT / "data")
            self.assertEqual(settings.retrieval_top_k, 3)
        with self.assertRaises(ValidationError):
            AppSettings(_env_file=None, context_token_budget=8000)
        with self.assertRaises(ValidationError):
            AppSettings(_env_file=None, llm_provider="bedrock")

    def test_ollama_payload_and_usage(self):
        """Request structured nonthinking JSON and preserve observed token counts."""
        response = httpx.Response(200, request=httpx.Request("POST", "http://localhost/api/chat"), json={
            "done": True, "message": {"content": '{"task":"question"}'},
            "prompt_eval_count": 20, "eval_count": 8,
        })
        with patch("app.llm.httpx.post", return_value=response) as post:
            result = chat(AppSettings(_env_file=None), [{"role": "user", "content": "Test"}], {"type": "object"})
        self.assertEqual(result.usage.input_tokens, 20)
        self.assertEqual(result.usage.output_tokens, 8)
        self.assertEqual(result.usage.cost_usd, 0)
        payload = post.call_args.kwargs["json"]
        self.assertFalse(payload["think"])
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["format"], {"type": "object"})
        self.assertFalse(post.call_args.kwargs["trust_env"])

    def test_ollama_failures(self):
        """Fail clearly for timeouts, missing models, truncation and malformed payloads."""
        settings = AppSettings(_env_file=None)
        with patch("app.llm.httpx.post", side_effect=httpx.ReadTimeout("timeout")):
            with self.assertRaisesRegex(LLMError, "timed out"):
                chat(settings, [], {})
        cases = [
            (404, {"error": "not found"}, "model or endpoint not found"),
            (200, {"done": True, "done_reason": "length"}, "truncated"),
            (200, {"done": True, "message": {"content": ""}}, "empty content"),
            (200, [], "invalid response envelope"),
        ]
        for status, body, error in cases:
            response = httpx.Response(status, json=body, request=httpx.Request("POST", "http://localhost/api/chat"))
            with self.subTest(error=error), patch("app.llm.httpx.post", return_value=response):
                with self.assertRaisesRegex(LLMError, error):
                    chat(settings, [], {})

    def test_context_limits_and_deduplication(self):
        """Retain exact counts while exposing omitted rows/chunks and duplicate evidence."""
        data = IngestedData()
        rows = []
        for number in range(3):
            source = SourceMetadata(source_id=f"tickets.csv#TKT-{number}", kind="ticket",
                                    file_path="tickets.csv", record_id=f"TKT-{number}")
            data.sources[source.source_id] = source
            rows.append({"ticket_id": source.record_id, "description": "Details " * 50,
                         "source_id": source.source_id})
        evidence = StructuredEvidence(
            query=StructuredQuery(table="tickets"),
            result=StructuredResult(records=rows, total_count=3, source_ids=list(data.sources)),
        )
        chunks = chunk_text("Evidence " * 200, next(iter(data.sources.values())))
        context = build_context(data, [evidence], chunks, token_budget=700)
        self.assertLessEqual(context.token_upper_bound, 700)
        self.assertEqual(context.token_upper_bound, len(context.text.encode("utf-8")))
        self.assertEqual(json.loads(context.text)["structured"][0]["total_count"], 3)
        self.assertGreater(context.omitted_records, 0)
        self.assertGreater(context.omitted_chunks, 0)
        self.assertEqual(len(evidence.result.records), 3)
        small = chunk_text("Short evidence.", next(iter(data.sources.values())))[0]
        deduplicated = build_context(data, [], [small, small], token_budget=2000)
        self.assertEqual(deduplicated.included_chunk_ids, (small.chunk_id,))


class WorkflowTests(unittest.TestCase):
    """Run the approved dataset through orchestration without model-dependent tests."""

    @classmethod
    def setUpClass(cls):
        """Load the private dataset once for task and ambiguity checks."""
        if not DEFAULT_DATA_DIR.is_dir():
            raise unittest.SkipTest("Supply data/ for workflow checks")
        cls.data = load_dataset()
        cls.settings = AppSettings(_env_file=None)

    def test_account_scope_and_ambiguity(self):
        """Prepare a known account and stop instead of merging duplicate company names."""
        result = prepare_request("Brief CUST-006", QueryPlan(
            task="account_brief", customer_reference="CUST-006",
        ), self.data, self.settings)
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.customer_id, "CUST-006")
        self.assertTrue(result.context.sources)
        self.assertEqual({source.customer_id for source in result.context.sources}, {"CUST-006"})
        ambiguous = prepare_request("Brief Alpha Trading LLC", QueryPlan(
            task="account_brief", customer_reference="Alpha Trading LLC",
        ), self.data, self.settings)
        self.assertEqual(ambiguous.status, "clarification")
        self.assertIn("CUST-001", ambiguous.clarification)
        self.assertIn("CUST-036", ambiguous.clarification)
        self.assertIsNone(ambiguous.context)

    def test_scope_and_thread_guards(self):
        """Reject invented references and ambiguous/mismatched email targets before search."""
        with self.assertRaisesRegex(PlanError, "must quote"):
            prepare_request("Brief CUST-001", QueryPlan(
                task="account_brief", customer_reference="CUST-036",
            ), self.data, self.settings)
        mismatch = prepare_request("Reply to THREAD-008 for CUST-001", QueryPlan(
            task="email_draft", thread_id="THREAD-008", customer_reference="CUST-001",
        ), self.data, self.settings)
        self.assertEqual(mismatch.status, "clarification")
        self.assertIn("different customer", mismatch.clarification)
        ambiguous = prepare_request("Reply for VisionWorks Optics", QueryPlan(
            task="email_draft", customer_reference="VisionWorks Optics",
        ), self.data, self.settings)
        self.assertEqual(ambiguous.status, "clarification")
        self.assertIn("THREAD-006", ambiguous.clarification)
        unlinked = prepare_request("Count leads for CUST-001", QueryPlan(
            task="record_query", structured_queries=(StructuredQuery(table="leads", operation="count"),),
        ), self.data, self.settings)
        self.assertEqual(unlinked.status, "clarification")
        self.assertIn("no customer-ID relationship", unlinked.clarification)

    def test_planner_correction_is_bounded_and_accounted(self):
        """Allow one schema/operation correction and count both inference attempts."""
        bad = QueryPlan(task="record_query", structured_queries=(
            StructuredQuery(table="tickets", filters=({"field": "invented", "value": "Open"},)),
        ))
        good = QueryPlan(task="record_query", structured_queries=(
            StructuredQuery(table="tickets", operation="count"),
        ))
        responses = [LLMResult(content=plan.model_dump_json(), usage=ModelUsage(
            model="test", input_tokens=10, output_tokens=5, elapsed_ms=2,
        )) for plan in (bad, good)]
        with patch("app.assistant.chat", side_effect=responses) as model:
            result = run_request("Count tickets", self.data, self.settings)
        self.assertEqual(model.call_count, 2)
        with self.assertRaises(ValidationError):
            QueryPlan.model_validate({"task": "question", "clarification": "Choose a target", "execute": "delete"})
        self.assertEqual(result.structured[0].result.total_count, 80)
        self.assertEqual(result.usage.input_tokens, 20)
        self.assertEqual(result.usage.output_tokens, 10)
        self.assertEqual(result.planner_attempts, 2)
        with patch("app.assistant.chat", return_value=responses[0]) as model:
            with self.assertRaisesRegex(LLMError, "after two attempts"):
                run_request("Count tickets", self.data, self.settings)
        self.assertEqual(model.call_count, 2)

    def test_email_evidence_order(self):
        """Keep the chosen conversation together and retrieve knowledge before extra history."""
        if not (DEFAULT_MODEL_DIR / "onnx/model.onnx").exists():
            self.skipTest("Cache the local embedding model before the real email-search check")
        result = prepare_request("Draft a reply to THREAD-008", QueryPlan(
            task="email_draft", thread_id="THREAD-008",
        ), self.data, self.settings)
        self.assertEqual(result.customer_id, "CUST-013")
        entries = json.loads(result.context.text)["evidence"]
        sources = {source.source_id: source for source in result.context.sources}
        email_entries = [entry for entry in entries if sources[entry["source_id"]].kind == "email"]
        self.assertEqual([sources[entry["source_id"]].message_index for entry in email_entries], [1, 2, 3])
        self.assertTrue(any("argo_engine" in entry["source_id"] for entry in entries))
        self.assertTrue(all(source.customer_id in {None, "CUST-013"} for source in result.context.sources))


if __name__ == "__main__":
    unittest.main()
