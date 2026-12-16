"""Check actual citation support boundaries and safe response release behavior."""

import json
import unittest
from unittest.mock import patch

from app.assistant import build_context, generate_answer, prepare_request
from app.config import AppSettings, DEFAULT_DATA_DIR
from app.grounding import (
    EvidenceUnit, GroundingError, evidence_units, generation_messages, message_size,
    render_response, validate_citations,
    validate_review,
)
from app.ingestion import IngestedData, chunk_text, load_dataset
from app.schemas import (
    EvidenceCitation, GeneratedAnswer, GroundedClaim, LLMResult, ModelUsage, PreparedRequest,
    QueryPlan, SourceMetadata, StructuredQuery, StructuredReview, SupportReview, TextSearch,
)


class GroundingTests(unittest.TestCase):
    """Use small independent evidence to test checks without a running model."""

    def setUp(self):
        """Prepare two documents so tests can distinguish cited and merely retrieved sources."""
        self.settings = AppSettings(_env_file=None)
        source = SourceMetadata(source_id="sla.txt", kind="document", file_path="sla.txt")
        other = SourceMetadata(source_id="refund.txt", kind="document", file_path="refund.txt")
        text = "Critical issues have a first response target within 2 hours and a resolution target within 24 hours."
        self.data = IngestedData(sources={source.source_id: source, other.source_id: other})
        self.data.chunks = chunk_text(text, source) + chunk_text("Refund eligibility depends on the contract.", other)
        self.prepared = PreparedRequest(
            question="What is the first response target for critical issues?", status="ready",
            plan=QueryPlan(task="question", searches=(TextSearch(query="critical support target"),)),
            context=build_context(self.data, [], self.data.chunks, 5500),
        )
        self.units = evidence_units(self.prepared)
        self.good = GeneratedAnswer(status="answered", claims=(GroundedClaim(
            text="Critical issues have a first response target within 2 hours.",
            citations=(EvidenceCitation(evidence_id="E1", quote="first response target within 2 hours"),),
        ),))

    def response(self, model) -> LLMResult:
        """Wrap controlled provider output while preserving real validation and rendering."""
        return LLMResult(content=model.model_dump_json(), usage=ModelUsage(
            model="test", input_tokens=20, output_tokens=10, elapsed_ms=1,
        ))

    def test_reference_quote_quantity_and_currency_checks(self):
        """Reject IDs, excerpts and quantities that are not in the supplied evidence."""
        validate_citations(self.good, self.units)
        cases = [
            ("E99", "first response target within 2 hours", self.good.claims[0].text),
            ("E1", "first response target within 1 hour", self.good.claims[0].text),
            ("E1", "first response target within 2 hours", "First response is within 1 hour."),
            ("E1", "first response target within 2 hours", "Support costs USD 2."),
            ("E1", "first response target within 2 hours", "TKT-999 has a response target of 2 hours."),
        ]
        for evidence_id, quote, text in cases:
            draft = GeneratedAnswer(status="answered", claims=(GroundedClaim(
                text=text, citations=(EvidenceCitation(evidence_id=evidence_id, quote=quote),),
            ),))
            with self.subTest(evidence_id=evidence_id, text=text), self.assertRaises(GroundingError):
                validate_citations(draft, self.units)

    def test_existing_quote_does_not_prove_claim(self):
        """Require semantic review even when the ID and quoted passage both exist."""
        bad = GeneratedAnswer(status="answered", claims=(GroundedClaim(
            text="Critical issues are guaranteed to be resolved immediately.",
            citations=self.good.claims[0].citations,
        ),))
        validate_citations(bad, self.units)
        rejected = SupportReview(supported_claims=[False], auxiliary_supported=True,
                                 addresses_request=False, conflicts_handled=True)
        accepted = SupportReview(supported_claims=[True], auxiliary_supported=True,
                                 addresses_request=True, conflicts_handled=True)
        responses = [self.response(item) for item in (bad, rejected, self.good, accepted)]
        with patch("app.assistant.chat", side_effect=responses) as model:
            result = generate_answer(self.prepared, self.settings)
        self.assertEqual(model.call_count, 4)
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.generation_attempts, 2)
        self.assertNotIn("immediately", result.answer)
        self.assertEqual(result.verification, "model_reviewed")
        self.assertEqual(result.usage.input_tokens, 80)

    def test_failed_review_releases_no_unchecked_text(self):
        """Abstain explicitly after repeated failed support/conflict checks."""
        rejected = SupportReview(supported_claims=[True], auxiliary_supported=True,
                                 addresses_request=True, conflicts_handled=False)
        responses = [self.response(item) for item in (self.good, rejected, self.good, rejected)]
        with patch("app.assistant.chat", side_effect=responses):
            result = generate_answer(self.prepared, self.settings)
        self.assertEqual(result.status, "validation_failed")
        self.assertEqual(result.claims, ())
        self.assertEqual(result.sources, ())
        self.assertIsNone(result.email_draft)
        self.assertNotIn("2 hours", result.answer)

    def test_partial_response_contains_only_validated_claims(self):
        """Keep useful supported facts while disclosing an excluded unsupported statement."""
        wrong = GroundedClaim(text="Critical issues receive a response within 1 hour.",
                              citations=self.good.claims[0].citations)
        draft = self.good.model_copy(update={"claims": (wrong, self.good.claims[0])})
        accepted = SupportReview(supported_claims=[True], auxiliary_supported=True,
                                 addresses_request=True, conflicts_handled=True)
        with patch("app.assistant.chat", side_effect=[self.response(draft), self.response(accepted)]):
            result = generate_answer(self.prepared, self.settings)
        self.assertEqual(result.status, "partial")
        self.assertEqual(len(result.claims), 1)
        self.assertNotIn("1 hour", result.answer)
        self.assertTrue(any("excluded" in text for text in result.uncertainties))

    def test_factual_assertions_cannot_hide_in_gap_requests(self):
        """Reject arbitrary factual gap text before it can appear in the response."""
        draft = self.good.model_copy(update={"status": "insufficient_data",
                                            "missing_information": ("An invented USD 999 fee",)})
        responses = [self.response(draft), self.response(draft)]
        with patch("app.assistant.chat", side_effect=responses):
            result = generate_answer(self.prepared, self.settings)
        self.assertEqual(result.status, "validation_failed")
        self.assertEqual(result.claims, ())
        self.assertNotIn("999", result.model_dump_json())
        self.assertEqual(result.sources, ())

    def test_only_used_sources_are_rendered(self):
        """Attach claim-level markers and omit unrelated retrieved documents from citations."""
        result = render_response(self.prepared, self.good, self.units, "model_reviewed")
        self.assertIn("[1]", result.answer)
        self.assertEqual([reference.source.source_id for reference in result.sources], ["sla.txt"])
        self.assertEqual(result.sources[0].evidence_ids, ("E1",))

    def test_empty_auxiliary_lists_have_no_assertions_to_reject(self):
        """Keep a supported answer when a reviewer flags nonexistent auxiliary text."""
        review = SupportReview(supported_claims=[True], auxiliary_supported=False,
                               addresses_request=True, conflicts_handled=True)
        validate_review(review, self.good)

    def test_generation_budget_counts_instructions_and_question(self):
        """Drop whole units rather than exceeding the window with hidden prompt overhead."""
        unit = next(iter(self.units.values()))
        many = {f"E{index}": EvidenceUnit(text=unit.text * 15, sources=unit.sources) for index in range(20)}
        messages, selected = generation_messages(self.prepared, many, self.settings)
        self.assertLess(len(selected), len(many))
        self.assertGreater(len(selected), 0)
        self.assertLessEqual(message_size(messages) + self.settings.answer_num_predict,
                             self.settings.ollama_num_ctx)

    def test_no_evidence_abstains_without_model(self):
        """Avoid invoking general knowledge when retrieval produces no evidence."""
        empty = self.prepared.model_copy(update={"context": build_context(self.data, [], [], 5500)})
        with patch("app.assistant.chat") as model:
            result = generate_answer(empty, self.settings)
        model.assert_not_called()
        self.assertEqual(result.status, "insufficient_data")
        self.assertTrue(result.missing_information)

    def test_email_draft_keeps_missing_information_explicit(self):
        """Render a reviewed reply with sources and unresolved details, without sending it."""
        prepared = self.prepared.model_copy(update={
            "plan": QueryPlan(task="email_draft", thread_id="THREAD-001"),
        })
        draft = self.good.model_copy(update={"status": "insufficient_data",
                                            "missing_information": ("Confirmed project scope and selected modules",)})
        result = render_response(prepared, draft, self.units, "model_reviewed")
        self.assertIn("Hello,", result.email_draft)
        self.assertIn("Confirmed project scope", result.email_draft)
        self.assertIn("[1]", result.email_draft)
        self.assertEqual(result.missing_information, ("Confirmed project scope and selected modules",))


class AggregateAnswerTests(unittest.TestCase):
    """Verify exact counts and zero-match provenance on the real supplied records."""

    @classmethod
    def setUpClass(cls):
        """Load private input once, or skip dataset-specific checks in a clean checkout."""
        if not DEFAULT_DATA_DIR.is_dir():
            raise unittest.SkipTest("Supply data/ for aggregate-answer checks")
        cls.data = load_dataset()
        cls.settings = AppSettings(_env_file=None)

    def test_zero_match_count_has_file_provenance(self):
        """Cite the searched table for an exact zero rather than inventing matching records."""
        query = StructuredQuery(table="tickets", operation="count", filters=(
            {"field": "priority", "value": "Nonexistent"},
        ))
        prepared = prepare_request("Count tickets with priority Nonexistent", QueryPlan(
            task="record_query", structured_queries=(query,),
        ), self.data, self.settings)
        review = LLMResult(content=StructuredReview(matches_request=True).model_dump_json(),
                           usage=ModelUsage(model="test", elapsed_ms=1))
        with patch("app.assistant.chat", return_value=review) as model:
            result = generate_answer(prepared, self.settings)
        self.assertEqual(model.call_count, 1)
        self.assertEqual(result.verification, "deterministic")
        self.assertIn("0 tickets", result.answer)
        self.assertEqual(result.sources[0].source.file_path, "tickets/support_tickets_80.csv")
        self.assertIsNone(result.sources[0].source.record_id)
        self.assertEqual(json.loads(prepared.context.text)["structured"][0]["total_count"], 0)

    def test_proxy_query_is_not_an_sla_breach_answer(self):
        """Reject a valid count when its filters cannot establish the requested condition."""
        prepared = prepare_request("Which tickets breached first-response SLA?", QueryPlan(
            task="record_query", structured_queries=(StructuredQuery(table="tickets", filters=(
                {"field": "status", "value": "Open"}, {"field": "priority", "value": "Critical"},
            )),),
        ), self.data, self.settings)
        review = LLMResult(content=StructuredReview(
            matches_request=False, missing_fields=["first_response_at"],
        ).model_dump_json(), usage=ModelUsage(model="test", elapsed_ms=1))
        with patch("app.assistant.chat", return_value=review):
            result = generate_answer(prepared, self.settings)
        self.assertEqual(result.status, "insufficient_data")
        self.assertIn("first_response_at", result.missing_information)
        self.assertNotIn("TKT-", result.answer)


if __name__ == "__main__":
    unittest.main()
