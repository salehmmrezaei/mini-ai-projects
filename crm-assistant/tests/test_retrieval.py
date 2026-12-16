"""Verify exact dataset queries and real local search/index behavior."""

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from app.config import DEFAULT_DATA_DIR, DEFAULT_MODEL_DIR
from app.ingestion import IngestedData, chunk_text, load_dataset
from app.retrieval import (
    customer_history, hybrid_search, index_fingerprint, keyword_search,
    open_index, query_structured, resolve_customer, semantic_search,
)
from app.schemas import RecordFilter, SearchScope, SourceMetadata, StructuredQuery


class StructuredRetrievalTests(unittest.TestCase):
    """Check complete filtering, counts and ID-based joins on the supplied data."""

    @classmethod
    def setUpClass(cls):
        """Load the supplied data once or explicitly skip private-data checks."""
        if not DEFAULT_DATA_DIR.is_dir():
            raise unittest.SkipTest("Supply data/ for dataset retrieval checks")
        cls.data = load_dataset()

    def test_exact_filters_and_counts(self):
        """Distinguish literal Open from unresolved tickets and retain count evidence."""
        filters = (
            RecordFilter(field="priority", value="Critical"),
            RecordFilter(field="status", operator="in",
                         value=["Open", "In Progress", "Pending Customer"]),
        )
        query = StructuredQuery(table="tickets", filters=filters)
        result = query_structured(self.data, query)
        self.assertEqual(result.total_count, 5)
        self.assertEqual({row["ticket_id"] for row in result.records},
                         {"TKT-005", "TKT-035", "TKT-055", "TKT-062", "TKT-065"})
        self.assertEqual(len({row["customer_id"] for row in result.records}), 4)
        counted = query_structured(self.data, query.model_copy(update={"operation": "count"}))
        self.assertEqual(counted.total_count, 5)
        self.assertEqual(counted.records, [])
        self.assertEqual(counted.source_ids, result.source_ids)
        customers = query_structured(self.data, query.model_copy(update={"distinct": "customer_id"}))
        self.assertEqual(customers.total_count, 4)
        self.assertEqual({row["customer_id"] for row in customers.records},
                         {"CUST-035", "CUST-043", "CUST-039", "CUST-011"})
        self.assertEqual(customers.source_ids, result.source_ids)
        literal = query_structured(self.data, StructuredQuery(table="tickets", filters=(
            filters[0], RecordFilter(field="status", value="Open"),
        )))
        self.assertEqual([row["ticket_id"] for row in literal.records], ["TKT-035"])
        self.assertEqual(query_structured(self.data, StructuredQuery(table="tickets")).total_count, 80)

    def test_join_provenance(self):
        """Join a name variation by ID and cite both the ticket and customer row."""
        result = query_structured(self.data, StructuredQuery(
            table="tickets", include_customer=True,
            filters=(RecordFilter(field="ticket_id", value="TKT-007"),),
        ))
        self.assertEqual(result.total_count, 1)
        record = result.records[0]
        self.assertEqual(record["company_name"], "CloudNest Solutions FZ-LLC")
        self.assertEqual(record["customer_company_name"], "CloudNest Solutions")
        self.assertEqual(set(result.source_ids), {
            "tickets/support_tickets_80.csv#TKT-007", "crm_records/customers.csv#CUST-018",
        })

    def test_customer_resolution_and_complete_history(self):
        """Resolve exact names/IDs and require clarification for the duplicate company."""
        self.assertEqual(resolve_customer(self.data, " bluewave real estate "), "CUST-006")
        self.assertEqual(resolve_customer(self.data, "cust-001"), "CUST-001")
        self.assertEqual(resolve_customer(self.data, "CloudNest Solutions FZ-LLC"), "CUST-018")
        with self.assertRaisesRegex(ValueError, "CUST-001, CUST-036"):
            resolve_customer(self.data, "Alpha Trading LLC")
        with self.assertRaisesRegex(ValueError, "No matching customer"):
            resolve_customer(self.data, "No such company")
        history = customer_history(self.data, "CUST-001")
        self.assertTrue(history)
        self.assertEqual({chunk.source.customer_id for chunk in history}, {"CUST-001"})
        self.assertEqual({chunk.chunk_id for chunk in history},
                         {chunk.chunk_id for chunk in self.data.chunks
                          if chunk.source.customer_id == "CUST-001"})

    def test_typed_and_missing_filters(self):
        """Handle numeric/date literals, missing values and literal text comparisons."""
        missing = query_structured(self.data, StructuredQuery(table="tickets", filters=(
            RecordFilter(field="resolution_note", operator="is_missing"),
        )))
        self.assertEqual(missing.total_count, 38)
        self.assertTrue(all(row["resolution_note"] is None for row in missing.records))
        numeric = query_structured(self.data, StructuredQuery(table="customers", filters=(
            RecordFilter(field="company_size", operator="gte", value=100),
        )))
        self.assertTrue(numeric.records)
        self.assertTrue(all(row["company_size"] >= 100 for row in numeric.records))
        dated = query_structured(self.data, StructuredQuery(table="tickets", filters=(
            RecordFilter(field="created_at", operator="gte", value="2025-06-01"),
        )))
        self.assertTrue(dated.records)
        self.assertTrue(all(row["created_at"].month == 6 for row in dated.records))
        literal = query_structured(self.data, StructuredQuery(table="customers", filters=(
            RecordFilter(field="company_name", operator="contains", value=".*"),
        )))
        self.assertEqual(literal.total_count, 0)

    def test_invalid_queries(self):
        """Reject unknown fields/operators, mismatched types and unsupported joins."""
        invalid = [
            StructuredQuery(table="tickets", filters=(RecordFilter(field="__import__('os')"),)),
            StructuredQuery(table="customers", filters=(
                RecordFilter(field="company_size", operator="gt", value=True),)),
            StructuredQuery(table="tickets", filters=(
                RecordFilter(field="status", operator="in", value=[]),)),
            StructuredQuery(table="tickets", filters=(
                RecordFilter(field="created_at", operator="gte", value="bad"),)),
            StructuredQuery(table="tickets", filters=(
                RecordFilter(field="status", operator="gt", value="Open"),)),
            StructuredQuery(table="leads", include_customer=True),
        ]
        for query in invalid:
            with self.subTest(query=query), self.assertRaises(ValueError):
                query_structured(self.data, query)
        with self.assertRaises(ValidationError):
            RecordFilter(field="status", operator="eval", value="Open")


class TextRetrievalTests(unittest.TestCase):
    """Exercise keyword ranking and real Chroma/MiniLM retrieval on small evidence."""

    def setUp(self):
        """Prepare independent source-linked text without mocking the vector store."""
        entries = [
            ("sla", "document", None,
             "Critical support issues receive a first response within 2 hours and have a resolution target of 24 hours."),
            ("product", "document", None,
             "Argo Engine recognizes scanned PDFs and extracts document fields using optical character recognition."),
            ("account-1", "sales_note", "CUST-1", "The customer requested branch permissions and data migration."),
            ("account-2", "sales_note", "CUST-2", "The customer requested branch permissions and data migration."),
        ]
        self.data = IngestedData()
        for source_id, kind, customer_id, text in entries:
            source = SourceMetadata(source_id=source_id, kind=kind, file_path="test.txt",
                                    customer_id=customer_id)
            self.data.sources[source_id] = source
            self.data.chunks.extend(chunk_text(text, source))

    def require_model(self):
        """Keep routine tests offline unless the real model has been cached explicitly."""
        if not ((DEFAULT_MODEL_DIR / "onnx.tar.gz").exists()
                or (DEFAULT_MODEL_DIR / "onnx/model.onnx").exists()):
            self.skipTest("Cache the local embedding model with open_index(load_dataset()) first")

    def test_keyword_scope_and_no_match(self):
        """Preserve distinct records with identical text and enforce metadata scopes."""
        hits = keyword_search(self.data.chunks, "branch permissions", top_k=10)
        self.assertEqual({hit.chunk.source.source_id for hit in hits}, {"account-1", "account-2"})
        scoped = keyword_search(self.data.chunks, "branch permissions", scope=SearchScope(customer_id="CUST-1"))
        self.assertEqual([hit.chunk.source.source_id for hit in scoped], ["account-1"])
        self.assertEqual(keyword_search(self.data.chunks, "xyzzyunknownword"), [])
        self.assertEqual(keyword_search(self.data.chunks, "?!"), [])
        proposal = SourceMetadata(
            source_id="crm-proposal", kind="document", file_path="files/proposals.zip",
            archive_member="documents/proposals/implementation_proposal_crm.txt",
        )
        evidence = self.data.chunks + chunk_text("CRM deployments take three to five weeks.", proposal)
        filename_match = keyword_search(evidence, "CRM implementation", top_k=1)
        self.assertEqual(filename_match[0].chunk.source.source_id, "crm-proposal")
        with self.assertRaises(ValueError):
            keyword_search(self.data.chunks, " ")
        with self.assertRaises(ValueError):
            keyword_search(self.data.chunks, "branch", top_k=0)

    def test_semantic_and_hybrid_search(self):
        """Retrieve paraphrased facts and combine ranks without crossing customer scope."""
        self.require_model()
        with tempfile.TemporaryDirectory() as directory:
            index = open_index(self.data, directory)
            semantic = semantic_search(index, "How quickly will support acknowledge a severe incident?", top_k=1)
            self.assertEqual(semantic[0].chunk.source.source_id, "sla")
            hybrid = hybrid_search(index, "scanned PDF document extraction", top_k=2)
            self.assertEqual(hybrid[0].chunk.source.source_id, "product")
            self.assertEqual(len({hit.chunk.chunk_id for hit in hybrid}), len(hybrid))
            scoped = hybrid_search(index, "branch permissions", scope=SearchScope(customer_id="CUST-2"))
            self.assertEqual([hit.chunk.source.source_id for hit in scoped], ["account-2"])
            self.assertEqual(semantic_search(index, "migration", scope=SearchScope(customer_id="absent")), [])
            documents = semantic_search(index, "migration", top_k=20, scope=SearchScope(kinds=("document",)))
            self.assertEqual({hit.chunk.source.source_id for hit in documents}, {"sla", "product"})
            with self.assertRaisesRegex(ValueError, "max tokens"):
                semantic_search(index, "evidence " * 400)

    def test_index_reuse_staleness_and_rebuild(self):
        """Reuse persistent vectors and explicitly rebuild changed or incomplete evidence."""
        self.require_model()
        with tempfile.TemporaryDirectory() as directory:
            index = open_index(self.data, directory)
            reopened = open_index(self.data, directory)
            self.assertEqual(index.collection.id, reopened.collection.id)
            oversized = IngestedData(chunks=[
                self.data.chunks[0].model_copy(update={"text": "evidence " * 400}),
            ])
            with self.assertRaisesRegex(ValueError, "re-ingest with a smaller max_chars"):
                open_index(oversized, directory, rebuild=True)
            self.assertEqual(index.collection.count(), 4)
            changed = IngestedData(chunks=[
                self.data.chunks[0].model_copy(update={
                    "text": "Updated support target.", "end_char": len("Updated support target."),
                }),
            ])
            self.assertNotEqual(index_fingerprint(changed.chunks), index_fingerprint(self.data.chunks))
            with self.assertRaisesRegex(ValueError, "stale or incomplete"):
                open_index(changed, directory)
            rebuilt = open_index(changed, directory, rebuild=True)
            self.assertNotEqual(index.collection.id, rebuilt.collection.id)
            self.assertEqual(rebuilt.collection.count(), 1)
            self.assertEqual(rebuilt.collection.get(include=["documents"])["documents"], ["Updated support target."])
            rebuilt.collection.delete(ids=[changed.chunks[0].chunk_id])
            with self.assertRaisesRegex(ValueError, "stale or incomplete"):
                open_index(changed, directory)


if __name__ == "__main__":
    unittest.main()
