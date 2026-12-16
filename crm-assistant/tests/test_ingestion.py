"""Check real dataset ingestion and a few independent malformed-input cases."""

import csv
import json
import re
import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from app.config import DEFAULT_DATA_DIR
from app.ingestion import (
    IngestedData, chunk_text, load_archive, load_dataset, load_emails,
    load_table, validate_relationships,
)
from app.schemas import SourceMetadata


class DatasetTests(unittest.TestCase):
    """Verify expected counts, normalization and provenance on the supplied data."""

    @classmethod
    def setUpClass(cls):
        """Load private input once, or explain its absence in a clean checkout."""
        if not DEFAULT_DATA_DIR.is_dir():
            raise unittest.SkipTest("Supply the original data/ folder for dataset checks")
        cls.data = load_dataset()

    def test_counts_and_normalization(self):
        """Retain every record while normalizing numeric, date and missing values."""
        self.assertEqual(
            {name: len(table) for name, table in self.data.tables.items()},
            {"customers": 50, "leads": 50, "sales_notes": 100, "tickets": 80},
        )
        kinds = Counter(source.kind for source in self.data.sources.values())
        self.assertEqual(kinds["email"], 54)
        self.assertEqual(kinds["meeting_note"], 15)
        self.assertEqual(kinds["document"], 19)
        self.assertEqual(len(self.data.sources), 368)
        self.assertEqual(self.data.tables["tickets"]["resolution_note"].isna().sum(), 38)
        self.assertEqual(str(self.data.tables["customers"]["company_size"].dtype), "Int64")
        date = self.data.tables["sales_notes"].iloc[0]["meeting_date"]
        self.assertIsInstance(date, datetime)
        self.assertIsNone(date.tzinfo)

    def test_identity_and_relationships(self):
        """Keep ambiguous customers, name variations and unlinked leads intact."""
        customers = self.data.tables["customers"]
        alpha = customers[customers["company_name"] == "Alpha Trading LLC"]
        self.assertEqual(set(alpha["customer_id"]), {"CUST-001", "CUST-036"})
        source = self.data.sources["sales/sales_notes.csv#NOTE-022"]
        self.assertEqual(source.customer_id, "CUST-031")
        self.assertEqual(source.company_name, "SafeHands Home Care LLC")
        self.assertEqual(self.data.sources["sales/sales_notes.csv#NOTE-010"].customer_id, "CUST-008")
        self.assertIsNone(self.data.sources["crm_records/leads.csv#LEAD-003"].customer_id)
        self.assertTrue(any("records kept separate" in item for item in self.data.warnings))
        self.assertTrue(any("name differs" in item for item in self.data.warnings))
        self.assertTrue(any("lead remains unlinked" in item for item in self.data.warnings))
        broken = IngestedData(tables=self.data.tables, sources={
            "orphan": SourceMetadata(source_id="orphan", kind="ticket",
                                     file_path="tickets/test.csv", customer_id="CUST-999"),
        })
        with self.assertRaisesRegex(ValueError, "unknown customer_id"):
            validate_relationships(broken)

    def test_sources_chunks_and_stability(self):
        """Check locators, message order, text coverage and repeatable identifiers."""
        for table in self.data.tables.values():
            for row_number, source_id in enumerate(table["source_id"], start=2):
                self.assertEqual(self.data.sources[source_id].row_number, row_number)
        messages = [source for source in self.data.sources.values()
                    if source.kind == "email" and source.record_id == "THREAD-001"]
        self.assertEqual([source.message_index for source in messages], [1, 2, 3])
        ids = [chunk.chunk_id for chunk in self.data.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [chunk.chunk_id for chunk in load_dataset().chunks])
        for source in self.data.sources.values():
            chunks = [chunk for chunk in self.data.chunks if chunk.source.source_id == source.source_id]
            self.assertTrue(chunks)
            self.assertTrue(all(0 < len(chunk.text) <= 1200 for chunk in chunks))
            if source.archive_member:
                with ZipFile(DEFAULT_DATA_DIR / source.file_path) as archive:
                    text = archive.read(source.archive_member).decode("utf-8-sig")
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                for chunk in chunks:
                    self.assertEqual(text[chunk.start_char:chunk.end_char], chunk.text)
                self.assertEqual(re.sub(r"\s", "", text),
                                 re.sub(r"\s", "", "".join(chunk.text for chunk in chunks)))


class InputValidationTests(unittest.TestCase):
    """Exercise invalid and boundary inputs using small temporary files."""

    def setUp(self):
        """Create an isolated input directory for each test."""
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_chunk_boundaries(self):
        """Bound oversized text while preserving content and rejecting bad limits."""
        source = SourceMetadata(source_id="test", kind="document", file_path="test.txt")
        text = "  Overview\n\n" + "Useful evidence and context. " * 20 + "x" * 80
        chunks = chunk_text(text, source, 40)
        self.assertTrue(all(len(chunk.text) <= 40 for chunk in chunks))
        self.assertEqual(re.sub(r"\s", "", text),
                         re.sub(r"\s", "", "".join(chunk.text for chunk in chunks)))
        for chunk in chunks:
            self.assertEqual(text[chunk.start_char:chunk.end_char], chunk.text)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                chunk_text(text, source, limit)

    def test_csv_errors_and_normalization(self):
        """Reject schema, shape, duplicate and date errors; retain unknown dates."""
        path = self.root / "sales/sales_notes.csv"
        path.parent.mkdir()
        header = ["note_id", "customer_id", "company_name", "sales_rep", "meeting_date", "note_text"]
        row = ["NOTE-1", "CUST-1", "Example", "Rep", "2025-03-01 09:00", "Useful note"]
        cases = [
            ([header[:-1], row[:-1]], "missing columns"),
            ([header, row, row], "duplicate note_id"),
            ([header, row[:-1]], "field count"),
            ([header, [*row[:4], "invalid-date", row[5]]], "invalid ISO date"),
            ([header], "no records"),
        ]
        for records, error in cases:
            with self.subTest(error=error):
                with path.open("w", newline="") as handle:
                    csv.writer(handle).writerows(records)
                with self.assertRaisesRegex(ValueError, error):
                    load_table(self.root, "sales_notes", IngestedData(), 1200)
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerows([header, [" NOTE-1 ", *row[1:4], "", row[5]]])
        result = IngestedData()
        load_table(self.root, "sales_notes", result, 1200)
        self.assertEqual(result.tables["sales_notes"].iloc[0]["note_id"], "NOTE-1")
        self.assertIsNone(next(iter(result.sources.values())).date)
        self.assertTrue(result.warnings)

    def test_email_validation_and_order(self):
        """Reject broken threads and keep source order when dates run backwards."""
        path = self.root / "emails/email_threads.json"
        path.parent.mkdir()
        message = {"from_name": "Client", "from_email": "client@example.test",
                   "to_name": "Rep", "to_email": "rep@example.test",
                   "timestamp": "2025-03-02 09:00", "body": "Please confirm scope."}
        thread = {"thread_id": "THREAD-1", "customer_id": "CUST-1",
                  "company_name": "Example", "subject": "Scope", "messages": [message]}
        cases = [({}, "nonempty list"), ([], "nonempty list"),
                 ([{**thread, "messages": []}], "invalid structure"),
                 ([thread, thread], "duplicate thread_id"),
                 ([{**thread, "messages": [{**message, "timestamp": "bad"}]}], "invalid ISO date")]
        for payload, error in cases:
            with self.subTest(error=error):
                path.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, error):
                    load_emails(self.root, IngestedData(), 1200)
        thread["messages"].append({**message, "timestamp": "2025-03-01 09:00"})
        path.write_text(json.dumps([thread]))
        result = IngestedData()
        load_emails(self.root, result, 1200)
        self.assertEqual([source.date.day for source in result.sources.values()], [2, 1])
        self.assertTrue(any("file order retained" in warning for warning in result.warnings))

    def test_archive_validation(self):
        """Read text in memory and reject unsafe, unsupported, empty or corrupt ZIPs."""
        path = self.root / "test.zip"
        cases = [("../outside.txt", "Evidence", "unsafe archive"),
                 ("scan.pdf", "Not a supported format", "unsupported"),
                 ("empty.txt", "  ", "empty source text")]
        for name, content, error in cases:
            with self.subTest(name=name):
                with ZipFile(path, "w") as archive:
                    archive.writestr(name, content)
                with self.assertRaisesRegex(ValueError, error):
                    load_archive(self.root, path, IngestedData(), 1200)
        with ZipFile(path, "w"):
            pass
        with self.assertRaisesRegex(ValueError, "no text documents"):
            load_archive(self.root, path, IngestedData(), 1200)
        path.write_bytes(b"not a zip")
        with self.assertRaises(BadZipFile):
            load_archive(self.root, path, IngestedData(), 1200)
        with ZipFile(path, "w") as archive:
            archive.writestr("documents/policy.txt", "Policy\r\n\r\nEvidence")
        result = IngestedData()
        load_archive(self.root, path, result, 1200)
        self.assertEqual(result.chunks[0].text, "Policy\n\nEvidence")
        self.assertEqual(result.chunks[0].source.archive_member, "documents/policy.txt")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["test.zip"])

    def test_meeting_header_metadata(self):
        """Use explicit header metadata and reject missing or duplicate identity."""
        path = self.root / "meeting_notes_15_files.zip"
        header = "Client: Example\nCustomer ID: CUST-1\nDate: 2025-03-01 09:00"
        with ZipFile(path, "w") as archive:
            archive.writestr("meeting_notes/note.txt", header + "\n\nSummary:\nCustomer ID: CUST-999")
        result = IngestedData()
        load_archive(self.root, path, result, 1200)
        self.assertEqual(next(iter(result.sources.values())).customer_id, "CUST-1")
        for content in ("Client: Example", header + "\nCustomer ID: CUST-2"):
            with self.subTest(content=content):
                with ZipFile(path, "w") as archive:
                    archive.writestr("meeting_notes/note.txt", content)
                with self.assertRaisesRegex(ValueError, "meeting"):
                    load_archive(self.root, path, IngestedData(), 1200)

    def test_missing_dataset(self):
        """Fail clearly for a nonexistent root or an incomplete supplied dataset."""
        with self.assertRaisesRegex(FileNotFoundError, "directory does not exist"):
            load_dataset(self.root / "missing")
        with self.assertRaisesRegex(FileNotFoundError, "Missing dataset archives"):
            load_dataset(self.root)


if __name__ == "__main__":
    unittest.main()
