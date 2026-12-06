from collections import defaultdict
from document_loader import DocumentLoader
from document_inspector import DocumentInspector
from ocr_processor import OCRProcessor
from text_extractor import NativeTextProcessor
from table_extractor import TableExtractor


class Orchestrator:
    def __init__(self):
        self.loader = DocumentLoader()
        self.inspector = DocumentInspector()
        self.ocr = OCRProcessor()
        self.text_extractor = NativeTextProcessor()
        self.table_extractor = TableExtractor()

    def process_document(self, file_path: str) -> list[dict]:
        with self.loader.load_pdf(file_path) as doc:
            inspection = self.inspector.inspect_document(doc)

        pages_by_type = defaultdict(list)

        for page in inspection:
            pages_by_type[page["page_type"]].append(page)

        native_pages = [
            doc[e["page_number"] - 1]
            for e in pages_by_type["native"]
        ]

        mixed_pages = [
            doc[e["page_number"] - 1]
            for e in pages_by_type["mixed"]
        ]

        # Prepare pages
        text_pages = native_pages + mixed_pages

        page_numbers = [page.number + 1 for page in text_pages]

        # Extract text and tables
        native_results = self.text_extractor.process_pages(text_pages)

        tables = self.table_extractor.process_pages(file_path, page_numbers)

        # Index tables by page number
        tables_by_page = {table["page_number"]: table for table in tables}

        # Merge extraction results
        for result in native_results:
            result.update(
                tables_by_page.get(result["page_number"], {})
            )

        return sorted(
            native_results,
            key=lambda result: result["page_number"]
        )