from collections import defaultdict

from financial_document_intelligence.processing.document_loader import DocumentLoader
from financial_document_intelligence.processing.document_inspector import DocumentInspector
from financial_document_intelligence.processing.ocr_processor import OCRProcessor
from financial_document_intelligence.processing.text_extractor import NativeTextProcessor
from financial_document_intelligence.processing.table_extractor import TableExtractor
from financial_document_intelligence.processing.preprocess import TextPreprocessor


class Orchestrator:
    def __init__(self):
        self.loader = DocumentLoader()
        self.inspector = DocumentInspector()
        self.ocr = OCRProcessor()
        self.text_extractor = NativeTextProcessor()
        self.table_extractor = TableExtractor()
        self.preprocessor = TextPreprocessor()

    def needs_ocr(self, text: str) -> bool:
        clean_text = "".join(text.split())
        return len(clean_text) < 50

    def process_document(self, file_path: str) -> list[dict]:
        with self.loader.load_pdf(file_path) as doc:
            # 1. Inspect document
            inspection = self.inspector.inspect_document(doc)

            # 2. Group pages by classification
            pages_by_type = defaultdict(list)

            for page in inspection:
                pages_by_type[page["page_type"]].append(page)

            # 3. Prepare page objects
            native_pages = [
                doc[e["page_number"] - 1]
                for e in pages_by_type["native"]
            ]

            mixed_pages = [
                doc[e["page_number"] - 1]
                for e in pages_by_type["mixed"]
            ]

            scanned_pages = [
                doc[e["page_number"] - 1]
                for e in pages_by_type["scanned"]
            ]

            uncertain_pages = [
                doc[e["page_number"] - 1]
                for e in pages_by_type["uncertain"]
            ]

            # 4. Native text extraction
            text_pages = native_pages + mixed_pages

            native_results = self.text_extractor.process_pages(
                text_pages
            )

            # 5. Table extraction
            table_pages = text_pages + uncertain_pages

            page_numbers = [
                page.number + 1
                for page in table_pages
            ]

            tables = self.table_extractor.process_pages(
                file_path, page_numbers
            )

            tables_by_page = {
                table["page_number"]: table
                for table in tables
            }

            # Merge native text and tables
            for result in native_results:
                result.update(
                    tables_by_page.get(result["page_number"], {})
                )

            # 6. Scanned-page OCR
            scanned_results = self.ocr.process_pages(
                scanned_pages
            )

            # 7. Mixed-page OCR
            mixed_ocr_results = self.ocr.process_pages(
                mixed_pages
            )

            mixed_ocr_by_page = {
                result["page_number"]: result
                for result in mixed_ocr_results
            }

            for result in native_results:
                page_number = result["page_number"]

                if page_number in mixed_ocr_by_page:
                    ocr_result = mixed_ocr_by_page[page_number]
                    result["ocr_text"] = ocr_result["text"]
                    result["ocr_confidence"] = ocr_result["ocr_confidence"]
                    result["extraction_method"] = "mixed"

            # 8. Uncertain-page processing
            uncertain_results = (
                self.text_extractor.process_pages(uncertain_pages)
            )

            for result in uncertain_results:
                page_number = result["page_number"]

                # Merge available tables
                result.update(
                    tables_by_page.get(page_number, {})
                )

                # Evaluate native text
                if self.needs_ocr(result["text"]):
                    page = doc[page_number - 1]
                    ocr_result = self.ocr.process_single_page(page)
                    result["ocr_confidence"] = ocr_result["ocr_confidence"]

                    if ocr_result["text"].strip():
                        result["native_text"] = result["text"]
                        result["text"] = ocr_result["text"]
                        result["extraction_method"] = "ocr"
                    else:
                        result.setdefault(
                            "warning",
                            "OCR fallback returned no text"
                        )

            # 9. Empty-page handling
            empty_results = []

            for page in pages_by_type["empty"]:
                result = {
                    **page,
                    "text": "",
                    "extraction_method": "none",
                    "table_count": 0,
                    "tables": []
                }
                result.setdefault("warning", "Empty page")
                empty_results.append(result)

            # 10. Aggregate all extraction results
            all_results = (
                native_results
                + scanned_results
                + uncertain_results
                + empty_results
            )

            # 11. Restore original document order
            sorted_results = sorted(
                all_results,
                key=lambda result: result["page_number"]
            )

            # 12. Preprocess extracted text
            return self.preprocessor.process_pages(sorted_results)
