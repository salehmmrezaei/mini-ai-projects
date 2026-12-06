import pdfplumber


class TableExtractor:

    def process_pages(self, file_path: str, page_numbers: list[int]) -> list[dict]:
        if not page_numbers:
            return []

        with pdfplumber.open(file_path) as pdf:
            return [
                self.process_single_page(pdf.pages[page_num - 1])
                for page_num in page_numbers
            ]

    def process_single_page(self, page: pdfplumber.page.Page) -> dict:
        tables = page.extract_tables() or []
        return {
            "page_number": page.page_number,
            "table_count": len(tables),
            "tables": tables,
        }
