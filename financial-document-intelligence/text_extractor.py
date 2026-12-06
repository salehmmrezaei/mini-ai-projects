import pymupdf


class NativeTextProcessor:

    def process_pages(self, pages: list[pymupdf.Page]) -> list[dict]:
        return [self.process_single_page(page) for page in pages]

    def process_single_page(self, page: pymupdf.Page) -> dict:
        return {
            "page_number": page.number + 1,
            "text": page.get_text("text").strip(),
            "extraction_method": "native",
        }
