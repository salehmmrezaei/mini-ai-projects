import pymupdf
import re


class DocumentInspector:

    def inspect_document(self, doc: pymupdf.Document) -> list[dict]:
        inspection = []
        for page in doc:
            inspection.append(self.inspect_page(page))
        return inspection

    def inspect_page(self, page: pymupdf.Page) -> dict:
        images = page.get_image_info()
        page_width = page.rect.width
        page_height = page.rect.height
        text = page.get_text("text").strip() # removes leading and trailing whitespace from the start and end of the text
        image_coverage = self.calculate_image_coverage(images, page_width, page_height)
        text_quality_score = self.calculate_text_quality(text)
        classification = self.classify_page(len(text), text_quality_score, image_coverage)
        return {
            "page_number": page.number + 1,
            "width": page_width,
            "height": page_height,
            "char_count": len(text),
            "word_count": len(text.split()),
            "image_count": len(images),
            "image_coverage": image_coverage,
            "text_quality_score": text_quality_score,
            "page_type": classification
        }


    def calculate_image_coverage(self, images, page_width, page_height) -> float:
        total_image_area = sum(pymupdf.Rect(img["bbox"]).get_area() for img in images)
        return total_image_area/(page_width*page_height)

    def calculate_text_quality(self, text: str) -> float:
        clean_text = re.sub(r'\s+', '', text)  # Removes spaces, tabs, newlines
        if not clean_text:
            return 0.0
        total_chars = len(clean_text)
        alphanumeric_ratio = sum(c.isalnum() for c in clean_text) / total_chars
        printable_ratio = sum(c.isprintable() for c in clean_text) / total_chars
        replacement_ratio = sum(c == "\ufffd" for c in clean_text) / total_chars
        return max(0.7*alphanumeric_ratio + 0.3*printable_ratio - replacement_ratio,0.0)

    def classify_page(
        self,
        char_count: int,
        text_quality_score: float,
        image_coverage: float
    ) -> str:
        # 1. Virtually no characters and no significant images -> Empty
        if char_count == 0 and image_coverage < 0.1:
            return "empty"

        # 2. High image coverage with either no text OR garbage OCR text (e.g., 200 chars, 0.15 quality) -> Scanned
        if image_coverage >= 0.7 and (char_count < 50 or text_quality_score < 0.5):
            return "scanned"

        # 3. Significant readable text AND significant image coverage (e.g., 450 chars, 0.92 quality, 0.65 coverage) -> Mixed
        if char_count >= 50 and text_quality_score >= 0.5 and image_coverage >= 0.3:
            return "mixed"

        # 4. Very few characters with no images (e.g., 12 chars, 0.95 quality, 0.00 coverage) -> Uncertain
        if char_count < 50 and image_coverage < 0.3:
            return "uncertain"

        # 5. Solid readable text with low image coverage (e.g., 1500 chars, 0.95 quality, 0.03 coverage) -> Native
        if text_quality_score >= 0.5:
            return "native"

        return "uncertain"
