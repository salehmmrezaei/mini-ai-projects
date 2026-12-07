"""Tesseract OCR with a second layout pass for recognizable invoice tables."""
import re
import pymupdf
from PIL import Image, ImageOps
import pytesseract


class OCRProcessor:
    def page_to_image(self, page: pymupdf.Page) -> Image.Image:
        pix = page.get_pixmap(dpi=300, colorspace=pymupdf.csRGB, alpha=False)
        return Image.frombytes('RGB', (pix.width, pix.height), pix.samples)

    def preprocess_image(self, image: Image.Image) -> Image.Image:
        return ImageOps.autocontrast(image.convert('L'))

    def extract_text(self, image: Image.Image, psm: int = 3) -> tuple[str, float | None]:
        data = pytesseract.image_to_data(image, lang='eng', config=f'--psm {psm}',
                                        output_type=pytesseract.Output.DICT)
        return self.reconstruct_text(data), self.calculate_confidence(data)

    @staticmethod
    def might_contain_invoice_table(text: str) -> bool:
        # The default OCR may split columns into different text blocks.
        text = ' '.join(text.casefold().split())
        return all(re.search(p, text) for p in (r'\bdescription\b', r'\b(?:qty|quantity)\b',
                    r'\bunit\s+price\b', r'\bdiscount\b', r'\b(?:vat|tax)\b', r'\bline\s+total\b'))

    def process_single_page(self, page: pymupdf.Page) -> dict:
        image = self.preprocess_image(self.page_to_image(page))
        text, confidence = self.extract_text(image)
        result = {'page_number': page.number + 1, 'text': text,
                  'ocr_confidence': confidence, 'extraction_method': 'ocr'}
        if self.might_contain_invoice_table(text):
            from financial_document_intelligence.extraction.ocr_line_items import has_invoice_rows
            try:
                alt_text, alt_confidence = self.extract_text(image, psm=6)
                if has_invoice_rows(alt_text):
                    # Do not replace the first pass or pretend this is native text.
                    result['ocr_text'] = alt_text
                    result['ocr_table_confidence'] = alt_confidence
            except (pytesseract.TesseractError, RuntimeError) as exc:
                result['warning'] = f'Alternate OCR layout pass failed: {exc}'
        return result

    def process_pages(self, pages: list[pymupdf.Page]) -> list[dict]:
        return [self.process_single_page(page) for page in pages]

    def calculate_confidence(self, data: dict) -> float | None:
        scores = [float(conf) for word, conf in zip(data['text'], data['conf'])
                  if word.strip() and float(conf) >= 0]
        return sum(scores) / len(scores) if scores else None

    def reconstruct_text(self, data: dict) -> str:
        lines = {}
        for i, word in enumerate(data['text']):
            if not word.strip():
                continue
            key = tuple(data[k][i] for k in ('page_num', 'block_num', 'par_num', 'line_num'))
            lines.setdefault(key, []).append(word.strip())
        return '\n'.join(' '.join(words) for words in lines.values())
