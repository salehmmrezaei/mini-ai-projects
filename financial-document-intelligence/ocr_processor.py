import pymupdf
from PIL import Image, ImageOps
import pytesseract

class OCRProcessor:

    def page_to_image(self, page: pymupdf.Page) -> Image.Image:
        pix = page.get_pixmap(
            dpi=300,
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            (pix.width, pix.height),
            pix.samples
        )

        return image

    def preprocess_image(self, image: Image.Image) -> Image.Image:
        image = image.convert("L")
        image = ImageOps.autocontrast(image)
        return image

    def extract_text(self, image: Image.Image) -> str:
        text = pytesseract.image_to_string(image)
        text = text.strip()
        return text

    def process_single_page(self, page: pymupdf.Page) -> dict:
        image = self.page_to_image(page)
        processed_image = self.preprocess_image(image)
        text = self.extract_text(processed_image)
        return {
            "page_number": page.number+1,
            "text": text,
            "extraction_method": "ocr"
        }

    def process_pages(self, pages:  list[pymupdf.Page]) -> list[dict]:
        return [self.process_single_page(page) for page in pages]
