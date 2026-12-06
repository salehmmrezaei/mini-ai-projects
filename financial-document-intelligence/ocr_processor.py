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

    def extract_text(self, image: Image.Image) -> tuple[str, float|None]:
        data = pytesseract.image_to_data(image, lang="eng", output_type=pytesseract.Output.DICT)
        text = self.reconstruct_text(data)
        confidence = self.calculate_confidence(data)
        return (text, confidence)

    def process_single_page(self, page: pymupdf.Page) -> dict:
        image = self.page_to_image(page)
        processed_image = self.preprocess_image(image)
        text, confidence = self.extract_text(processed_image)
        return {
            "page_number": page.number+1,
            "text": text,
            "ocr_confidence": confidence,
            "extraction_method": "ocr"
        }

    def process_pages(self, pages:  list[pymupdf.Page]) -> list[dict]:
        return [self.process_single_page(page) for page in pages]

    def calculate_confidence(self, data: dict) -> float | None:
        valid_scores = []

        for text, confidence in zip(data["text"], data["conf"]):
            confidence = float(confidence)

            if text.strip() and confidence >= 0:
                valid_scores.append(confidence)

        if not valid_scores:
            return None

        return sum(valid_scores) / len(valid_scores)

    def reconstruct_text(self, data: dict) -> str:
        lines = {}

        for i, word in enumerate(data["text"]):
            word = word.strip()

            if not word:
                continue

            line_key = (
                data["page_num"][i],
                data["block_num"][i],
                data["par_num"][i],
                data["line_num"][i]
            )

            lines.setdefault(line_key, []).append(word)

        return "\n".join(
            " ".join(words)
            for words in lines.values()
        )
