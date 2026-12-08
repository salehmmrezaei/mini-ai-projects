import re
import unicodedata

from schemas import DocumentSchema


class DocumentPreprocessor:

    def clean_text(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)

        text = text.replace("\r\n", "\n").replace("\r", "\n")

        text = re.sub(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
            "",
            text
        )

        return text.strip("\n")

    def process(self, document: DocumentSchema) -> DocumentSchema:
        pages = [
            page.model_copy(
                update={"text": self.clean_text(page.text)}
            )
            for page in document.pages
        ]

        return document.model_copy(
            update={"pages": pages}
        )