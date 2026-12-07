import re
import unicodedata

from schemas import DocumentSchema


class DocumentPreprocessor:

    def clean_text(self, text: str) -> str:
        # Normalize Unicode characters
        text = unicodedata.normalize("NFC", text)

        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove control characters except tabs and newlines
        text = re.sub(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
            "",
            text
        )

        return text.strip("\n")

    def process(self, document: DocumentSchema) -> DocumentSchema:
        segments = [
            segment.model_copy(
                update={"text": self.clean_text(segment.text)}
            )
            for segment in document.segments
        ]

        return document.model_copy(
            update={"segments": segments}
        )