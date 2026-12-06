import unicodedata
import re

class TextPreprocessor:

    def normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def remove_control_characters(self, text: str) -> str:
        return "".join(
        char for char in text
        if unicodedata.category(char) != "Cc"
        or char in "\n\t\r"
    )

    def normalize_whitespace(self, text: str) -> str:
        # Normalize line endings
        # Example: "a\r\nb\rc" -> "a\nb\nc"
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Collapse consecutive spaces and tabs
        # Example: "a   b\t\tc" -> "a b c"
        text = re.sub(r"[ \t]+", " ", text)

        # Strip whitespace from each line
        # Example: " a \n b " -> "a\nb"
        text = "\n".join(line.strip() for line in text.split("\n"))

        # Reduce excessive blank lines
        # Example: "a\n\n\n\nb" -> "a\n\nb"
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip leading and trailing whitespace/newlines from the whole string
        # Example: "\n\nHello world\n\n" -> "Hello world"
        return text.strip()

    def preprocess_text(self, text: str) -> str:
        normalized_unicode = self.normalize_unicode(text)
        control_char_free = self.remove_control_characters(normalized_unicode)
        clean_text = self.normalize_whitespace(control_char_free)
        return clean_text

    def process_single_page(self, page: dict) -> dict:
        result = page.copy()
        result["cleaned_text"] = self.preprocess_text(result["text"])
        if "ocr_text" in result:
            result["cleaned_ocr_text"] = self.preprocess_text(
                result["ocr_text"]
            )
        if "native_text" in result:
            result["cleaned_native_text"] = self.preprocess_text(
                result["native_text"]
            )

        return result

    def process_pages(self, pages: list[dict]) -> list[dict]:
        return [self.process_single_page(p) for p in pages]
