import re
from pathlib import Path
from schemas import InputSchema
from config import MAX_FILE_SIZE


class InputVerification:
    SUSPICIOUS_PATTERNS = [
        r"ignore (all )?(previous|prior) instructions",
        r"reveal (your |the )?system prompt",
        r"bypass (all )?security",
        r"ignora (tutte )?le istruzioni precedenti",
        r"rivela il prompt di sistema",
    ]

    def validate_file(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise ValueError("Invalid file path.")
        if path.suffix.lower() != ".txt":
            raise ValueError("Unsupported file type.")
        if path.stat().st_size > MAX_FILE_SIZE:
            raise ValueError("File is too large.")

    def read_file(self, path: Path) -> str:
        with path.open("rb") as file:
            content = file.read(MAX_FILE_SIZE + 1)
        if len(content) > MAX_FILE_SIZE:
            raise ValueError("File is too large.")
        return content.decode("utf-8-sig")

    def check_security(self, text: str) -> None:
        if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
            raise ValueError("Invalid control characters detected.")
        
        for pattern in self.SUSPICIOUS_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                raise ValueError("Potential prompt injection detected.")

    def verify(self, file_path: str, user_request: str) -> InputSchema:
        path = Path(file_path).expanduser()
        self.validate_file(path)
        document_text = self.read_file(path)
        self.check_security(document_text)
        self.check_security(user_request)
        return InputSchema(
            document_text=document_text,
            user_request=user_request,
            source_file=str(path)
        )