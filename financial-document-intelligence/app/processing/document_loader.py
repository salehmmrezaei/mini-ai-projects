from pathlib import Path
import pymupdf


class DocumentLoader:
    """A stateless class to validate and load PDFs using PyMuPDF."""

    def load_pdf(self, path: str | Path) -> pymupdf.Document:
        file_path = Path(path)
        self._validate_file(file_path)
        return pymupdf.open(file_path)

    def _validate_file(self, file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found at: {file_path}")
        if not file_path.is_file():
            raise ValueError(f"Expected a file, got a directory: {file_path}")
        if file_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")
