import pymupdf
import hashlib
from pathlib import Path
from schemas import DocumentSchema, PageSchema


class DocumentLoader:
    def load(self, file_path: str) -> DocumentSchema:
        path = Path(file_path).expanduser()

        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        loaders = {
            ".pdf": self._load_pdf,
            ".txt": self._load_text,
            ".md": self._load_text,
        }

        loader = loaders.get(path.suffix.lower())

        if loader is None:
            raise ValueError(f"Unsupported format: {path.suffix}")

        return loader(path)

    def _load_pdf(self, path: Path) -> DocumentSchema:
        with pymupdf.open(path) as document:

            if document.needs_pass:
                raise ValueError("Password-protected PDF.")

            pages = [
                PageSchema(
                    page_number=page.number + 1,
                    text=page.get_text(sort=True)
                )
                for page in document
            ]

            return DocumentSchema(
                document_id=self._generate_id(path),
                filename=path.name,
                total_pages=document.page_count,
                pages=pages,
                metadata=document.metadata or {}
            )


    def _load_text(self, path: Path) -> DocumentSchema:
        text = path.read_text(encoding="utf-8-sig")

        return DocumentSchema(
            document_id=self._generate_id(path),
            filename=path.name,
            total_pages=1,
            pages=[
                PageSchema(
                    page_number=1,
                    text=text
                )
            ],
            metadata={}
        )


    def _generate_id(self, path: Path) -> str:
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()