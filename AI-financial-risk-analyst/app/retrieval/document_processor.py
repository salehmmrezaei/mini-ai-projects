"""Local page extraction. Raster regions are OCRed once, independently of native text."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import subprocess
import pymupdf
from app.config import Settings

@dataclass(frozen=True)
class PolicyPage:
    filename: str
    document_sha256: str
    page: int
    text: str
    extraction: str


def process_document(path: str | Path, settings: Settings | None = None) -> list[PolicyPage]:
    settings = settings or Settings.from_env()
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pages = []
    with pymupdf.open(path) as document:
        for number, page in enumerate(document, 1):
            native = page.get_text(sort=True).strip()
            bodies = []
            seen = set()
            for info in page.get_image_info(xrefs=True):
                xref = info['xref']
                # Ignore decorative icons; retain scanned bodies and raster tables.
                if not xref or xref in seen or info['width'] < 200 or info['height'] < 100:
                    continue
                seen.add(xref)
                args = [settings.tesseract_executable, 'stdin', 'stdout', '-l', settings.ocr_language, '--psm', '6']
                if settings.tessdata_dir:
                    args += ['--tessdata-dir', str(settings.tessdata_dir)]
                result = subprocess.run(args, input=document.extract_image(xref)['image'], capture_output=True, timeout=30, check=True)
                bodies.append(result.stdout.decode('utf-8').strip())
            # Native word ordering preserves borderless table rows; image OCR preserves
            # the raster table's row text. Never OCR the entire mixed page again.
            text = '\n\n'.join(part for part in [native, *bodies] if part)
            if not text:
                raise ValueError(f'No policy evidence extracted on page {number}')
            pages.append(PolicyPage(path.name, digest, number, text, 'mixed' if native and bodies else 'ocr' if bodies else 'native'))
    return pages
