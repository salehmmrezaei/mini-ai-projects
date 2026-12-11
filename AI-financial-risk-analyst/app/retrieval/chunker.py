"""Section-aware chunks with bounded size, stable IDs and original page provenance."""
from dataclasses import dataclass, asdict
import hashlib
import re
from app.retrieval.document_processor import PolicyPage

@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    text: str
    filename: str
    document_sha256: str
    page: int
    section: str
    extraction: str

    def metadata(self) -> dict:
        return {key: value for key, value in asdict(self).items() if key not in {'text', 'chunk_id'}}


def chunk_pages(pages: list[PolicyPage], max_chars: int = 1800) -> list[PolicyChunk]:
    if max_chars < 200:
        raise ValueError('Chunk budget must be at least 200 characters')
    chunks = []
    for page in pages:
        starts = list(re.finditer(r'(?m)^[ \t]*(\d{1,2})\.[ \t]+[^\n]+', page.text))
        blocks = [('header', page.text[:starts[0].start()])] if starts else [('page', page.text)]
        for i, match in enumerate(starts):
            blocks.append((match.group(1), page.text[match.start():starts[i+1].start() if i+1 < len(starts) else len(page.text)]))
        for section, block in blocks:
            # Split at lines, keeping normal table rows together. Overlong individual
            # lines are split explicitly rather than silently exceeding context bounds.
            parts, current = [], ''
            for line in block.strip().splitlines():
                for offset in range(0, max(1, len(line)), max_chars):
                    segment = line[offset:offset+max_chars]
                    candidate = current + '\n' + segment if current else segment
                    if len(candidate) > max_chars:
                        if current.strip(): parts.append(current.strip())
                        current = segment
                    else:
                        current = candidate
            if current.strip(): parts.append(current.strip())
            for position, text in enumerate(parts):
                identity = f'{page.filename}:{page.document_sha256}:{page.page}:{section}:{position}:{text}'
                chunks.append(PolicyChunk(hashlib.sha256(identity.encode()).hexdigest(), text, page.filename,
                                          page.document_sha256, page.page, section, page.extraction))
    return chunks
