from transformers import AutoTokenizer

from schemas import DocumentSchema, ChunkSchema
from config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL


class TextChunker:

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP
    ):
        if not 0 <= overlap < chunk_size:
            raise ValueError("Invalid chunk size or overlap.")

        self.chunk_size = chunk_size
        self.overlap = overlap

        self.tokenizer = AutoTokenizer.from_pretrained(
            EMBEDDING_MODEL,
            use_fast=True
        )

    def chunk_text(self, text: str) -> list[str]:
        if not text.strip():
            return []

        offsets = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False
        )["offset_mapping"]

        chunks = []
        step = self.chunk_size - self.overlap

        for start in range(0, len(offsets), step):
            end = min(start + self.chunk_size, len(offsets))

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            chunk = text[char_start:char_end]

            if chunk.strip():
                chunks.append(chunk)

            if end == len(offsets):
                break

        return chunks

    def chunk_document(
        self,
        document: DocumentSchema
    ) -> list[ChunkSchema]:

        chunks = []

        for page in document.pages:
            page_chunks = self.chunk_text(page.text)

            for index, text in enumerate(page_chunks):

                token_count = len(
                    self.tokenizer.encode(
                        text,
                        add_special_tokens=False
                    )
                )

                chunks.append(
                    ChunkSchema(
                        chunk_id=(
                            f"{document.document_id}"
                            f"_p{page.page_number}_c{index}"
                        ),
                        document_id=document.document_id,
                        filename=document.filename,
                        page_number=page.page_number,
                        chunk_index=index,
                        text=text,
                        token_count=token_count,
                        metadata=document.metadata.copy()
                    )
                )

        return chunks