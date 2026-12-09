import json

from schemas import (
    RerankedChunkSchema,
    SourceSchema,
    ContextSchema
)

from config import MAX_CONTEXT_CHARS


class ContextBuilder:

    def __init__(
        self,
        max_context_chars: int = MAX_CONTEXT_CHARS
    ):
        if max_context_chars < 2:
            raise ValueError("Invalid context budget.")

        self.max_context_chars = max_context_chars

    def _format_context(
        self, sources: list[SourceSchema]
    ) -> str:

        return json.dumps(
            [source.model_dump() for source in sources],
            ensure_ascii=False
        )

    def build(
        self,
        candidates: list[RerankedChunkSchema]
    ) -> ContextSchema:

        sources = []
        seen_ids = set()

        for candidate in candidates:
            chunk = candidate.chunk

            if chunk.chunk_id in seen_ids:
                continue

            source = SourceSchema(
                source_id=f"S{len(sources) + 1}",
                chunk_id=chunk.chunk_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                text=chunk.text
            )

            proposed_context = self._format_context(
                sources + [source]
            )

            if len(proposed_context) > self.max_context_chars:
                continue

            sources.append(source)
            seen_ids.add(chunk.chunk_id)

        return ContextSchema(
            context=self._format_context(sources),
            sources=sources
        )