from sentence_transformers import CrossEncoder

from schemas import (
    HybridRetrievedChunkSchema,
    RerankedChunkSchema
)

from config import (
    RERANKER_MODEL,
    RERANKER_BATCH_SIZE,
    TOP_K
)


class Reranker:

    def __init__(self):
        self.model = CrossEncoder(RERANKER_MODEL)

    def rerank(
        self,
        query: str,
        candidates: list[HybridRetrievedChunkSchema],
        top_k: int = TOP_K
    ) -> list[RerankedChunkSchema]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not candidates:
            return []

        pairs = [
            (query, item.chunk.text)
            for item in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=RERANKER_BATCH_SIZE,
            show_progress_bar=False
        )

        results = [
            RerankedChunkSchema(
                chunk=item.chunk,
                rrf_score=item.rrf_score,
                rerank_score=float(score),
                semantic_rank=item.semantic_rank,
                keyword_rank=item.keyword_rank
            )
            for item, score in zip(
                candidates, scores, strict=True
            )
        ]

        results.sort(
            key=lambda item: item.rerank_score,
            reverse=True
        )

        return results[:top_k]