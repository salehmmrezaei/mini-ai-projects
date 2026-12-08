from retrieval.semantic_search import SemanticSearch
from retrieval.keyword_search import KeywordSearch
from schemas import ChunkSchema, HybridRetrievedChunkSchema
from config import RRF_K, RETRIEVAL_CANDIDATES, TOP_K


class HybridSearch:
    def __init__(self, semantic_search: SemanticSearch, keyword_search: KeywordSearch):
        self.semantic_search = semantic_search
        self.keyword_search = keyword_search

    def search(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[HybridRetrievedChunkSchema]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        candidate_k = max(RETRIEVAL_CANDIDATES, top_k)

        semantic_results = self.semantic_search.search(query=query, top_k=candidate_k,filters=filters)

        keyword_results = (self.keyword_search.search(query=query, top_k=candidate_k, filters=filters) if self.keyword_search.tokenize(query) else [])

        chunks = {}
        semantic_ranks = {}
        keyword_ranks = {}

        # Collect semantic results
        for rank, result in enumerate(semantic_results, start=1):
            chunk_id = result.chunk_id
            semantic_ranks[chunk_id] = rank
            chunks[chunk_id] = ChunkSchema(
                chunk_id=chunk_id,
                document_id=result.document_id,
                filename=result.filename,
                page_number=result.page_number,
                chunk_index=result.metadata["chunk_index"],
                token_count=result.metadata["token_count"],
                text=result.text,
                metadata=result.metadata
            )

        # Collect keyword results
        for rank, result in enumerate(keyword_results, start=1):
            chunk_id = result.chunk.chunk_id
            keyword_ranks[chunk_id] = rank
            chunks[chunk_id] = result.chunk

        # Calculate RRF scores
        results = []

        for chunk_id, chunk in chunks.items():
            semantic_rank = semantic_ranks.get(chunk_id)
            keyword_rank = keyword_ranks.get(chunk_id)

            score = 0.0

            if semantic_rank is not None:
                score += 1 / (RRF_K + semantic_rank)

            if keyword_rank is not None:
                score += 1 / (RRF_K + keyword_rank)

            results.append(
                HybridRetrievedChunkSchema(
                    chunk=chunk,
                    rrf_score=score,
                    semantic_rank=semantic_rank,
                    keyword_rank=keyword_rank
                )
            )

        results.sort(
            key=lambda item: (
                -item.rrf_score,
                item.chunk.chunk_id
            )
        )

        return results[:top_k]