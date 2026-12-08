import re
from rank_bm25 import BM25Plus
from retrieval.vector_store import VectorStore
from schemas import KeywordRetrievedChunkSchema
from config import TOP_K

class KeywordSearch:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.casefold())

    def search(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[KeywordRetrievedChunkSchema]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            raise ValueError("Invalid query.")

        chunks = self.vector_store.get_chunks(filters)

        if not chunks:
            return []

        corpus = [self.tokenize(chunk.text) for chunk in chunks]

        if not any(corpus):
            return []

        bm25 = BM25Plus(corpus)

        scores = bm25.get_scores(query_tokens)

        query_terms = set(query_tokens)

        results = [KeywordRetrievedChunkSchema(chunk=chunk, score=float(score))
            for chunk, tokens, score in zip(chunks, corpus, scores, strict=True)
            if query_terms.intersection(tokens)
        ]

        results.sort(
            key=lambda item: item.score,
            reverse=True
        )

        return results[:top_k]