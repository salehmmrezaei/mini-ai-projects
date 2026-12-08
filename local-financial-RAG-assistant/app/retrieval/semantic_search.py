from embeddings.embedding_generator import EmbeddingGenerator
from retrieval.vector_store import VectorStore
from schemas import RetrievedChunkSchema
from config import TOP_K


class SemanticSearch:

    def __init__(self, embedding_generator: EmbeddingGenerator, vector_store: VectorStore):
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store

    def search(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[RetrievedChunkSchema]:
        query_embedding = self.embedding_generator.embed_query(query)
        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters
        )