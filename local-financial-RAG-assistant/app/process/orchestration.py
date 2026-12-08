from services.document_loader import DocumentLoader
from services.document_preprocess import DocumentPreprocessor
from chunking.text_chunker import TextChunker
from embeddings.embedding_generator import EmbeddingGenerator
from retrieval.vector_store import VectorStore
from retrieval.semantic_search import SemanticSearch
from schemas import RetrievedChunkSchema, KeywordRetrievedChunkSchema
from config import TOP_K
from retrieval.keyword_search import KeywordSearch


class Orchestrator:

    def __init__(self):
        self.document_loader = DocumentLoader()
        self.document_preprocessor = DocumentPreprocessor()
        self.text_chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore()
        self.semantic_search = SemanticSearch(embedding_generator=self.embedding_generator, vector_store=self.vector_store)
        self.keyword_search = KeywordSearch(vector_store=self.vector_store)

    def retrieve(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[RetrievedChunkSchema]:
        return self.semantic_search.search(query=query, top_k=top_k, filters=filters)

    def retrieve_keyword(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[KeywordRetrievedChunkSchema]:
        return self.keyword_search.search(query=query, top_k=top_k, filters=filters)

    def run(self, file_path: str) -> int:
        document = self.document_loader.load(file_path)
        processed_document = self.document_preprocessor.process(document)
        chunks = self.text_chunker.chunk_document(processed_document)
        embedded_chunks = self.embedding_generator.embed_chunks(chunks)
        self.vector_store.upsert(embedded_chunks)
        return len(embedded_chunks)