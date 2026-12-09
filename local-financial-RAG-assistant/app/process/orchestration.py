from services.document_loader import DocumentLoader
from services.document_preprocess import DocumentPreprocessor
from chunking.text_chunker import TextChunker
from embeddings.embedding_generator import EmbeddingGenerator
from retrieval.vector_store import VectorStore
from retrieval.semantic_search import SemanticSearch
from schemas import RetrievedChunkSchema, KeywordRetrievedChunkSchema, HybridRetrievedChunkSchema, RerankedChunkSchema
from config import TOP_K, RERANKER_CANDIDATES
from retrieval.keyword_search import KeywordSearch
from retrieval.hybrid_search import HybridSearch
from retrieval.reranker import Reranker
from generation.context_builder import ContextBuilder
from schemas import ContextSchema
from generation.llm_client import LLMClient
from generation.response_validator import ResponseValidator
from schemas import RAGResponseSchema
from pathlib import Path
from config import SUPPORTED_EXTENSIONS

class Orchestrator:

    def __init__(self):
        self.document_loader = DocumentLoader()
        self.document_preprocessor = DocumentPreprocessor()
        self.text_chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore()
        self.semantic_search = SemanticSearch(embedding_generator=self.embedding_generator, vector_store=self.vector_store)
        self.keyword_search = KeywordSearch(vector_store=self.vector_store)
        self.hybrid_search = HybridSearch(semantic_search=self.semantic_search, keyword_search=self.keyword_search)
        self.reranker = Reranker()
        self.context_builder = ContextBuilder()
        self.llm_client = LLMClient()
        self.response_validator = ResponseValidator()

    def retrieve(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[RetrievedChunkSchema]:
        return self.semantic_search.search(query=query, top_k=top_k, filters=filters)

    def retrieve_keyword(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[KeywordRetrievedChunkSchema]:
        return self.keyword_search.search(query=query, top_k=top_k, filters=filters)

    def retrieve_hybrid(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[HybridRetrievedChunkSchema]:
        return self.hybrid_search.search(query=query, top_k=top_k, filters=filters)
    
    def retrieve_reranked(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> list[RerankedChunkSchema]:
        candidates = self.retrieve_hybrid(query=query, top_k=max(RERANKER_CANDIDATES, top_k), filters=filters)
        return self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)

    def build_context(self, query: str, top_k: int = TOP_K, filters: dict | None = None) -> ContextSchema:
        candidates = self.retrieve_reranked(query=query, top_k=top_k, filters=filters)
        return self.context_builder.build(candidates)

    def ask(self,query: str, top_k: int = TOP_K, filters: dict | None = None) -> RAGResponseSchema:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        context = self.build_context(query=query, top_k=top_k, filters=filters)

        if not context.sources:
            return self.response_validator.insufficient_evidence(query)

        output = self.llm_client.generate(query=query, context=context)

        return self.response_validator.validate(query=query, output=output, context=context)

    def index_directory(self, directory_path: str) -> dict:
        directory = Path(directory_path).expanduser()
        if not directory.is_dir():
            raise ValueError(f"Invalid directory: {directory}")

        results = {"indexed": [], "failed": [], "total_chunks": 0}

        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                count = self.run(str(path))
                results["indexed"].append({"filename": path.name,"chunks": count})

                results["total_chunks"] += count

            except Exception as error:
                results["failed"].append({
                    "filename": path.name,
                    "error": str(error)
                })

        return results

    def run(self, file_path: str) -> int:
        document = self.document_loader.load(file_path)
        processed_document = self.document_preprocessor.process(document)
        chunks = self.text_chunker.chunk_document(processed_document)
        embedded_chunks = self.embedding_generator.embed_chunks(chunks)
        self.vector_store.upsert(embedded_chunks)
        return len(embedded_chunks)