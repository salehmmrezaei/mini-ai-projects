from services.document_loader import DocumentLoader
from services.document_preprocess import DocumentPreprocessor
from chunking.text_chunker import TextChunker
from embeddings.embedding_generator import EmbeddingGenerator
from retrieval.vector_store import VectorStore


class Orchestrator:

    def __init__(self):
        self.document_loader = DocumentLoader()
        self.document_preprocessor = DocumentPreprocessor()
        self.text_chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore()

    def run(self, file_path: str) -> int:
        document = self.document_loader.load(file_path)
        processed_document = self.document_preprocessor.process(document)
        chunks = self.text_chunker.chunk_document(processed_document)
        embedded_chunks = self.embedding_generator.embed_chunks(chunks)
        self.vector_store.upsert(embedded_chunks)
        return len(embedded_chunks)