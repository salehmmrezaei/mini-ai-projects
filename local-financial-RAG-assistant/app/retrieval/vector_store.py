import chromadb

from schemas import EmbeddedChunkSchema
from config import (
    VECTOR_DB_PATH,
    COLLECTION_NAME,
    VECTOR_DB_BATCH_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION
)


class VectorStore:

    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embedding_model": EMBEDDING_MODEL}
        )
        metadata = self.collection.metadata or {}
        if metadata.get("embedding_model") != EMBEDDING_MODEL:
            raise ValueError("Incompatible embedding model.")

    def upsert(self, embedded_chunks: list[EmbeddedChunkSchema]) -> None:
        for item in embedded_chunks:
            if item.embedding_model != EMBEDDING_MODEL:
                raise ValueError("Incompatible embedding model.")

            if len(item.embedding) != EMBEDDING_DIMENSION:
                raise ValueError("Invalid embedding dimensions.")

        for start in range(0, len(embedded_chunks), VECTOR_DB_BATCH_SIZE):
            batch = embedded_chunks[start:start + VECTOR_DB_BATCH_SIZE]
            self.collection.upsert(
                ids=[item.chunk.chunk_id for item in batch],
                documents=[item.chunk.text for item in batch],
                embeddings=[item.embedding for item in batch],
                metadatas=[
                    {
                        "document_id": item.chunk.document_id,
                        "filename": item.chunk.filename,
                        "page_number": item.chunk.page_number,
                        "chunk_index": item.chunk.chunk_index,
                        "token_count": item.chunk.token_count,
                        "embedding_model": item.embedding_model
                    }
                    for item in batch
                ]
            )

    def count(self) -> int:
        return self.collection.count()

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(
            where={"document_id": document_id}
        )