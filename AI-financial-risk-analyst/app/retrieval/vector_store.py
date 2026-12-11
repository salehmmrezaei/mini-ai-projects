"""Persistent Chroma policy storage, with explicit vectors and idempotent replacement."""
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.retrieval.chunker import PolicyChunk

class PolicyVectorStore:
    def __init__(self, path: str | Path, embedding_identity: str):
        self.client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection('policy_chunks', embedding_function=None,
                                                               metadata={'embedding_identity': embedding_identity, 'hnsw:space': 'cosine'})
        if self.collection.metadata.get('embedding_identity') != embedding_identity:
            raise ValueError('Embedding model metadata differs; use a new index directory')

    def replace_document(self, chunks: list[PolicyChunk], embed) -> int:
        if not chunks or len({chunk.filename for chunk in chunks}) != 1:
            raise ValueError('Index exactly one nonempty document at a time')
        existing = self.collection.get(where={'filename': chunks[0].filename})
        wanted = {chunk.chunk_id for chunk in chunks}
        known = set(existing['ids'])
        fresh = [chunk for chunk in chunks if chunk.chunk_id not in known]
        if fresh:
            vectors = embed([chunk.text for chunk in fresh])
            self.collection.upsert(ids=[c.chunk_id for c in fresh], documents=[c.text for c in fresh],
                                   metadatas=[c.metadata() for c in fresh], embeddings=vectors)
        stale = sorted(known - wanted)
        if stale: self.collection.delete(ids=stale)
        return len(fresh)

    def search(self, vector: list[float], limit: int) -> list[dict]:
        if not 1 <= limit <= 20: raise ValueError('Retrieval limit must be 1..20')
        count = self.collection.count()
        if not count: return []
        result = self.collection.query(query_embeddings=[vector], n_results=min(limit, count),
                                       include=['documents', 'metadatas', 'distances'])
        return [{'chunk_id': key, 'text': text, **metadata, 'distance': distance}
                for key, text, metadata, distance in zip(result['ids'][0], result['documents'][0], result['metadatas'][0], result['distances'][0])]
