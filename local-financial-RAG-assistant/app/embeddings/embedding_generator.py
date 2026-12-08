from sentence_transformers import SentenceTransformer

from schemas import ChunkSchema, EmbeddedChunkSchema
from config import EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE


class EmbeddingGenerator:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_chunks(self, chunks: list[ChunkSchema]) -> list[EmbeddedChunkSchema]:
        if not chunks:
            return []

        texts = [chunk.text for chunk in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return [
            EmbeddedChunkSchema(
                chunk=chunk,
                embedding=embedding.tolist(),
                embedding_model=EMBEDDING_MODEL
            )
            for chunk, embedding in zip(
                chunks, embeddings, strict=True
            )
        ]

    def embed_query(self, query: str) -> list[float]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        return embedding.tolist()