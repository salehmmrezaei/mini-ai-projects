from services.document_loader import DocumentLoader
from services.document_preprocess import DocumentPreprocessor
from chunking.text_chunker import TextChunker

from schemas import ChunkSchema


class Orchestrator:

    def __init__(self):
        self.document_loader = DocumentLoader()
        self.document_preprocessor = DocumentPreprocessor()
        self.text_chunker = TextChunker()

    def run(self, file_path: str) -> list[ChunkSchema]:

        document = self.document_loader.load(file_path)

        processed_document = self.document_preprocessor.process(
            document
        )

        chunks = self.text_chunker.chunk_document(
            processed_document
        )

        return chunks