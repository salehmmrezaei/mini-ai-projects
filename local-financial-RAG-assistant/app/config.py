from pathlib import Path

MAX_FILE_SIZE = 6_000_000
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_DIMENSION = 384
BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DB_PATH = BASE_DIR / "data" / "vector_db"
COLLECTION_NAME = "financial_documents"
VECTOR_DB_BATCH_SIZE = 100
TOP_K = 5
RRF_K = 60
RETRIEVAL_CANDIDATES = 20
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2" # Model optimized primarily for English
RERANKER_BATCH_SIZE = 16
RERANKER_CANDIDATES = 15
MAX_CONTEXT_CHARS = 8_000
LLM_MODEL = "qwen3:4b"
LLM_HOST = "http://localhost:11434"
LLM_TEMPERATURE = 0.0
LLM_CONTEXT_WINDOW = 8192
TIME_OUT = 300


DOCUMENTS_PATH = BASE_DIR / "data" / "documents"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}