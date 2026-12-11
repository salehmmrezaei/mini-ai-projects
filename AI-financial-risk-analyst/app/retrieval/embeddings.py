"""Approved local bi-encoder; missing cached weights fail without downloads."""
import os
from app.config import Settings

class LocalEmbeddings:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        if self.settings.embedding_model_path and not self.settings.embedding_model_path.is_dir():
            raise FileNotFoundError('Configured local embedding snapshot is unavailable')
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(self.settings.embedding_model_path or self.settings.embedding_model),
                                         local_files_only=True, device='cpu')
        revision = getattr(self.model[0].auto_model.config, '_commit_hash', None)
        self.identity = self.settings.embedding_model + ':' + str(self.settings.embedding_model_path or 'cache') + ':' + str(revision)

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts: return []
        lengths = self.model.tokenizer(texts, truncation=False)['input_ids']
        if any(len(tokens) > self.model.max_seq_length for tokens in lengths):
            raise ValueError('Embedding text exceeds model token budget; use smaller chunks')
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
