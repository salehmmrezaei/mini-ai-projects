"""Semantic candidates and separately verified exact rule evidence, never executable text."""
import hashlib
from pathlib import Path
from app.analysis.rule_loader import load_rules
from app.config import Settings
from app.retrieval.document_processor import process_document
from app.retrieval.chunker import chunk_pages
from app.retrieval.embeddings import LocalEmbeddings
from app.retrieval.vector_store import PolicyVectorStore
from app.schemas import PolicyReference

class PolicyRetriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.embeddings = LocalEmbeddings(self.settings)
        self.store = PolicyVectorStore(self.settings.vector_store_dir, self.embeddings.identity)
        self.rules = load_rules(settings=self.settings)

    def index(self) -> int:
        self._check_source()
        return self.store.replace_document(chunk_pages(process_document(self.settings.policies_path, self.settings)), self.embeddings.encode)

    def _check_source(self) -> None:
        if hashlib.sha256(self.settings.policies_path.read_bytes()).hexdigest() != self.rules.policy_sha256:
            raise ValueError('Policy changed; reverify rules and rebuild the index')

    def search(self, question: str, limit: int | None = None) -> list[dict]:
        if not isinstance(question, str) or not question.strip(): raise ValueError('A nonempty question is required')
        self._check_source()
        result = self.store.search(self.embeddings.encode([question])[0], limit if limit is not None else self.settings.retrieval_top_k)
        if any(item['document_sha256'] != self.rules.policy_sha256 for item in result):
            raise ValueError('Stale policy index; rebuild before retrieval')
        return result  # Candidates only: similarity is not evidence that an answer exists.

    def exact_rule_evidence(self, rule_ids: list[str]) -> list[PolicyReference]:
        self._check_source()
        lookup = {rule.rule_id: rule for rule in self.rules.rules}
        if any(key not in lookup for key in rule_ids): raise ValueError('Unknown rule reference')
        sources = {source.source_id: source for key in rule_ids for source in lookup[key].sources}
        return [PolicyReference.model_validate(sources[key].model_dump()) for key in sorted(sources)]
