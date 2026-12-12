"""Semantic candidates and separately verified exact rule evidence, never executable text."""
import hashlib
import re
import logging
import time
from rank_bm25 import BM25Plus

logger = logging.getLogger(__name__)
from pathlib import Path
from app.analysis.rule_loader import load_rules
from app.config import Settings
from app.retrieval.document_processor import process_document
from app.retrieval.chunker import chunk_pages
from app.retrieval.embeddings import LocalEmbeddings
from app.retrieval.vector_store import PolicyVectorStore, IndexNotInitializedError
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

    def search(self, question: str, limit: int | None = None, *, mode: str | None = None) -> list[dict]:
        if not isinstance(question, str) or not question.strip(): raise ValueError('A nonempty question is required')
        self._check_source()
        if not self.store.collection.metadata.get('index_ready', False) or not self.store.collection.count():
            raise IndexNotInitializedError('Policy index is uninitialized or incomplete; initialize it first')
        started = time.perf_counter()
        limit = limit if limit is not None else self.settings.retrieval_top_k
        if not 1 <= limit <= 20: raise ValueError('Retrieval limit must be 1..20')
        mode = mode or ('hybrid' if self.settings.enable_keyword_search else 'semantic')
        if mode not in {'semantic','keyword','hybrid'}: raise ValueError('Unknown retrieval mode')
        if self.settings.enable_reranker:
            raise ValueError('Reranking is not enabled by the evaluated MVP; no silent model substitution')
        corpus = self.store.documents()
        if any(item['document_sha256'] != self.rules.policy_sha256 for item in corpus):
            raise ValueError('Stale policy index; rebuild before retrieval')
        pool = min(20, max(limit, limit * 3))
        dense = self.store.search(self.embeddings.encode([question])[0], pool) if mode != 'keyword' else []
        lexical = keyword_search(question, corpus, pool) if mode != 'semantic' else []
        result = (rrf([dense, lexical], self.settings.rrf_constant) if mode == 'hybrid'
                  else dense if mode == 'semantic' else lexical)[:limit]
        logger.info('retrieval_completed',extra={'event':'retrieval_completed','mode':mode,
                    'candidates':len(result),'duration_seconds':time.perf_counter()-started})
        if any(item['document_sha256'] != self.rules.policy_sha256 for item in result):
            raise ValueError('Stale policy index; rebuild before retrieval')
        return result  # Candidates only: similarity is not evidence that an answer exists.

    def exact_rule_evidence(self, rule_ids: list[str]) -> list[PolicyReference]:
        return exact_rule_evidence(self.rules, rule_ids, self.settings.policies_path)


def exact_rule_evidence(rules, rule_ids: list[str], policy_path: str | Path) -> list[PolicyReference]:
    """Exact evidence requires neither embeddings nor an initialized vector index."""
    if hashlib.sha256(Path(policy_path).read_bytes()).hexdigest() != rules.policy_sha256:
        raise ValueError('Policy changed; reverify rules before retrieving evidence')
    lookup = {rule.rule_id: rule for rule in rules.rules}
    if any(key not in lookup for key in rule_ids):
        raise ValueError('Unknown rule reference')
    sources = {source.source_id: source for key in rule_ids for source in lookup[key].sources}
    return [PolicyReference.model_validate(sources[key].model_dump()) for key in sorted(sources)]


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+[0-9]*|[0-9]+(?:[.,][0-9]+)*",text.lower())


def keyword_search(question: str, corpus: list[dict], limit: int) -> list[dict]:
    """BM25Plus over the persistent corpus; discard its nonmatching delta baseline."""
    if not corpus: return []
    documents = [tokens(item['text']) for item in corpus]
    query = tokens(question)
    scores = BM25Plus(documents).get_scores(query)
    matches = [i for i,words in enumerate(documents) if set(words) & set(query)]
    matches.sort(key=lambda i:(-float(scores[i]),corpus[i]['chunk_id']))
    return [dict(corpus[i]) for i in matches[:limit]]


def rrf(rankings: list[list[dict]], constant: int = 60) -> list[dict]:
    """Fuse ranks, never combine incomparable dense distances and BM25 scores."""
    scores, items = {}, {}
    for ranking in rankings:
        seen=set()
        for rank,item in enumerate(ranking,1):
            key=item['chunk_id']
            if key in seen: continue
            seen.add(key)
            scores[key]=scores.get(key,0.0)+1/(constant+rank)
            items.setdefault(key,item)
    return [dict(items[key]) for key in sorted(items,key=lambda key:(-scores[key],key))]
