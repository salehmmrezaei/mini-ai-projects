"""Run exact record queries and local keyword/semantic retrieval with provenance."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import pandas as pd

if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.config import DEFAULT_MODEL_DIR, DEFAULT_STORAGE_DIR, EMBEDDING_MODEL
from app.ingestion import DATE_COLUMNS, TABLE_COLUMNS, IngestedData, parse_date
from app.schemas import (
    RecordFilter, SearchHit, SearchScope, StructuredQuery, StructuredResult, TextChunk,
)


COLLECTION_NAME = "crm_chunks"
INDEX_FORMAT = 1
STOP_WORDS = frozenset("a an the is are was were do does can what which how of for to in and with please".split())


@dataclass
class TextIndex:
    """Hold the persistent collection, local embedder and matching evidence snapshot."""

    collection: Collection
    embedder: ONNXMiniLM_L6_V2
    chunks: dict[str, TextChunk]


def resolve_customer(data: IngestedData, reference: str) -> str:
    """Resolve an exact ID or recorded company name without fuzzy merging."""
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("A customer ID or company name is required")
    customers = data.tables["customers"]
    key = reference.strip().casefold()
    matches = customers[customers["customer_id"].str.casefold() == key]
    if matches.empty:
        alias_ids = {
            source.customer_id for source in data.sources.values()
            if source.customer_id and source.company_name and source.company_name.casefold() == key
        }
        matches = customers[(customers["company_name"].str.casefold() == key)
                            | customers["customer_id"].isin(alias_ids)]
    if matches.empty:
        raise ValueError("No matching customer in the dataset")
    if len(matches) > 1:
        choices = ", ".join(matches["customer_id"])
        raise ValueError(f"Ambiguous customer name; specify one of: {choices}")
    return matches.iloc[0]["customer_id"]


def filter_value(value: object, field: str) -> object:
    """Validate literal values against known numeric, date or string columns."""
    if value is None:
        return None
    if field in {"company_size", "customer_company_size"}:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{field}: expected a finite number")
        return value
    if field in set(DATE_COLUMNS.values()) | {"customer_created_at"}:
        if not isinstance(value, str):
            raise ValueError(f"{field}: expected an ISO date string")
        return parse_date(value, field)
    if not isinstance(value, str):
        raise ValueError(f"{field}: expected a string")
    return value


def apply_filter(table: pd.DataFrame, rule: RecordFilter) -> pd.Series:
    """Produce a comparison mask using explicit Pandas operations, never expressions."""
    series = table[rule.field]
    operator = rule.operator
    if operator == "is_missing":
        if rule.value is not None:
            raise ValueError("is_missing does not accept a value")
        return series.isna()
    if operator == "in":
        if not isinstance(rule.value, list) or not rule.value or any(v is None for v in rule.value):
            raise ValueError("in requires a nonempty list of nonmissing values")
        return series.isin([filter_value(value, rule.field) for value in rule.value])
    if isinstance(rule.value, list):
        raise ValueError(f"{operator} requires a scalar value")
    value = filter_value(rule.value, rule.field)
    if value is None:
        if operator not in {"eq", "ne"}:
            raise ValueError(f"{operator} requires a nonmissing value")
        return series.isna() if operator == "eq" else series.notna()
    if operator == "contains":
        if not isinstance(value, str):
            raise ValueError("contains requires a string field and value")
        return series.str.contains(value, case=False, regex=False, na=False)
    if operator in {"gt", "gte", "lt", "lte"} and not isinstance(value, (int, float, datetime)):
        raise ValueError("Ordered comparisons require a numeric or date field")
    comparisons = {
        "eq": series.eq, "ne": series.ne, "gt": series.gt,
        "gte": series.ge, "lt": series.lt, "lte": series.le,
    }
    try:
        return comparisons[operator](value).fillna(False) & series.notna()
    except TypeError as exc:
        raise ValueError(f"{rule.field}: incompatible comparison or timezone") from exc


def query_structured(data: IngestedData, query: StructuredQuery) -> StructuredResult:
    """Select or count all matches, optionally joining customers by their exact IDs."""
    query = StructuredQuery.model_validate(query)
    table = data.tables[query.table].copy()
    allowed = set(TABLE_COLUMNS[query.table]) | {"source_id"}
    if query.include_customer:
        if query.table not in {"tickets", "sales_notes"}:
            raise ValueError("Customer joins are supported only for tickets and sales_notes")
        customer_columns = TABLE_COLUMNS["customers"] + ["source_id"]
        customers = data.tables["customers"][customer_columns].rename(columns={
            column: f"customer_{column}" for column in customer_columns if column != "customer_id"
        })
        table = table.merge(customers, on="customer_id", how="left", validate="many_to_one")
        allowed.update(customers.columns)
    mask = pd.Series(True, index=table.index)
    for rule in query.filters:
        if rule.field not in allowed:
            raise ValueError(f"Unknown filter field: {rule.field}")
        mask &= apply_filter(table, rule)
    matches = table.loc[mask]
    if query.distinct is not None:
        if query.distinct not in allowed:
            raise ValueError(f"Unknown distinct field: {query.distinct}")
        matches = matches.dropna(subset=[query.distinct])
        output = matches[[query.distinct]].drop_duplicates()
    else:
        output = matches
    source_ids = list(matches["source_id"])
    if query.include_customer:
        source_ids.extend(matches["customer_source_id"].dropna())
    records = []
    if query.operation == "select":
        records = output.astype(object).where(output.notna(), None).to_dict(orient="records")
    return StructuredResult(
        records=records, total_count=len(output), source_ids=list(dict.fromkeys(source_ids)),
    )


def scoped_chunks(chunks: Sequence[TextChunk], scope: SearchScope | None) -> list[TextChunk]:
    """Apply the same explicit metadata scope to keyword and semantic candidates."""
    scope = SearchScope.model_validate(scope or {})
    return [chunk for chunk in chunks
            if (scope.customer_id is None or chunk.source.customer_id == scope.customer_id)
            and (not scope.kinds or chunk.source.kind in scope.kinds)
            and (not scope.source_ids or chunk.source.source_id in scope.source_ids)]


def customer_history(data: IngestedData, reference: str) -> list[TextChunk]:
    """Return all customer-linked chunks without a similarity or top-k cutoff."""
    customer_id = resolve_customer(data, reference)
    return scoped_chunks(data.chunks, SearchScope(customer_id=customer_id))


def query_tokens(query: str, top_k: int) -> set[str]:
    """Validate search inputs and extract meaningful words or hyphenated record IDs."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be blank")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return set(re.findall(r"\w+(?:-\w+)*", query.casefold().replace("_", " "))) - STOP_WORDS


def keyword_search(
    chunks: Sequence[TextChunk], query: str, top_k: int = 5, scope: SearchScope | None = None,
) -> list[SearchHit]:
    """Rank text/filename token overlap deterministically, excluding zero-match hits."""
    terms = query_tokens(query, top_k)
    if not terms:
        return []
    hits = []
    for chunk in scoped_chunks(chunks, scope):
        searchable = f"{chunk.text}\n{chunk.source.file_path}\n{chunk.source.archive_member or ''}"
        tokens = set(re.findall(r"\w+(?:-\w+)*", searchable.casefold().replace("_", " ")))
        overlap = len(terms & tokens)
        if overlap:
            hits.append(SearchHit(chunk=chunk, score=overlap / len(terms), method="keyword"))
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:top_k]


def index_fingerprint(chunks: Sequence[TextChunk]) -> str:
    """Hash normalized evidence, chunking, model identity and index format for reuse."""
    digest = hashlib.sha256()
    config = {"format": INDEX_FORMAT, "model": EMBEDDING_MODEL,
              "chroma": version("chromadb"), "metric": "cosine", "truncate": False}
    digest.update(json.dumps(config, sort_keys=True).encode())
    for chunk in sorted(chunks, key=lambda item: item.chunk_id):
        digest.update(json.dumps(chunk.model_dump(mode="json"), sort_keys=True).encode())
    return digest.hexdigest()


def local_embedder(model_dir: str | Path = DEFAULT_MODEL_DIR) -> ONNXMiniLM_L6_V2:
    """Initialize CPU embeddings in the project cache and disable silent truncation."""
    import onnxruntime
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    onnxruntime.disable_telemetry_events()
    embedder = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    embedder.DOWNLOAD_PATH = Path(model_dir).resolve()
    # One short input lets Chroma download/cache the model before accessing its tokenizer.
    embedder(["Initialize local embeddings."])
    embedder.tokenizer.no_truncation()
    return embedder


def open_index(
    data: IngestedData, storage_dir: str | Path = DEFAULT_STORAGE_DIR,
    *, rebuild: bool = False, model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> TextIndex:
    """Create or reuse a complete Chroma index; require explicit rebuilding if stale."""
    import chromadb
    from chromadb.config import Settings
    from chromadb.errors import NotFoundError

    chunks = {chunk.chunk_id: chunk for chunk in data.chunks}
    if not chunks or len(chunks) != len(data.chunks):
        raise ValueError("Index requires nonempty chunks with unique IDs")
    fingerprint = index_fingerprint(data.chunks)
    client = chromadb.PersistentClient(
        path=str(Path(storage_dir).resolve() / "chroma"),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
    except NotFoundError:
        collection = None
    if collection is not None and not rebuild:
        metadata = collection.metadata or {}
        if (metadata.get("fingerprint") != fingerprint or metadata.get("status") != "ready"
                or collection.count() != len(chunks)):
            raise ValueError("Index is stale or incomplete; call open_index(..., rebuild=True)")
        return TextIndex(collection, local_embedder(model_dir), chunks)
    embedder = local_embedder(model_dir)
    # Compute first so model/download errors do not destroy an existing working index.
    for chunk in data.chunks:
        if len(embedder.tokenizer.encode(chunk.text).ids) > embedder.max_tokens():
            raise ValueError(
                f"{chunk.chunk_id}: embedding token limit exceeded; "
                "re-ingest with a smaller max_chars and rebuild"
            )
    embeddings = embedder([chunk.text for chunk in data.chunks])
    if collection is not None:
        client.delete_collection(COLLECTION_NAME)
    metadata = {"fingerprint": fingerprint, "status": "building", "embedding_model": EMBEDDING_MODEL}
    collection = client.create_collection(
        COLLECTION_NAME, embedding_function=None, metadata=metadata,
        configuration={"hnsw": {"space": "cosine"}},
    )
    for start in range(0, len(data.chunks), 100):
        batch = data.chunks[start:start + 100]
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            documents=[chunk.text for chunk in batch], embeddings=embeddings[start:start + 100],
            metadatas=[{
                **chunk.source.model_dump(mode="json", exclude_none=True),
                "chunk_index": chunk.chunk_index, "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            } for chunk in batch],
        )
    collection.modify(metadata={**metadata, "status": "ready"})
    return TextIndex(collection, embedder, chunks)


def semantic_search(
    index: TextIndex, query: str, top_k: int = 5, scope: SearchScope | None = None,
) -> list[SearchHit]:
    """Search locally embedded evidence with the same metadata scope as keyword search."""
    terms = query_tokens(query, top_k)
    candidates = scoped_chunks(list(index.chunks.values()), scope)
    if not terms or not candidates:
        return []
    result = index.collection.query(
        query_embeddings=index.embedder([query]), ids=[chunk.chunk_id for chunk in candidates],
        n_results=min(top_k, len(candidates)), include=["distances"],
    )
    hits = [SearchHit(
        chunk=index.chunks[chunk_id], score=1 / (1 + max(0, distance)), method="semantic",
    ) for chunk_id, distance in zip(result["ids"][0], result["distances"][0])]
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.chunk_id))


def hybrid_search(
    index: TextIndex, query: str, top_k: int = 5, scope: SearchScope | None = None,
) -> list[SearchHit]:
    """Combine keyword and semantic ranks with reciprocal rank fusion and unique IDs."""
    query_tokens(query, top_k)
    candidate_count = max(20, top_k * 4)
    keyword = keyword_search(list(index.chunks.values()), query, candidate_count, scope)
    semantic = semantic_search(index, query, candidate_count, scope)
    scores = defaultdict(float)
    for hits in (keyword, semantic):
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk.chunk_id] += 1 / (60 + rank)
    ranked = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    distinct = []
    overflow = []
    source_ids = set()
    for chunk_id in ranked:
        source_id = index.chunks[chunk_id].source.source_id
        if source_id in source_ids:
            overflow.append(chunk_id)
        else:
            source_ids.add(source_id)
            distinct.append(chunk_id)
    ranked = (distinct + overflow)[:top_k]
    return [SearchHit(chunk=index.chunks[chunk_id], score=scores[chunk_id], method="hybrid")
            for chunk_id in ranked]
