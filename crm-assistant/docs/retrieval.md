# Retrieval contract

Phase 3 implements `app/retrieval.py`; it does not interpret natural-language
tasks or generate answers. All returned text retains Phase 2 source metadata.

## Structured records

`query_structured(data, StructuredQuery(...))` supports the four ingested tables.
Queries use named columns and literal values, with no executable expressions,
SQL or arbitrary join instructions. Filters combine with AND; `in` allows
multiple alternatives for one field.

| Operator | Meaning |
| --- | --- |
| `eq`, `ne` | Exact equality/inequality; `None` checks missing/nonmissing values |
| `in` | Membership in a nonempty list of nonmissing, correctly typed values |
| `contains` | Case-insensitive literal substring, without regex interpretation |
| `gt`, `gte`, `lt`, `lte` | Numeric/date comparison |
| `is_missing` | Missing value check, with no value argument |

Dates must be ISO strings. Date equality compares the complete timestamp; use
explicit range bounds for a day or period. Numeric company-size fields require
finite numbers; other fields require strings. Unknown columns, invalid
operators, incompatible value types and unsupported joins fail explicitly.
Except for explicit missing checks, missing values do not match comparisons.

`include_customer=True` joins tickets or sales notes to customers by customer ID.
Joined fields have a `customer_` prefix, such as `customer_company_name` and
`customer_assigned_sales_rep`; the common `customer_id` remains unchanged.
Both primary and joined source IDs are returned. Leads cannot be joined this way.

`operation="count"` returns no records, an exact `total_count`, and the supporting
source IDs. Otherwise all matching records are returned; there is no top-k cap.
`distinct="customer_id"` returns unique nonmissing customer IDs, or counts them
when combined with `operation="count"`. Other allowed columns also support
distinct selection. Provenance includes every contributing matched record.

For example, Critical priority with status in Open/In Progress/Pending Customer
returns five tickets. Adding `distinct="customer_id"` returns four customers.
Literal status Open returns one critical ticket. There is no implicit mapping
of natural-language terms to statuses at this phase.

`resolve_customer(data, reference)` accepts an exact customer ID or recorded company
name, case-insensitively. Name variations are recognized only when an original
source explicitly links that name to a customer ID. Ambiguous names raise an error listing candidate IDs;
unknown names are not fuzzy-matched. `customer_history(data, reference)` returns
all linked chunks, without similarity ranking or a top-k limit. It does not
include global product/policy documents or infer links to leads.

## Text search

- `keyword_search(data.chunks, query, top_k=5, scope=None)` ranks token overlap
  across text and original filenames, with common question words omitted and
  underscores treated as word separators. Unmatched chunks are excluded. Distinct
  records with identical descriptions remain distinct evidence.
- `semantic_search(index, query, top_k=5, scope=None)` uses local MiniLM embeddings
  and cosine distance in Chroma. Scores use `1 / (1 + distance)` for ranking.
- `hybrid_search(index, query, top_k=5, scope=None)` sums reciprocal ranks
  `1 / (60 + rank)` from both candidate lists and deduplicates chunk IDs. Distinct
  source records are prioritized before additional chunks from the same source,
  increasing coverage of differing policies or proposals within a small budget.

All three accept `SearchScope(customer_id=..., kinds=(...), source_ids=(...))`.
Populated scope fields combine with AND; values within a tuple are alternatives.
A customer scope excludes global documents. Run a separate document-scoped
query when combining account history with product/policy evidence. Source-ID
scopes can select all messages of a thread by using IDs from the source catalog.
Scopes apply before ranking and top-k selection. Empty scopes search everything;
unknown customer/source IDs yield no scoped results.

Blank queries and invalid top-k values raise errors. Queries consisting only of
punctuation or omitted common words return no results. Scores are ranking aids,
not evidence confidence or a guarantee of relevance. Semantic search can return
nearby text even when the corpus does not answer a question; answer grounding
and insufficiency handling remain in later phases.

## Persistence and local model

`open_index(data, storage_dir=..., rebuild=False, model_dir=...)` uses project
`storage/` by default, with a separate configurable model cache. It stores one
Chroma collection under `storage/chroma/`, including full text and provenance.
Chroma and ONNX Runtime telemetry are disabled. MiniLM runs on CPU and has a 256-token input limit;
silent truncation is disabled. Re-ingest with a smaller `max_chars` and rebuild
if a chunk exceeds that limit; shorten oversized search queries.

The model archive is checksum-verified by Chroma. A small initialization input
loads the tokenizer before truncation is disabled. Model files must be downloaded
once; after caching, indexing and search need no network access. No generation
provider, Ollama server or cloud inference account is required.

Index metadata records the embedding model and a fingerprint of all normalized
chunks, their source metadata, Chroma version, metric and index format. The
fingerprint detects meaningful evidence/chunking changes rather than changes to
ZIP timestamps or other unused raw bytes. Matching complete indexes are reused;
stale or incomplete indexes raise an error requiring `rebuild=True`.

Rebuilding replaces only the application's named collection and removes obsolete
chunks. Embeddings are computed before replacing an existing collection, so a
model/download failure preserves it. A failure during writes leaves an incomplete
collection that must be rebuilt. This prototype assumes one process builds an
index at a time; it does not provide concurrent rebuild coordination.

## Validation

Run `python -m unittest discover -s tests -v` in the Python 3.12 environment.
Dataset tests require the supplied private data. Real semantic/persistence tests
use temporary Chroma collections and run after the local model is cached; they
explicitly skip if it is absent. Keyword tests run without model downloads.
No vector-store mocks or remote embedding providers are used.

The full supplied corpus was indexed successfully (373 chunks) and reopened
without rebuilding. Representative hybrid queries with document scope and
`top_k=5` returned the SLA policy first for "critical support response target",
the Argo service description first for "scanned PDF document extraction", and
the CRM proposal first for "CRM deployment project timeline". The broader query
"how long CRM implementation takes" returned the implementation FAQ first and
the CRM proposal within its first three results. These are retrieval checks,
not an evaluation of generated answers or a guarantee of general recall.
