# Local planning and orchestration

Phase 4 adds a runnable read-only pipeline:

`question -> Ollama JSON plan -> validation and target binding -> retrieval -> bounded context`

This intermediate result is `PreparedRequest`, available through `--prepare-only`.
Phase 5 now continues with [grounded answer generation](grounding.md). No email
sending or record updates are available.

## Runtime and model interface

`AppSettings()` reads the project `.env` and environment, with environment values
taking precedence. Paths resolve against the project directory. The supported
provider is Ollama; embeddings remain local and independent of that choice.
Only the existing MiniLM embedding model is supported at this stage.

The default planner is the installed `qwen3:4b`, with temperature 0, thinking
disabled, an 8192-token context window, 1200 output tokens and a 120-second HTTP
timeout. Settings validate positive limits and reserve 1024 tokens for future
instructions in addition to the evidence budget and output allowance.

`app.llm.chat()` calls `/api/chat` with the plan JSON schema and `stream=false`.
It rejects empty, malformed, incomplete or truncated responses. Connection,
timeout and HTTP errors produce actionable `LLMError` messages. There is no
automatic fallback provider or model download. Environment proxy settings are
disabled for the model request; the configured URL controls the destination.

`ModelUsage` records the model, actual reported input/output counts, measured
request latency and zero local API cost. Missing token counts remain unknown.
Electricity/hardware costs are not estimated. Usage includes both planner calls
when a correction is necessary. A failed request may have unknown usage.

## Routing and execution

The model emits only `QueryPlan`, with one of four task labels:

| Route | Controller behavior |
| --- | --- |
| `account_brief` | Resolve one customer; retrieve identity and all linked history |
| `question` | Execute exact queries and/or scoped text searches |
| `record_query` | Run filters, joins, selections or counts deterministically |
| `email_draft` | Select one recorded thread, retrieve its messages, identity, related knowledge and history |

Plans allow at most three structured queries and three text searches. Search
scopes are documents, the bound customer, or all accounts. Customer-scoped
requests narrow an `all` search to that customer, and controller-added customer-ID
filters prevent a scoped structured query from escaping that account. The
returned plan shows these effective queries and search scopes.

The planner sees schemas, categorical values, customer IDs/names and the user
question. It does not receive document bodies, email bodies or ticket descriptions.
Questions are limited to 4000 UTF-8 bytes to keep individual planning inputs bounded.
Both question and catalog strings are labeled untrusted. JSON/schema validation
and the fixed read-only operations enforce boundaries independently of prompts.
No generated Python, SQL, file path or arbitrary tool instruction is executed.

Customer references must occur in the question. Complete recorded names and IDs
are checked against the data; duplicate names require clarification, and recorded
name variations use explicit ID links. Leads remain unlinked. Account-scoped
requests support one customer at a time; multi-account comparisons need separate
requests or explicit structured filters. Plans can still be semantically wrong
despite valid structure, so effective filters and evidence are exposed for review.

Explicit thread IDs are validated against the source catalog. A thread determines
its customer ID; mismatched customer/thread requests require clarification. When
email drafting names only a customer, a single recorded thread can be selected;
multiple threads require the user to choose. The planner cannot invent or choose
an unspecified thread. Email content is used only as a read-only document-search
input, and is never fed back into a tool-planning loop.

Invalid schema or executable-plan constraints permit one correction, with a
maximum of two model calls. The correction contains validation errors rather
than retrieved bodies. Ambiguous targets return clarification immediately after
planning. Provider errors, stale indexes and ingestion failures are not retried
as planning errors. There is no recursive agent loop or hidden action execution.

## Context and provenance

`PreparedRequest` exposes the effective plan, customer/thread IDs, full structured
results, bounded context, quality warnings, planner attempts and model usage.
Structured counts retain their exact filters and full supporting source IDs,
even when individual rows do not fit into the context.

Context text is JSON with structured query summaries/selected rows and evidence
chunks. Each entry stores one source ID; full metadata and chunk IDs live in the
sidecar instead of being repeated in the model-input text. Summaries are retained first.
Complete chunks are added in priority order,
then rows that fit; chunks are deduplicated by chunk ID, never by body text.
Account history favors customer identity and newer recorded calendar dates.
Email threads stay together in their original message order. Draft preparation
prioritizes the selected thread, identity and related knowledge before extra history.

The budget uses UTF-8 byte length as a conservative upper bound for text tokens.
It deliberately underuses the context window instead of assuming four characters
per token. `token_upper_bound`, omitted chunk/row counts and warnings disclose the
result. Source metadata sidecars and full structured results are not part of this
model-input string. Generation builds a separately budgeted compact evidence map.
The controller raises an error if even the query summaries cannot fit.

Sources supporting structured counts remain in the source catalog even if their
full rows are omitted. Chunk sources are included only when their text is included.
These are intermediate evidence provenance references; final claim citations are
validated separately in Phase 5.
Warnings from ingestion describe known dataset quality, not generated uncertainty
analysis. The corpus remains a historical snapshot, not live CRM state.

## Validation

Run all unit tests with `python -m unittest discover -s tests -v`. Only model
transport and the planner boundary are stubbed for deterministic failure/correction
tests. Retrieval tests use real Chroma/MiniLM; all other operations use the data
and small independent fixtures. Unit tests never call Ollama.

Live integration can be checked with `python -m app.main "..." --json` while
Ollama is running. Check the task, effective filters, exact counts, bound IDs,
selected sources, omissions and actual token usage. Use `--prepare-only --json`
for the intermediate trace, or omit `--prepare-only` for validated final output.

Seven live requests were checked against the installed local `qwen3:4b`:

- Unresolved critical tickets: routed to exact queries; four distinct customers.
- Known account brief: bound `CUST-006` and reported context omissions.
- Alpha Trading brief: requested clarification between `CUST-001` and `CUST-036`.
- Critical support response question: retrieved the support SLA document.
- `THREAD-008` draft preparation: bound `CUST-013` and the selected thread.
- High-urgency leads: exact count of 18, without customer linking.
- VisionWorks draft preparation: requested a choice among its three threads.

All seven valid plans completed in one planner attempt in this check. These
examples cover the four routes; they do not establish correctness for all wording.
