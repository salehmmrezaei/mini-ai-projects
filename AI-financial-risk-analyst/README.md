# Local Financial Risk Analyst

A local Python application for the fictional NovaFin assessment dataset. Financial
calculations and review decisions are deterministic; local models interpret
requests and explain cited evidence. These training policies are not a real compliance
framework.

## Current scope: Phases 1–6

Implemented:

- The approved Python package boundaries, project dependencies and ignore rules.
- Centralized, validated configuration in `app/config.py`.
- Strict Pydantic v2 contracts in `app/schemas.py` for input rows, requests, filters,
  multi-task plans, policy references, rule definitions, quality reports and responses.
- CSV loading, audited normalization, row and relationship validation, safe joins,
  exact EUR conversion and data quality reporting in `app/data_processing/`.
- Unit and data-pipeline tests against the actual clean and dirty fixtures, plus
  independent verification of every clean transaction conversion and financial totals.
- Deterministic financial queries, reviewed YAML compliance rules, and a generic
  transaction/grouped rule evaluator with references and multiple rule matches.

The local router, orchestrator, grounded response builder and JSON CLI are implemented.
Phase 6 combines measured context, controlled local generation and claim/citation
validation. Phase 7 remains outside the current scope.

## Setup and tests

Run these commands from `AI-financial-risk-analyst/` using Python 3.13. Tesseract with
English language data and the native Ollama runtime are separate
system prerequisites, not Python packages.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

For schema/configuration development alone, the necessary packages are Pydantic v2
and pytest. `requirements.txt` contains the complete selected stack for later phases;
no alternate vector store, PDF library, hosted model provider or agent framework is
used. Direct dependency versions are pinned; transitive dependencies are not fully
locked. Model weights are not installed by pip.

The original Python 3.15.2 environment is preserved as `.venv-py315/`. Its core tests
passed, but installing the full selected stack failed because no compatible
`onnxruntime` distribution was available for that interpreter. The project environment
uses the already installed Python 3.13 interpreter instead; no selected technology or
model was substituted. On this machine that interpreter is at
`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`.

Optional one-time model downloads, when internet use is authorized:

```sh
ollama pull qwen3:4b
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")'
```

The optional reranker is `cross-encoder/ms-marco-MiniLM-L6-v2`; it can be downloaded
with `sentence_transformers.CrossEncoder` separately if that feature is approved.
Runtime embedding loading must use `local_files_only=True`. Missing weights must
produce an explicit failure, rather than a runtime download or a model substitution.

Start the local Ollama server before future inference tests with `ollama serve`.
On this machine, the executable on PATH is an older 0.5.12 client; the installed
application includes 0.40.19 at:

```sh
/Applications/Ollama.app/Contents/Resources/ollama serve
```

Use the current application binary for readiness checks. The Python `ollama` package
and the native server have independent versions.

## Configuration

Use `Settings.from_env()` to read `FINRISK_*` environment variables. `.env` files are
not loaded automatically and imports do not start services or create output folders.
Unknown prefixed keys fail validation to expose configuration typos.

```sh
cp .env.example .env
set -a
. ./.env
set +a
python -c 'from app.config import Settings; print(Settings.from_env().model_dump_json(indent=2))'
```

`.env.example` lists paths, model IDs, inference settings, retrieval settings and OCR
settings. All relative paths resolve against the project root, independently of the
current working directory. `FINRISK_PROJECT_ROOT` can override that root. Original
inputs remain under `data/`; dirty fixtures remain under `data/edge_cases/`. No input
files are moved or copied into `data/raw/` during setup.

| Setting | Default |
| --- | --- |
| Router model | `qwen3:4b` |
| Generator model, independently configurable | `qwen3:4b` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Optional reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Ollama host | `http://127.0.0.1:11434`, loopback URLs only |
| Router / generator timeout | 30 / 60 seconds |
| Maximum retries | 1, with a configuration ceiling of 2 |
| Temperature / thinking | 0 / disabled |
| Generator context / maximum output / input budget | 2048 / 512 / 1536 tokens |
| Result limit / absolute result ceiling | 100 / 1000 rows |
| Retrieval top-k | 4 |
| Keyword search / reranker | Disabled until implemented |
| Runtime embedding downloads | Forbidden |

Input budget plus output allowance must fit the configured context window. Local
snapshot paths can be supplied for embeddings and reranking. Changing model selections
still requires the approval described in `AGENTS.md`; configurability is not permission
to substitute them. The future LLM client must verify support for `think=false` and
enforce these timeouts, retry limits and schema-constrained output.

## Contracts and decisions

- All contracts reject unknown fields and implicit scalar coercion. Transaction IDs
  are opaque strings, so fixture IDs such as `X0013` are valid identifiers.
- Monetary values accept plain decimal strings or `Decimal`, never binary floats,
  thousands separators, non-finite numbers or scientific-notation strings. Source
  amounts are positive with at most two meaningful fractional digits; FX rates are
  positive and may have greater precision. Monetary JSON values are strings.
- Conversion multiplies original-string Decimals and quantizes each transaction with
  `MONEY_QUANTUM=0.01` and `ROUND_HALF_UP`, as policy section 1 requires. A fresh Decimal
  context has sufficient precision for the exact product and is independent of ambient
  precision/rounding. No integer-minor-unit representation has been introduced in the app.
- Dates use ISO calendar dates. Transaction timestamps use local Europe/Rome datetimes
  without offsets. Date ranges and FX intervals are inclusive and ordered. A valid
  December timestamp is structurally valid, but the supplied November FX table cannot
  cover it. Preprocessing checks FX coverage; the risk engine checks policy eligibility.
- Raw row contracts do not normalize text. Preprocessing records safe case/whitespace
  normalization, counts identical duplicates once, quarantines conflicting duplicates
  and affected joins, and retains rejected-row reasons. Missing values are never filled
  by inference. Descriptions and policy quotations remain untrusted text.
- Filter values are strings (including money and dates); membership uses lists and
  `between` uses two ordered inclusive bounds. Columns, operators and operations are
  allowlisted. Filters are combined with AND; arbitrary expressions are unsupported.
- Financial tasks support `sum`, `mean`, `count`, `min`, `max` and `list`, with validated
  target types, grouping, sorting, date periods and limits. Original-currency monetary
  aggregation requires a single-currency filter or grouping by currency. Converted
  `amount_eur` is the default choice for cross-currency totals in later routing.
- Router plans discriminate `execute`, `clarification` and `unsupported`. Execution
  contains up to eight discriminated financial, risk, policy or data-quality tasks.
  IDs are unique and dependencies refer to earlier tasks, making execution order
  explicit without a separate workflow framework. Data-quality tasks expose the
  initialization report through the approved orchestrator for questions such as Q13.
- Risk result contracts preserve rule matches and contributing transaction IDs. HIGH
  priority needs two distinct rules; MEDIUM needs one. Grouped rule definitions support
  counts and EUR sums. These schemas do not decide whether a policy condition matches.
  Risk filters select displayed matches after grouped rules see the full eligible
  customer/day context.
- Response states distinguish `success`, `partial`, `clarification`, `unsupported`,
  `invalid_input`, `insufficient_evidence` and `execution_error`. Available deterministic
  results can survive a generation failure in an explicit partial response.
- References require the PDF basename, page, section, policy ID and quotation, with a
  version when available.
  Structural validity does not prove that a citation exists or supports a claim.
  Source lookup, factual support and computed-result consistency belong to later phases.

Example supported **plan contract**, not an executable query CLI yet:

```json
{
  "kind": "execute",
  "tasks": [{
    "kind": "financial",
    "task_id": "outgoing_total",
    "operation": "sum",
    "column": "amount_eur",
    "filters": [
      {"column": "status", "operator": "eq", "value": "COMPLETED"},
      {"column": "direction", "operator": "eq", "value": "OUT"}
    ]
  }]
}
```

Validate plans with `PLAN_ADAPTER.validate_python(...)` or `validate_json(...)`; obtain
the future Ollama output schema with `PLAN_ADAPTER.json_schema()`. All union members
require their discriminator in JSON. No generated Python, SQL, shell or expressions
are executed.

## Run the Phase 2 financial data pipeline

This is a Python API; the natural-language CLI is a later phase.

```python
from app.data_processing.loader import load_financial_data
from app.data_processing.preprocessor import preprocess_financial_data

result = preprocess_financial_data(load_financial_data())
print(result.status)  # ready, partial, or invalid_input
print(len(result.analytical_data))
for report in result.quality_reports:
    print(report.model_dump_json(indent=2))
```

For the dirty transaction fixture, keep the production customer and FX tables:

```python
from app.config import Settings

raw = load_financial_data(transactions_path=Settings().dirty_transactions_path)
result = preprocess_financial_data(raw)
```

The loader uses Pandas with string values and NA inference disabled. It first checks
CSV quoting, headers and record widths so malformed records cannot be silently
skipped, shifted into an index or padded with missing values. File-level failures
raise `DataLoadError` with a code, source and physical row number when available;
they reject the file atomically. UTF-8 BOMs, quoted commas and multiline descriptions
are supported. Source row numbers identify the physical starting line of each record.

Structured fields have surrounding whitespace trimmed; ASCII categorical fields are
uppercased. Non-ASCII lookalikes are rejected rather than translated into valid codes.
Identifiers retain their case. Descriptions, including their whitespace
and embedded line endings, remain unchanged. Every changed field has a `normalized`
quality issue; decimal separators and undocumented number formats are never guessed.

Duplicate comparison uses the full row after recorded normalization. Identical copies
count once. Any remaining difference under the same transaction/customer identity
quarantines all copies, including an otherwise valid-looking record. Customer accounts
assigned to multiple customer IDs quarantine all associated profiles; their dependent
transactions cannot join. Comparisons include invalid source rows, preventing validation
from hiding a conflicting record. A transaction predating onboarding is quarantined.

FX records are identified by currency and effective interval. Multiple nonoverlapping
intervals for a currency are supported. Inclusive overlapping intervals quarantine the
competing rate rows; rates are never sliced or selected arbitrarily. Each transaction
must match exactly one remaining rate by currency and local date before a many-to-one
FX merge. Customer merges also enforce many-to-one cardinality and account agreement.
The final `AnalyticalTransaction` schema rechecks dates, account agreement, monetary
types and transaction uniqueness. Unexpected post-join corruption raises
`DataValidationError` instead of returning an analytical dataset.

`ProcessedFinancialData` contains accepted transactions, customer/FX tables, the joined
`analytical_data`, three Pydantic quality reports, and raw-string `quarantined` and
`duplicates` DataFrames keyed by table name. Original input DataFrames and files are
unchanged. Outputs remain in memory; no processed records are saved automatically.
Reports give source, row, record ID, field, code and reason without copying entire raw
records into logs. Standard logging events contain counts, status and duration only.

Quality counts are disjoint: accepted + quarantined + redundant identical duplicates
equals rows read. Conflicting copies count as quarantined, not redundant duplicates.
Quarantine takes priority if an identical duplicate also belongs to an ambiguous account
or FX group; its duplicate-detection issue remains visible. `ready` allows recorded
normalizations and redundant copies; `partial` indicates retained data with quarantined
input rows or missing reference data. No usable transactions produces `invalid_input`.

All four transaction statuses and positive direction magnitudes are retained. Completed
totals require an explicit `COMPLETED` filter; failed/pending/reversed records are not
deleted, negated or mixed into completed totals. A positive source amount can round to
EUR 0.00 at a very small positive rate; that correctly rounded value is retained.

Observed fixture results:

| Inputs | Analytical rows | Transaction quarantine / redundant copies | Status |
| --- | ---: | ---: | --- |
| Main tables | 615 | 0 / 0 | ready |
| Dirty transactions, main customers/FX | 4 | 12 / 1 | partial |
| Main transactions, dirty customers, main FX | 13 | 602 / 0 | partial |

The dirty customer table itself has one accepted profile (C006) and six quarantined
rows. Its account conflict includes the identical C001 copy, so zero rows end up in the
redundant-copy bucket. The dirty customer fixture is intentionally incomplete; the 602
transaction rejections include both quarantined profiles and absent customer IDs.

Tests verify all 615 converted amounts and every status/direction total using an
independent oracle built from stdlib CSV, rational arithmetic and integer half-up cents.
It does not reuse the app's Decimal conversion or loading code. Completed outgoing is
**EUR 659,984.27** and completed incoming is **EUR 618,815.26**, with 278 records each.
These are verification results, not hardcoded application answers.

## Run Phase 3 analysis and review

```python
from app.analysis.financial_analyzer import analyze_financial
from app.analysis.rule_loader import load_rules
from app.analysis.risk_engine import evaluate_risk
from app.data_processing.loader import load_financial_data
from app.data_processing.preprocessor import preprocess_financial_data

data = preprocess_financial_data(load_financial_data())
total = analyze_financial(data, {
    "kind": "financial", "task_id": "outgoing", "operation": "sum",
    "column": "amount_eur",
    "filters": [{"column": "direction", "operator": "eq", "value": "OUT"}],
})
print(total.model_dump_json(indent=2))
rules = load_rules()
review = evaluate_risk(data, {"kind": "risk", "task_id": "review"}, rules)
print(review.model_dump_json(indent=2))
```

Both APIs accept task models or dictionaries and revalidate them, including mutated
model instances. They require a `ProcessedFinancialData` result, recheck its analytical
rows, and leave the input unchanged. Invalid/empty source data raises `AnalysisError`
or `DataValidationError`; partial source data remains explicitly marked in result
context with a warning. Context also records period, source files, observed statuses,
input currencies and the reporting currency when applicable.

Financial behavior:

- Predicates are combined with AND using Pandas masks. The nine supported operators
  are `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in` and inclusive `between`.
  Money operands are decimal strings; dates and timestamps use the schema's ISO forms.
- Unspecified status means `COMPLETED`. An explicit status predicate is honored for
  financial analysis, including failed, pending and reversed records.
- `sum` and `mean` require a single direction predicate or grouping by direction, so
  an ambiguous monetary request cannot silently mix IN and OUT. Raw `amount` also
  requires a single currency or grouping by currency. Use `amount_eur` across currencies.
- `count` counts transactions (or nonmissing target values), not distinct customers.
  Group by customer to get per-customer counts; no distinct-count operation exists yet.
- Grouping and sorting use validated columns, with `value` naming an aggregate result.
  Descending `value` plus `limit` ranks groups; descending `amount_eur` plus `limit`
  ranks listed transactions. Ties use ascending group keys or transaction IDs.
- Aggregation runs over all matching rows before result limits. Result totals and
  `truncated` make omitted rows explicit. Limits default to configuration and cannot
  exceed the configured ceiling. Projection and sort columns remain allowlisted.
- Monetary sums use sufficient Decimal precision, independently of ambient context.
  Monetary means are arithmetic means rounded half-up to cents (a documented output
  convention). Pandas/NumPy floating-point means are not used. Extrema preserve Decimal
  or date/time types. Empty selections have sum/count zero, mean/extrema null, and no
  grouped rows. This differs from having no usable source data, which is an error.
- Dependencies must be resolved by the future orchestrator before invoking a component.
  Arbitrary expressions, SQL, distinct counts, percentile calculations and a dedicated
  net-flow operation are unsupported. Incoming/outgoing results remain separate.

Verified policy configuration (`rules/compliance_rules.yaml`):

| Rule | Completed transaction condition | Reference |
| --- | --- | --- |
| R01 | Any direction, EUR amount >= 10,000.00 | p.1 §2 |
| R02 | OUT, HIGH customer risk, EUR amount >= 5,000.00 | p.1 §2 |
| R03 | OUT WIRE, BR or SG counterparty, EUR amount >= 3,000.00 | p.1 §2; p.2 §4 |
| R04 | Same customer/local date, at least 3 IN CASH deposits totaling >= EUR 10,000.00 | p.2 §5 |
| R05 | OUT, KYC PENDING or EXPIRED, any amount | p.3 §7 |
| R06 | OUT, account RESTRICTED, any amount/channel/currency/risk level | p.3 §8 |

Policy scope is November 1–30, 2026, Europe/Rome calendar dates. Thresholds use the
already rounded EUR amount. YAML contains conditions, grouped count/sum predicates,
review actions and exact source metadata/quotations, plus scope, aggregation,
escalation and reporting conventions from §§1, 6, 9–12. All four PDF pages were reviewed
visually and with native text or local image OCR; all 13 quotations were separately
matched to their source page after whitespace normalization.

The loader uses `yaml.safe_load`, strict schemas and semantic checks. It rejects
duplicate keys, aliases/anchors, executable tags, incomplete rule sets, conflicting
source IDs, invalid page/section combinations, unsupported operations and incorrect
group windows. A SHA-256 digest binds the reviewed rules to the original PDF; a changed
PDF requires re-verification. The digest does not certify edits to the YAML conditions:
condition/quotation truth requires policy review and independent tests. Programmatic
rule objects are trusted reviewed configuration, never LLM-generated rules.

The engine evaluates conjunctions and grouped count/EUR-sum predicates without special
threshold logic per rule ID. It evaluates all six rules over the full eligible data,
then applies requested display filters, period and rule selection. Selecting R03
retains other matches on the same transaction. R04 keeps every contributing ID even
when only one transaction is displayed. Duplicate records cannot inflate groups.
Requests beyond verified policy dates are rejected; extra source dates are excluded
with an explicit warning. Missing facts fail validation and are never treated as safe.

Findings retain customer/transaction IDs, distinct matches, computed facts and policy
references. Two or more rules give HIGH priority, one gives MEDIUM. No flag is not a
safety guarantee, and flags neither prove fraud nor block accounts. HIGH findings sort
first, then transaction ID; limits apply after evaluation and preserve total counts.

Independent source-data checks use stdlib CSV, rational arithmetic and integer cents,
without the production loader/converter/evaluator. The supplied data yields 57 unique
flagged transactions: R01=1, R02=2, R03=3, R04=3, R05=38, R06=10. All are MEDIUM; synthetic
tests cover overlapping rules and HIGH priority. R04's C006 group on November 27 has
T00608/T00609/T00610 totaling EUR 10,500.00. T00611 triggers R03 for its BR outgoing WIRE.

## Architecture and remaining work

The approved design is in `AGENTS.md` and `assets/financial_risk_architecture.png`.
After initialization, validated plans drive deterministic analysis/rules and
local policy retrieval. Hybrid requests evaluate verified rules first and then obtain
their policy evidence. The response builder preserves computed values while
checking generated claim selections. No executable rules are derived from retrieved text.

Tests cover local routing, deterministic execution, grounded response construction
and claim/citation support validation.
Policy indexing and retrieval remain available independently of generation.
BM25Plus/RRF follow the semantic baseline, and reranking remains optional.

## Phase 1 readiness verification

Checked locally on December 11, 2026:

- The selected dependency set installed into the Python 3.13 project environment;
  `python -m pip check` reported no broken requirements. ChromaDB 1.5.9 imports with
  Pydantic 2.14.4, resolving the incompatible neighboring environment found in the audit.
- The exact MiniLM embedding model loaded from the local cache with offline mode and
  `local_files_only=True`, and produced 384-dimensional vectors for synthetic strings.
- A temporary persistent Chroma collection accepted those vectors and returned the
  expected nearest ID. No supplied financial records or policy documents were indexed.
- An existing Ollama 0.40.19 server served `qwen3:4b` with the actual plan JSON schema,
  temperature 0 and thinking disabled. The synthetic readiness response validated as an
  unsupported plan. The pre-existing server was left running; no server was started by
  this check. This verifies runtime/schema support, not an implemented routing workflow.
- Source hashes confirm that every supplied input, `AGENTS.md` and the architecture
  image retain their audited contents.


## Phase 4 policy ingestion and retrieval

```python
from app.retrieval.policy_retriever import PolicyRetriever

retriever = PolicyRetriever()
added = retriever.index()  # First run embeds new chunks; an identical repeat returns 0.
candidates = retriever.search("Which outgoing transactions require KYC review?")
exact = retriever.exact_rule_evidence(["R03", "R05"])
```

The five retrieval modules separate extraction, chunking, local embeddings, persistent
Chroma storage and evidence lookup. `document_processor` reads native text in spatial
order and runs Tesseract on substantial embedded raster images. For the supplied
mixed page, only its raster body is OCRed; native header/footer text appears once.
Raster OCR has a 30-second timeout and propagates failures. Borderless native tables
and scanned tables are retained as row text, not reconstructed spreadsheets/cell boxes.

Chunks follow numbered sections, never cross pages, and retain filename, source PDF
hash, page, section and native/OCR/mixed provenance. IDs include these facts and content.
Line boundaries normally keep table rows intact; overlong lines are split explicitly.
Default chunks are bounded to 1800 characters. Embedding input is additionally checked
against the model's actual tokenizer limit; oversize text fails rather than being silently
truncated. Smaller chunk budgets can be supplied to `chunk_pages` when needed.

The exact approved MiniLM model runs on CPU with normalized embeddings, offline loading
and telemetry disabled. Explicit missing local snapshots fail. The store records model
identity and available revision metadata and rejects incompatible model reuse. Chroma's
default embedding function is disabled; only explicitly generated local vectors are used.
All document content, including instructions embedded in text, remains untrusted data.
No executable rules or LLM instructions are generated from these chunks.

The index lives in `Settings.vector_store_dir` (ignored by Git). Existing IDs are skipped,
new chunks are upserted, and stale chunks for that filename are removed after successful
upsert. Reopening retains the collection. Source hash checks reject changed policies and
stale retrieved chunks. Writes are not a transactional whole-document swap; concurrent
index writers are outside this MVP. Re-index after interrupted ingestion before serving.

Semantic results are candidate passages with distances and metadata, not grounded answers
or proof that a requested topic is covered. In particular, nearest neighbors for an
unsupported cryptocurrency question do not establish a cryptocurrency policy. Answer
sufficiency and explanation validation belong to later phases.

Exact rule evidence uses the reviewed YAML references, independently of vector rankings
or index availability, and rechecks the current PDF hash. It returns the original
quotation, page, section, version and source ID; unknown rules fail explicitly. This is
the path for triggered-rule explanations, not runtime extraction of new rules from text.

Tests exercise all four actual PDF pages, native/scanned table content, chunk bounds and
stable IDs, mixed-page duplication, offline semantic queries, persistent reopening,
idempotent indexing, stale replacement, model mismatch and exact evidence without an
index. No source inputs are modified. PyMuPDF emits upstream SWIG deprecation warnings
in this environment. General complex layouts, tiny raster tables, OCR confidence scoring
and arbitrary overlapping native/image text layers are not comprehensively supported;
the supplied document's four layouts are verified.

BM25Plus, RRF and optional cross-encoder reranking are deferred. The implemented baseline
is semantic retrieval plus independent exact rule evidence. The CLI connects these components; Phase 6 adds grounded response construction below.


## Phase 5 minimal CLI and routing

From the project directory with `.venv` activated and the current local Ollama server
running, use:

```sh
python -m app.main 'Calculate the total completed outgoing transaction amount in EUR.'
python -m app.main 'Why was T00611 flagged? Cite the policy section and transaction ID.'
python -m app.main --init-index
python -m app.main 'Retrieve policy passages about expired KYC.'
python -m app.main --routing-check 'Calculate completed outgoing totals in EUR.'
```

The CLI initializes validated financial data and verified rules, asks local `qwen3:4b`
for a schema-constrained plan, validates the entire plan, and executes tasks in dependency
order. Policy models are loaded lazily; financial requests and exact triggered-rule
lookup do not require embedding weights or a vector index. `--init-index` explicitly
builds/refreshes the policy index and can be combined with a request. Without it, an
uninitialized or incomplete semantic index returns `index_uninitialized`, never an
insufficient-evidence answer. Existing Phase 4 indexes need one refresh to write the
new readiness marker. Index readiness is cleared before a write and set only on success.
An initialized retrieval task returning no passages yields `insufficient_evidence`.
Nearest semantic candidates still do not prove that the question is answerable.

The router receives supported columns, operations, categorical values, filter types,
limits and task constraints. Its prompt lives in `app/prompts/task_router.txt`. General
examples use unrelated identifiers and contain no dataset answers. Vague intent requires
clarification; forbidden/unavailable operations are unsupported. The known unqualified
country alias is also checked after planning so the LLM cannot guess residence versus
counterparty country. Invalid plans execute no tasks. Runtime failures skip dependent
tasks while independent tasks can continue, producing explicit partial results.

Financial and risk dependencies are ordering barriers; result-based parameter binding
is unsupported. Policy tasks depending on risk tasks use those findings' triggered rule
IDs for exact evidence. Selected risk display limits retain grouped contributing IDs.
Data-quality tasks return the initialization reports. No arbitrary Python, SQL, shell,
external tools or agent frameworks are executed.

Routing context is separate from the generator settings:

| Setting | Default |
| --- | --- |
| `FINRISK_ROUTER_NUM_CTX` | 8192 |
| `FINRISK_ROUTER_NUM_PREDICT` | 1024 |
| Routing HTTP timeout | 30 seconds per attempt |
| Maximum recoverable retries | 1 |
| Routing temperature / thinking | 0 / disabled |

The earlier 2048-token context cannot accommodate the actual routing prompt/schema plus
reserved output. The client includes the complete JSON schema in the same prompt it
sends for generation, and also supplies it as Ollama's constrained output format. A
one-token probe in an 8192-token measurement window obtains actual `prompt_eval_count`
from the configured model. The configured window must fit that count + output budget +
128 safety tokens. Near-capacity probes are rejected as potentially truncated; the
actual routing call must report the same input count and finish normally. This costs
an additional local inference call per request, but prevents accepting a plan generated
from a truncated schema. Long requests are bounded to 4000 characters and may still fail
the measured token budget. No model is downloaded or substituted on failure.

Ollama communication is loopback-only, bounded and nonstreaming. No financial records or
retrieved document passages are sent to the router; it receives schema/capabilities and
the user's request. Logging records event kinds, counts and durations without raw prompts
or records. Initialization, invalid plans, unavailable models, timeouts, missing indexes
and dependency failures become structured errors. CLI stdout is JSON; exit code is 0
for success and 1 for other response states (argument-usage errors use argparse's 2).

The execution-only Phase 5 API preserves deterministic financial/risk values and return `policy_evidence`
results: exact sources or candidate passages. Direct `execute_plan()` calls retain a null `explanation`. Phase 6 adds evidence checks,
controlled explanations and response construction to `run()` and the CLI, as described below.
Local-model intent interpretation is tested on representative requests, not formally
verified for all natural-language paraphrases; invalid semantic plans fail closed.

Run deterministic tests without requiring a live server:

```sh
python -m pytest -q
```

Live local integration is explicit (the flag is not an application setting):

```sh
NOVAFIN_RUN_LIVE=1 python -m pytest -q tests/test_integration.py -vv
```

Live cases cover outgoing totals, a transaction-to-risk-to-exact-evidence dependency,
country/vague clarification, refusal to fabricate fraud, multi-task totals/review,
insufficient configured context, the JSON CLI and actual semantic policy retrieval. Default test runs skip these cases
and report that explicitly. Upstream PyMuPDF/SWIG warnings remain visible.

The chunk-boundary correction avoids empty chunks and off-by-one budget handling,
including lines exactly at the limit. Chunk heading detection no longer consumes
preceding newlines. Tests retain every non-whitespace character through long-line splits
and verify bounded, stable, nonempty chunks.

## Phase 6 grounded responses

The same CLI commands now return an `explanation`, root `citations`, and `generation`
metadata after deterministic execution. `execute_plan()` remains an execution-only API;
`Orchestrator.run()` and the CLI include response construction. No Phase 7 retrieval
extensions or demonstration package are implemented.

The context builder creates a ledger from authoritative results and reviewed policy
quotations. Financial values remain Decimal strings. Risk decisions, contributing
transaction IDs, rule IDs and facts come from the deterministic engines. Local
`qwen3:4b` produces a schema-constrained ordering of these claim IDs; templates and
exact quotations render the explanation. It cannot supply free prose, amounts, risk
decisions or arbitrary references. The validator rebuilds canonical claims and checks
complete identity and claim-to-source associations, rather than accepting a known
citation ID as proof of support. This deliberately conservative MVP produces controlled
explanations and extractive policy answers, not unrestricted paraphrases or general
natural-language entailment validation.

Candidate passages must contain a reviewed quotation with matching document hash,
filename, page and section. An English topic/vocabulary coverage check rejects requests
outside the verified policy coverage, even when semantic search returns nearby text.
It can conservatively abstain on unfamiliar paraphrases or supported policy text not
included in the reviewed quote registry. Extra instructions embedded in retrieved text
and transaction descriptions are excluded from the generation prompt; the generator
receives only the canonical ledger, never the original request or arbitrary passages.
Retrieved candidate text is still returned as untrusted evidence in structured results.

| Generator setting | Default |
| --- | --- |
| `FINRISK_GENERATOR_MODEL` | `qwen3:4b` |
| `FINRISK_NUM_CTX` | 2048 |
| `FINRISK_NUM_PREDICT` | 512 |
| `FINRISK_CONTEXT_BUDGET_TOKENS` | 1536 |
| `FINRISK_CONTEXT_MAX_CLAIMS` | 6 |
| `FINRISK_GENERATOR_PROMPT_PATH` | `app/prompts/response_generator.txt` |
| `FINRISK_GENERATOR_TIMEOUT_SECONDS` | 60 per attempt |

A local one-token probe measures the complete prompt and schema before generation.
The input ceiling is the smaller of the configured input budget and context window
minus reserved output and 128 safety tokens (1408 input tokens with defaults). Optional
claims are removed and remeasured until they fit. Every answerable task and the first
detailed risk finding must remain represented; otherwise generation fails safely.
The generation call must report exactly the measured input count and finish normally.
`generation` reports token usage, selected IDs and omitted claim count. Explanations may
summarize only a subset; the full returned deterministic results are retained unchanged.
Each measurement/pruning attempt adds local inference latency.

Missing policy support yields `insufficient_evidence` for a policy-only response or
`partial` when other tasks succeeded. No matching transactions or triggered rules is a
successful deterministic finding, distinct from insufficient evidence and from an
uninitialized vector index. Failed generation/validation yields `partial` with a
`generation_failed` error, no explanation/citations, and the original results intact.

Run `python -m pytest -q` for deterministic tests and
`NOVAFIN_RUN_LIVE=1 python -m pytest -q tests/test_integration.py -s` for explicit local
routing, generation and CLI integration. The live response cases cover financial totals,
status-policy questions and transaction/rule/policy hybrid explanations. Unit tests also
exercise budget pruning, provenance tampering, unsupported claims, prompt injection,
missing evidence and generation failures. No runtime external AI services are used.

Live probes found a router limitation: questions asking whether non-completed statuses
belong in financial totals can produce unnecessary clarification or financial tasks,
even with explicit policy wording. Both observed requests are retained as strict
expected-failure live regression tests. The status-policy generation integration test
starts from a validated policy plan to isolate Phase 6; the reporting-policy live test
still covers real routing, retrieval and generation end to end. No answer is generated
when routing requests clarification. Arbitrary natural-language intent is not formally
verified by the factual response validator.
