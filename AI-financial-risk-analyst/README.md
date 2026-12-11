# Local Financial Risk Analyst

A local Python application for the fictional NovaFin assessment dataset. Financial
calculations and review decisions will be deterministic; local models will interpret
requests and explain cited evidence. These training policies are not a real compliance
framework.

## Current scope: Phase 1

Implemented:

- The approved Python package boundaries, project dependencies and ignore rules.
- Centralized, validated configuration in `app/config.py`.
- Strict Pydantic v2 contracts in `app/schemas.py` for input rows, requests, filters,
  multi-task plans, policy references, rule definitions, quality reports and responses.
- Unit tests, including schema validation of the supplied clean inputs and malformed
  fixture rows. These tests do not constitute a data-ingestion implementation.

The CSV loader, dataset validation/normalization, financial analyzer, executable YAML
rules, PDF ingestion, retriever, LLM client/router, orchestrator and query CLI are **not
implemented yet**. Phase 2 starts only after review. Package `__init__.py` files mark
module boundaries; they contain no placeholder processing engines.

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
| Context / maximum output / input budget | 2048 / 512 / 1536 tokens |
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
- Conversion is not implemented here. Phase 2 must multiply original-string Decimals
  and quantize each transaction with `MONEY_QUANTUM=0.01` and `ROUND_HALF_UP`, as policy
  section 1 requires. No integer-minor-unit representation has been introduced.
- Dates use ISO calendar dates. Transaction timestamps use local Europe/Rome datetimes
  without offsets. Date ranges and FX intervals are inclusive and ordered. A valid
  December timestamp is structurally valid; dataset/FX/policy coverage is a later check.
- Raw row contracts do not normalize text. Phase 2 will log safe case/whitespace
  normalization, count identical duplicates once, quarantine conflicting duplicates
  and affected joins, and retain rejected-row reasons. Missing values are never filled
  by inference. Descriptions and policy quotations are preserved as untrusted text.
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

## Architecture and remaining work

The approved design is in `AGENTS.md` and `assets/financial_risk_architecture.png`.
After initialization, validated plans will drive deterministic analysis/rules and
local policy retrieval. Hybrid requests evaluate verified rules first and then obtain
their policy evidence. The response builder will preserve computed values while
checking any generated explanation. No rules will be derived from retrieved text at
runtime.

The current tests do not evaluate the six rules, calculate financial totals, perform
joins, verify actual citations, test live LLM routing, index PDFs or demonstrate an
end-to-end application. Those acceptance checks accompany their implementation phases.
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
