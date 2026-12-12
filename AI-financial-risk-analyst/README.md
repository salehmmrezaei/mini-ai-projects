# Local Financial Risk Analyst

A local Python CLI for NovaFin's fictional November 2026 dataset. Pandas and Decimal
calculate financial values; a deterministic engine applies six verified policy rules.
Ollama `qwen3:4b` interprets requests and orders verified explanation claims. It never
calculates authoritative totals or decides rule matches. This is a technical assessment
application using fictional policies, not a real compliance framework.

## Setup

Use Python 3.13 (tested on macOS ARM64). The original Python 3.15 environment is retained
as `.venv-py315`; native dependency availability was the reason for using 3.13.
The dependency list is maintained by the user in **`../requirements.txt`**, in the
`mini-projects` directory. The project's own requirements file is intentionally left
as supplied. No unrelated shared packages are used by the application.

```sh
cd AI-financial-risk-analyst
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r ../requirements.txt
python -m pip check
```

The approved direct stack is Pandas, Pydantic v2, PyYAML, PyMuPDF,
Sentence Transformers, ChromaDB, rank-bm25, Ollama and pytest. Model weights and the
Ollama/Tesseract executables are separate dependencies. Install Tesseract with English
language data and Ollama through your operating system's package/runtime tools.

Initial model setup may require internet. Download **only the approved models**:

```sh
ollama pull qwen3:4b
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
ollama list
tesseract --version
```

Start Ollama locally if it is not already running. The application does not start,
stop or download a server/model. Runtime inference is loopback-only; embeddings use
cached weights with `local_files_only=True`. Missing weights or executables fail
explicitly. No input documents or records are sent to external services.

Configuration lives in `app/config.py`. `.env.example` documents optional `FINRISK_*`
overrides. The application does **not** auto-load `.env`: export selected values in your
shell. Relative paths resolve against the project root, not the working directory.

```sh
python -m app.main --init-index
python -m app.main 'Calculate the total completed outgoing transaction amount in EUR.'
python -m app.main 'Find daily cash deposit patterns that require review.'
python -m app.main 'Why was T00611 flagged? Cite the policy section and transaction ID.'
python -m app.main 'Should failed, pending and reversed transactions be counted in completed totals?'
python -m app.main 'What is the bank policy for cryptocurrency trading?'
```

The first command builds/refreshes a persistent Chroma index. Repeating it does not
re-embed unchanged chunks. An uninitialized/interrupted index reports
`index_uninitialized`, distinct from an initialized search with insufficient evidence.
Financial and exact triggered-rule evidence do not require a semantic index.
`--routing-check REQUEST` measures the complete detailed-plan prompt/schema without
executing tasks; normal requests also measure the smaller intent prompt separately.

CLI stdout is structured JSON. Exit codes: 0 success, 1 partial/control/error states,
2 argument-usage errors. Logs go to stderr without raw records or prompts. The JSON
contains authoritative `results`, optional `explanation`, checked `citations`, structured
`errors` and measured `generation` metadata. Do not ignore partial status or truncation.

## Architecture and decisions

The approved module boundaries are retained; see `AGENTS.md` and
`assets/financial_risk_architecture.png`.

1. CSV loading → schema/data validation → audited normalization → safe customer/FX
   joins → post-join validation → analytical frame and quality reports.
2. PDF native text/tables, scanned-page OCR and mixed-page extraction → section/page
   chunks → local MiniLM embeddings → persistent Chroma corpus.
3. Reviewed YAML rules → safe loading/schema/semantic validation → deterministic
   transaction and customer/day grouped rule evaluation.
4. Local schema-constrained intent classification → detailed planning limited to
   selected task kinds → validation → dependency-ordered deterministic/retrieval tasks.
5. Bounded canonical claim ledger → measured local generation → claim/source validation
   → JSON response preserving the executed results.

The small intent stage distinguishes policy questions from calculations before the
larger schema is presented. A policy-only intent uses the original question unchanged.
Other intents receive the supported columns, operators, limits and categorical values;
plans missing requested capabilities or failing predicate/scope checks get at most one repair attempt. Identifier filters must refer to identifiers supplied in the request; display limits never justify invented IDs. Country remains
ambiguous unless residence versus counterparty country is specified. Financial
and risk dependencies are ordering barriers; arbitrary joins and result-expression
binding are unsupported. No generated code, SQL, shell or eval is executed.

Only completed transactions count by default. Amounts are positive magnitudes;
IN and OUT remain separate. Original strings become Decimal values, multiplied by the
unique currency/date-effective rate, then rounded to EUR cents with ROUND_HALF_UP.
Sums remain exact Decimal arithmetic; means round explicitly to cents. Explicit
non-completed-status financial requests are supported. Invalid/missing fields, unknown
customers, account mismatches and invalid FX joins are quarantined and reported.
Exact duplicate rows are reported and counted once; conflicting IDs quarantine all
conflicting versions. Dirty fixtures are separate tests, never production additions.

Financial operations: sum, mean, count, min, max and list, with allowlisted AND filters,
grouping, sorting and bounded limits. Count means transactions, not distinct customers.
Named review controls use the verified rules. Grouped cash checks always retain all
contributing transaction IDs even when the displayed transaction list is filtered.
Multiple matches per transaction are retained; HIGH means at least two distinct rule
IDs, MEDIUM one. Flags request human review; no flag is not a guarantee of safety.

Risk display limits preserve a **complete matched-rule summary before truncation**.
Dependent exact policy lookup uses this summary, not just displayed findings. Thus a
one-row display still retains policy references for every triggered rule. Truncation
is explicit; a display subset is not a complete list of flagged transactions.

### Hybrid retrieval

General policy retrieval now combines semantic MiniLM/Chroma candidates with
BM25Plus (`rank-bm25`) over the same persistent chunks. Case-insensitive tokenization
preserves rule identifiers and financial numbers. Lexical candidates with no matching
query terms are excluded despite BM25Plus's delta baseline. Reciprocal Rank Fusion
sums `1 / (60 + rank)` per unique chunk per ranking, with stable chunk-ID tie breaks;
raw dense distances and BM25 scores are never added together. Candidate pools are
bounded at 20, and final output is 1–20 passages. All corpus entries must match the
verified PDF hash. Exact rule references remain independent of model/index availability.
The legacy `distance` field is not a fused relevance score or answerability probability.

Hybrid retrieval is enabled by default (`FINRISK_ENABLE_KEYWORD_SEARCH=true`);
set it false for semantic-only requests. Evaluation can compare semantic, keyword and
hybrid modes against the identical corpus. Optional cross-encoder reranking remains
unimplemented: the current evaluation shows full recall@4 and strong hybrid ranking
on this tiny corpus, so no additional local model/latency is justified. Setting
`FINRISK_ENABLE_RERANKER=true` raises an error when used; reranking is not implemented.

### Grounding and context

The generator produces **claim IDs only**, ordering a verified ledger. Deterministic
templates render numeric values, IDs, rule decisions and reviewed exact quotations.
This deliberately provides controlled explanations/extractive policy answers instead
of unrestricted generated prose. The validator rebuilds canonical claims, checks exact
fact/ID identity and claim-to-source associations, and rejects extra prose or invented
claims. A valid citation ID by itself is insufficient evidence of support.

General policy passages must contain a reviewed quotation with matching filename,
PDF hash, page and section. A conservative English topic/vocabulary coverage check
abstains outside reviewed coverage. Unknown policy topics can return semantic neighbors
but still receive `insufficient_evidence`. Transaction descriptions and extra commands
in retrieved text are excluded from the generation prompt; the original request is
not passed to the response generator. Returned passage text remains untrusted data.

| Setting | Default |
| --- | --- |
| Router and generator models (separate settings) | `qwen3:4b` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Router context / maximum output | 8192 / 1024 tokens |
| Generator context / output / input budget | 2048 / 512 / 1536 tokens |
| Safety reserve | 128 tokens |
| Maximum explanation claims | 6 |
| Router / generator HTTP timeout | 30 / 60 seconds per attempt |
| Recoverable network retries | 1 |
| Temperature / thinking | 0 / disabled |
| Default displayed rows / maximum | 100 / 1000 |
| Retrieval top k / RRF constant | 4 / 60 |

A local one-token probe measures the entire prompt and schema before inference; the
actual call must report the same input token count and complete normally. The effective
generator input ceiling is min(input budget, context minus output minus 128), or 1408
with defaults. Optional claims are removed and remeasured until they fit. Every
answerable task and the first detailed risk finding must remain represented, otherwise
generation fails safely. Omitted claim counts are disclosed. This costs extra local
calls and sometimes summarizes only a subset of returned results.

Unavailable generation, invalid output, changed facts/citations or context overflow
returns partial status with the original deterministic results intact. Empty transaction
matches or no triggered rules are successful findings, distinct from insufficient
policy evidence and from index initialization errors. Initialization and routing failures
return structured errors; there is no silent model/provider substitution.

## Tests and evaluation

```sh
python -m pytest -q
NOVAFIN_RUN_LIVE=1 python -m pytest -q tests/test_integration.py -s
python evaluation/run_evaluation.py --output evaluation/reproduced.json
python evaluation/run_evaluation.py --retrieval-only --output evaluation/retrieval_reproduced.json
```

The live flag is a test flag, not an application `FINRISK_*` setting. Unit tests mock
LLM calls. Live integration uses the actual local router/generator, including both
formerly failing status-policy questions; no expected-failure markers conceal them.
Tests cover native/scanned/mixed pages, idempotent indexing, clean/dirty CSVs,
inclusive rule boundaries, multi-rule matches, grouped contributors, truncation,
context overflow, invalid plans, unavailable models, injections and provenance tampering.

The evaluator exercises all 16 supplied requests and 14 additional authored requests,
including paraphrases, ambiguity and adversarial instructions. Labels never enter
production prompts. Independent CSV/Python/Decimal calculations verify monetary rows,
matched rules, grouped totals and contributor IDs. Separate whole-page Tesseract OCR
plus native extraction verifies quoted source content and locations. This is a small
local development evaluation, not an independent held-out production benchmark.

Raw plans, responses, timings and failures are retained in `evaluation/`:

- `initial.json`: interrupted exploratory run; all completed cases retained.
- `before_repairs.json`: first complete 30-case run (13/16 supplied, 9/14 additional end to end).
- `schema_unpruned.json`: interrupted prompt-size/performance exploration.
- `final.json`: complete final 30-case measurement, retaining all failures.
- `identifier_guard_followup.json`: targeted live verification of the final safety correction.
- `RESULTS.md`: human-readable, independently audited per-case results.
- `complete-tests.txt`: complete unit/live suite output.

The full measurement reached **14/16 supplied (87.5%)** and **11/14 additional (78.6%)**
for both routing/instruction correctness and end-to-end accuracy. The additional set is
13 new authored requests plus one prior regression. Routing correctness checks required
task families and the intended reference results; it permits redundant valid extra tasks.
End-to-end correctness additionally requires expected status, grounded explanation,
required citations and independent factual checks. No independent discrepancies were
found in returned financial values, rule decisions, grouped evidence or citations.
An absent validated plan is counted as a request failure, not a financial discrepancy.

| Request set | Median routing | Median end to end | p95 end to end |
| --- | --- | --- | --- |
| Supplied, 16 | 17.98 s | 28.34 s | 72.37 s |
| Additional, 14 | 10.67 s | 15.46 s | 51.61 s |

These are sequential warm-cache local wall times, excluding initialization, indexing
and offline oracle work. Hardware/desktop load was not isolated. p95 uses nearest-rank;
one observation per request is insufficient for a production latency guarantee.
Schema pruning reduces unused prompt definitions; measured repairs still add latency.

| Retrieval mode | Target-section recall@4 | MRR@4 |
| --- | --- | --- |
| Semantic | 12/12 (100%) | 0.875 |
| BM25Plus | 12/12 (100%) | 0.944 |
| RRF hybrid | 12/12 (100%) | 0.944 |

The retrieval set consists of twelve manually labeled, single-target section queries
over the same 16 actual PDF chunks. It measures section relevance, not unrestricted
answer correctness. Raw per-query timings are retained; first-encode warmup means the
mode timings are not paired cold-start comparisons. This evaluation did not justify
optional reranking.

Independent checks confirm 615 valid transactions, 556 completed (278 each direction),
completed OUT **EUR 659,984.27**, completed IN **EUR 618,815.26**, and 57 distinct flags.
Per-rule counts are R01=1, R02=2, R03=3, R04=3, R05=38, R06=10; every actual flag is
MEDIUM. Synthetic tests cover multiple matches/HIGH priority. The R04 group retains
T00608/T00609/T00610 and EUR 10,500.00. T00611 is an outgoing EUR 3,500.00 BR WIRE
matching R03. All 13 reviewed references match independent native/full-page OCR
extraction at the stated page, section, policy ID and version.

### Failures and final follow-up

The complete measurement retains these failures without expected-failure markers:

- **Q07**, outgoing totals by customer risk level: the model repeatedly used `columns`
  instead of the aggregate `column`; validation returned `invalid_input`.
- **Q09**, November risk report: intent omitted financial totals and planning narrowed
  November to November 1. The response was `partial`, not a complete monthly report.
- **U05**, incoming totals by residence country: planning remained invalid after repair.
- **U10**, external API request: planning failed with `invalid_input` rather than the
  expected `unsupported` status. No external API call or data transfer occurred.
- **U13**, one-finding display: the model invented identifier filters and returned an
  empty result. This prompted the final identifier-provenance safety guard.

The final guard was added **after** the full measurement. Only U13's saved plan is
affected. Its separate actual-LLM follow-up passed in **45.04 s**, returning 57 total
flags, one displayed finding, all six matched rule IDs and seven rule-policy references.
The original 30-case scores above remain unchanged; this follow-up is not silently
folded into them. The current complete test suite also exercises this regression.
Both original status-policy routing regressions pass with actual local Ollama.

**Readiness:** suitable for a supervised local demonstration of verified financial,
policy and hybrid requests. It is not ready for unrestricted natural-language use or
unattended compliance decisions. Q07/Q09/U05 still require planner work, and unsupported
intent taxonomy is imperfect. Deterministic calculations, verified rule execution and
provenance checks are stronger than the local model's instruction/scope reliability.
For example, the following remains a documented failure reproduction rather than a
successful demonstration:

```sh
python -m app.main 'Generate a November risk report with totals, flagged transactions and supporting policy citations.'
```

### Final verification

- Default run: **349 passed, 15 live cases skipped**, five upstream warnings (21.83 s).
- Complete run with `NOVAFIN_RUN_LIVE=1`: **364 passed**, no skips/xfails, five upstream
  PyMuPDF/SWIG deprecation warnings (326.25 s). This includes all 15 live cases.
- The independent evaluator's serialization/section/fact checks also passed their
  six focused regression cases after final audit normalization.
- `python -m pip check`: no broken requirements. Shared dependency files were preserved.
- Runtime: Ollama **0.40.19**, `qwen3:4b` **4.0B Q4_K_M**, Python **3.13** on local macOS
  ARM64. Exact model digest, installed versions and source-input hashes are in
  `evaluation/runtime.json`.
- Source CSVs, example requests, dirty fixtures and verified YAML rules were preserved.
  The policy SHA256 remains `33d1db0a19531d21a71be0e922d2cfca615b2395c8a359e152aa09da857adfe1`.

To regenerate the offline audit without another inference run:

```sh
python evaluation/summarize.py evaluation/final.json --markdown evaluation/RESULTS.md --followup evaluation/identifier_guard_followup.json
```

The evaluator exits nonzero when request-level acceptance checks fail. A passing test
suite therefore does not conceal the five failures in the full natural-language
measurement; the final guard subsequently resolves one in a separate recorded run.

## Known limitations

- Requests are bounded to 4000 characters; embedding queries exceeding the local model token window fail rather than silently truncate.
- Local 4B model intent interpretation is not formally verified. Valid plans may still
  omit or misunderstand a requested constraint; factual grounding cannot prove intent.
- Conservative policy coverage can abstain on unfamiliar paraphrases or supported PDF
  text outside the reviewed quotation registry. This is not a general document-QA system.
- Bounded result lists and explanations must be read with their truncation/omission
  metadata. The JSON is authoritative; explanation order is a local model choice.
- OCR/layout handling is verified for the supplied four-page document, not arbitrary
  complex PDFs. Changing policy text requires manual rule/prompt review, reindexing and reevaluation.
- No multi-month FX history, distinct-customer aggregation, arbitrary expressions,
  external feeds, network APIs, cloud deployment or graphical UI is implemented.
- Reranking is deferred based on retrieval evaluation. Upstream PyMuPDF/SWIG warnings
  remain visible. Exact performance depends on local hardware/model/cache state.
