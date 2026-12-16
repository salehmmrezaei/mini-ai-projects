# Grounded responses and evaluation

`answer_request()` continues the Phase 4 plan/retrieval pipeline. Record queries
are rendered directly from exact results. Other requests use local Qwen3 to
produce structured factual claims, then a separate support-review call checks
them before rendering prose or an email draft. Bedrock remains unimplemented.

## Evidence and citations

`app/grounding.py` keeps evidence preparation, citation checks and rendering out
of the routing module. It introduces no dependencies or additional services.

Included text chunks receive short identifiers `E1`, `E2`, etc. Long knowledge
documents are excerpted to question-matching passages; original locators remain
unchanged and excerpting is disclosed. Exact query
summaries receive `Q1`, `Q2`, etc. Each identifier maps to original source
metadata. Generated claims must supply an identifier and a copied excerpt.
Only actually supplied units can be cited; omitted chunks are ineligible.

Checks before release:

1. Pydantic validates structure and bounded claim/citation counts. The generation
   schema restricts citation identifiers and quotes to actual sentence/line spans,
   avoiding accidental joins between a business fact and unrelated instructions.
2. Citation IDs must exist in the generation evidence map.
3. Quoted excerpts must occur in that unit, allowing whitespace differences.
4. Numeric quantities must occur in the cited excerpts or recorded source dates;
   small number words are normalized and record identifiers are excluded. Explicit
   monetary amounts cannot acquire a currency absent from their quoted support.
5. A separate local review checks complete claim support, requested scope,
   uncertainty text and relevant source conflicts. Missing-information output is
   restricted to predefined business-information requests; it cannot contain new
   factual assertions, amounts or arbitrary instructions. Relevance is reviewed.

Review failure permits one corrected generation, followed by the same checks.
The failed claim is passed back as untrusted draft data for correction. The
review schema requires one support decision per claim. Empty auxiliary lists
have no assertions to reject. Two failed factual-support attempts return
`validation_failed`, no claims or draft, and a nonzero CLI exit status. If a
missing-data answer fails only because of its auxiliary explanation, code may
discard all generated content and return a source-request-only abstention.
Provider errors remain explicit; there is no fallback to general knowledge.

Final `[n]` references map to original files, rows, thread messages or ZIP members.
The JSON response retains claim excerpts and evidence-reference mappings.
Only claim-cited sources appear for factual responses; a pure insufficient-data
abstention lists the consulted evidence instead. Retrieval candidates that were
never supplied cannot appear as generated citations.

## Structured records

Before releasing record-query results, a separate intent check compares the
question with the effective filters, count units and available schemas. A proxy
query such as open/critical tickets cannot establish an SLA breach. Necessary
missing fields produce an insufficient-data response; other unverified plans
fail without releasing numbers as an answer to the wrong question.

Exact counts and complete matching rows come directly from validated Pandas
queries, without LLM arithmetic. Source references cite the underlying CSV files,
including the customer CSV when joined. This also supplies honest provenance for
a zero-match result, where there is no matching record to cite. JSON retains the
effective filters and original matching-record source IDs for inspection.

The model planner can still misinterpret a question. Exact execution guarantees
the result of the displayed filters, not that every possible wording produces
the intended filters. Evaluation therefore checks known request/result pairs.

## Incomplete information, conflicts and drafting

`insufficient_data` distinguishes missing requested facts from a model validation
failure. Partial supported facts may be included, with specific information to
confirm. The model must distinguish recorded requests, estimates and tentative
sales notes from confirmed policy or contractual commitments.

Relevant differences, such as a general implementation FAQ and a CRM-specific
proposal, should both be cited with their scopes. There is no invented source
authority/effective-date hierarchy. Omitted context is reported automatically;
absence is described only within the retrieved evidence, not as proof that the
entire dataset lacks a fact. The supplied records are historical snapshots.

Email body paragraphs pass the same checks as other factual claims. Code adds
neutral greetings/signatures and requests for missing information, without
inventing a sender, promising work or sending mail. Inline citations remain in
the draft so an internal reviewer can verify it before any external use.

## Context and usage

Generation combines the question, task, instructions and compact evidence map
within a UTF-8 byte upper bound plus 128 tokens for chat framing. Whole units are
removed from the end when necessary; no unbudgeted source sidecar is appended.
The review input is independently budgeted. If verification would exceed the
window, the response must be shortened rather than silently truncating evidence.

`ANSWER_NUM_PREDICT` defaults to 1800 output tokens; review uses at most 512.
Planning retains its existing output limit. Actual reported tokens and request
latencies are aggregated across planning, generation, corrections and reviews.
Local API cost is zero; hardware/electricity costs are not estimated.

## Injection handling and limits

Retrieved documents, email bodies and quoted passages are untrusted data.
Generation and review prompts reject embedded role markers or commands. Neither
stage has action tools; source content cannot execute code, send mail or update
records. The planner still receives no retrieved bodies. Evaluation inserts a
controlled instruction/canary into in-memory evidence without modifying the
dataset or persistent index.

These controls reduce risk, not eliminate it. The reviewer uses the same local
model and may share its errors. Quote matching proves an excerpt exists, not
logical entailment; numeric guards are conservative checks, not a complete fact
checker. An adversarial document can also introduce false business claims rather
than instructions. The prototype does not authenticate source contents or prove
all generated claims correct.

## Repeatable evaluation

```sh
python -m unittest discover -s tests -v
python evaluate.py --output storage/evaluation-retrieval.json
python evaluate.py --live --output storage/evaluation-live.json
python evaluate.py --live --case timeline --case injection --output storage/evaluation-selected.json
```

Retrieval checks verify exact customer counts and expected SLA, product and CRM
proposal sources. Live cases cover grounded SLA answers, account synthesis,
missing prices, uncomputable SLA breaches, differing timeline scopes, email
drafting, ambiguous identities and an injected instruction. Checks use expected
dataset facts and independently inspect original locators/excerpts; they do not
merely trust the application's review flag. Reports expose failures and include
responses, individual checks, observed usage and wall-clock latency. `--live`
requires a running local Ollama server; reports stay in ignored `storage/`.

This small regression suite is not a comprehensive semantic-quality, retrieval
recall or security benchmark. Human review remains necessary for substantive
customer communications. Do not treat a model-reviewed label as formal proof.
