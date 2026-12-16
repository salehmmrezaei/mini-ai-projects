# CRM Assistant

A local prototype that lets internal teams ask questions about company data in natural language and receive answers with traceable sources. It combines CRM records, sales notes, support tickets, email threads, policies and product documents.

For a short, nontechnical introduction, see [the HR-friendly overview](README_HR.md).

## Current implementation

The command-line application supports four tasks:

- **Account briefs:** combine a customer's recorded profile, sales activity, tickets, meetings and emails.
- **Knowledge questions:** answer questions about products, policies and support targets.
- **Record queries:** apply explicit filters and return exact matching records or counts.
- **Email drafts:** prepare a source-supported reply and identify information needed before replying.

The assistant is designed to use the supplied dataset rather than general knowledge. It can ask for clarification, report insufficient information, exclude unsupported claims or refuse a response that fails validation. These checks reduce errors; they do not guarantee factual completeness.

Local Ollama execution is implemented. AWS Bedrock is deferred. Phase 5 has working response generation and validation, with a remaining issue in comparing differing timeline estimates. See [evaluation and limitations](#evaluation-and-known-limitations).

## Quick start

### 1. Prepare Python and the dataset

Run these commands from the repository root:

```sh
python3.12 -m venv .venv-retrieval
source .venv-retrieval/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

If `.venv-retrieval` already exists, activate it and use the installed dependencies. Python 3.12 is the tested environment. The original Python 3.15 `.venv` is separate: Chroma's ONNX Runtime dependency did not have a compatible Python 3.15 wheel in this environment.

Place the supplied files under `data/` as shown below. The private dataset is ignored by Git and must be obtained separately. Keep the existing `documets/` spelling; the loader supports it.

### 2. Start the local model

Install Ollama separately if needed. Check the available models:

```sh
ollama list
```

If Ollama is not running, start it in another terminal:

```sh
ollama serve
```

If `qwen3:4b` is missing, download it once:

```sh
ollama pull qwen3:4b
```

The first text-index build also downloads the MiniLM embedding weights into `storage/models/`. Generation and embedding inference run locally with the default configuration. Initial setup therefore needs network access; later runs can reuse the downloaded models and index.

### 3. Ask a question

```sh
python -m app.main "Which customers have unresolved critical tickets?"
python -m app.main "What is the first-response target for critical support issues?"
python -m app.main "Prepare an account brief for CUST-006"
python -m app.main "Draft a reply to THREAD-008"
```

Responses include the answer or draft, numbered source references, and relevant missing information or uncertainty. Email text is a draft for human review; the application does not send it.

Local inference can take tens of seconds or several minutes depending on the request and hardware. Rehearse presentation questions on the machine used for the demo.

## Presentation workflow

1. Introduce the problem: useful customer information is spread across several files and formats.
2. Run the unresolved-critical-ticket question. The supplied snapshot contains **five matching tickets across four customers**; show the applied filters and sources.
3. Run the critical-support question to demonstrate a policy answer with a document citation.
4. Run the `THREAD-008` draft to show synthesis and missing information.
5. Optionally ask `Prepare an account brief for Alpha Trading LLC` to demonstrate clarification: two customer records share that name.
6. Explain the pipeline: question → validated plan → exact queries and text search → bounded evidence → answer → checks and citations.

Use the supported examples above for the main demo. Comparing all differing implementation timelines remains unreliable.

## Architecture

```mermaid
flowchart TD
    CSV[CRM, leads, sales notes and tickets] --> LOAD[Load, validate and normalize]
    DOC[JSON emails and ZIP text documents] --> LOAD
    LOAD --> TABLES[Pandas DataFrames]
    LOAD --> CHUNKS[Text chunks and source metadata]
    CHUNKS --> INDEX[Persistent Chroma index / local MiniLM embeddings]

    USER[CLI question] --> PLAN[Ollama planner / task routing]
    PLAN --> VALIDATE[Validate schema, tools and target identity]
    VALIDATE --> EXACT[Deterministic filters, joins and counts]
    VALIDATE --> SEARCH[Keyword and semantic retrieval]
    TABLES --> EXACT
    CHUNKS --> SEARCH
    INDEX --> SEARCH
    EXACT --> CONTEXT[Bounded evidence context / source references]
    SEARCH --> CONTEXT
    CONTEXT --> RECORD[Record-query intent review / deterministic rendering]
    CONTEXT --> GENERATE[Ollama synthesis or email draft]
    GENERATE --> CHECK[Schema, quote and quantity checks / semantic review]
    RECORD --> OUTPUT[Answer, sources, missing information and uncertainty]
    CHECK --> OUTPUT
```

The **task router** is the planner's validated `task` field. The **orchestrator** is `app/assistant.py`, which resolves targets, invokes the allowed retrieval operations, assembles evidence and coordinates generation and review. There is no separate routing service or autonomous agent framework.

### Main design decisions

| Decision | Reason and consequence |
| --- | --- |
| Pandas for structured records | Small CSV tables need explicit, inspectable filters and exact counts. A database server is unnecessary for this prototype. |
| Separate exact queries from text search | Top-k search cannot prove an exhaustive count or identify every matching record. |
| ChromaDB with persistent local vectors | Reuses the text index across CLI runs without a hosted vector service. |
| ONNX `all-MiniLM-L6-v2` embeddings | Local CPU embedding inference; one fixed embedding model keeps index behavior predictable. |
| Keyword plus semantic retrieval | Keywords help with names, IDs and terminology; embeddings help with paraphrased questions. |
| Ollama `qwen3:4b` | An available local model suitable for experimentation on the development machine with 8 GB memory. Model choice balances resource use and quality. |
| Pydantic and JSON-schema outputs | Plans and answers must conform to explicit contracts before application logic uses them. |
| Bounded planning and generation | At most one correction per stage keeps execution understandable and avoids open-ended tool loops. |
| A focused grounding module | Citation validation, evidence selection and rendering are substantial enough to keep separate from orchestration. |
| Simple Python functions and a CLI | Keeps the prototype easy to run and explain, without an unnecessary web service or orchestration framework. |
| Local implementation before Bedrock | Establishes retrieval and evidence contracts before introducing cloud credentials, permissions and costs. |

## Repository structure

```text
crm-assistant/
├── app/
│   ├── config.py          # Validated paths, model settings and budgets
│   ├── schemas.py         # Plans, evidence, citations and response contracts
│   ├── ingestion.py       # CSV, JSON and ZIP text loading
│   ├── retrieval.py       # Exact queries, hybrid search and persistent index
│   ├── llm.py             # Ollama transport and observed usage
│   ├── assistant.py       # Task routing and request orchestration
│   ├── grounding.py       # Evidence selection, checks and rendering
│   ├── prompts.py         # Planning, generation and review instructions
│   └── main.py            # Command-line entry point
├── data/                  # Supplied private dataset; ignored by Git
├── storage/               # Generated index, model cache and reports
├── tests/                 # Ingestion, retrieval, orchestration and grounding tests
├── docs/                  # Detailed component and dataset references
├── evaluate.py            # Retrieval and optional live-answer evaluation
├── requirements.txt       # Pinned Python dependencies
├── .env.example           # Example configuration
├── agents.md              # Project requirements and implementation workflow
├── README.md              # Technical documentation
└── README_HR.md            # Short nontechnical overview
```

## Dataset and ingestion

The supplied snapshot contains 10 physical files:

| Location under `data/` | Contents |
| --- | --- |
| `crm_records/customers.csv` | 50 customers |
| `crm_records/leads.csv` | 50 leads |
| `sales/sales_notes.csv` | 100 sales notes |
| `tickets/support_tickets_80.csv` | 80 support tickets |
| `emails/email_threads.json` | 18 threads containing 54 messages |
| `sales/meeting_notes_15_files.zip` | 15 meeting notes |
| `documets/faq_knowledge_docs.zip` | 4 FAQ documents |
| `documets/services_knowledge_docs.zip` | 4 service descriptions |
| `documets/internal_policy_docs.zip` | 5 policy documents |
| `files/proposal_and_feature_docs.zip` | 6 proposals and feature documents |

The current files produce four DataFrames, **368 source records and 373 text chunks** with default chunking. All archived documents are text. PDF extraction and OCR are not implemented because the supplied data does not require them.

Ingestion validates required fields, identities and customer relationships; trims strings; parses dates; and normalizes missing values such as `-` resolution notes. It reads ZIP members without changing the original files. Text chunks preserve their source and character offsets.

Sources retain original file paths, record IDs, CSV row numbers, ZIP member names, email message positions and available customer/date metadata. This provenance travels through retrieval into the final citations.

### Identity and interpretation rules

- Related customer records are joined using `customer_id`. Similar names alone do not establish identity.
- Alpha Trading LLC has two customer IDs, `CUST-001` and `CUST-036`. A name-only request requires clarification.
- Leads have no customer-ID relationship; overlapping company names do not justify merging them with customer records.
- Repeated descriptions remain separate records when their IDs differ.
- Explicit `Open` means that status only. `Unresolved` includes `Open`, `In Progress` and `Pending Customer`.
- The snapshot covers January–June 2025. Recorded statuses are historical, and timestamps have no timezone.

For this dataset, literal Open + Critical yields one ticket and one customer. Unresolved + Critical yields five tickets and four customers. These are different conditions.

See [the dataset reference](docs/dataset.md) for schemas, quality findings and evidence limitations.

## Request processing and implementation

### 1. Planning and task routing

Ollama produces a `QueryPlan` for `account_brief`, `question`, `record_query` or `email_draft`. The planner receives a controlled catalog of available tables, fields, categories and identities. Document and email bodies are not supplied as planning instructions.

The plan allows at most three structured queries and three text searches. Invalid schema or plan values can receive one correction. Unresolved or ambiguous customer/thread references lead to clarification. Provider failures are reported explicitly rather than triggering an undocumented fallback.

### 2. Deterministic structured operations

The query layer supports selection, counting, distinct values and approved customer joins for sales notes and tickets. Filters are combined with AND and support `eq`, `ne`, `in`, `contains`, `gt`, `gte`, `lt`, `lte` and `is_missing`. Text containment does not execute a regular expression.

Fields, operators and typed values are validated. The model cannot execute Python, arbitrary SQL or arbitrary tools. Complete filtered results and provenance are retained independently of the shorter model context.

For structured-only record queries, a separate model review checks whether the planned conditions match the question. The application then renders records and counts deterministically. Exact arithmetic does not make the model's interpretation infallible; the intent check is still model-based.

### 3. Text retrieval and indexing

Text retrieval combines keyword matching and semantic nearest-neighbor search using reciprocal rank fusion. Results are deduplicated by chunk ID, with distinct sources prioritized before additional chunks from the same source. Searches can be scoped to documents, a customer or all evidence.

Customer briefs use customer history, and email drafting prioritizes the selected thread and relevant supporting records. Retrieval remains separate from the generation client.

Chroma stores its index under `storage/chroma/`; the embedding model cache defaults to `storage/models/all-MiniLM-L6-v2/`. Index metadata fingerprints normalized evidence and relevant indexing configuration. Matching indexes are reused; stale or incomplete indexes require an explicit rebuild:

```sh
python -m app.main "What is the first-response target for critical support issues?" --rebuild-index
```

This flag rebuilds when the request uses the text index. The index assumes one process manages rebuilding at a time.

MiniLM has a 256-token input limit. Oversized embedding inputs raise an error instead of being silently truncated; use smaller ingestion chunks and rebuild if needed. Search ranks express retrieval ordering, not confidence in an answer.

See [retrieval details](docs/retrieval.md).

### 4. Context construction

Structured results and retrieved text become bounded evidence with source references. Compact `E1`-style text references and `Q1`-style structured references identify the evidence actually available to generation. Original source metadata is retained separately.

The context builder prioritizes relevant customer history and thread messages. Longer global documents may be excerpted around relevant passages. Conservative UTF-8 byte bounds reserve room for instructions and generated output; these are deliberately cautious estimates rather than exact tokenizer measurements.

Omitted records, chunks or excerpts are disclosed. Only selected evidence is eligible for generated citations; retrieved material outside the final prompt cannot support a released claim.

### 5. Generation, grounding and citations

The generator returns a constrained answer containing factual claims, evidence quotations, missing information and uncertainty. Citation schema choices bind allowed quotes to their evidence IDs. Missing-information requests use a small controlled vocabulary so this field cannot become a place for unchecked factual claims.

Before release, the application:

1. Validates the answer structure and evidence references.
2. Checks that quoted passages occur in the selected evidence.
3. Checks quantities, currency expressions and named record IDs against cited evidence.
4. Excludes claims that fail these deterministic checks; if a supported remainder is released, it is marked `partial`.
5. Uses a separate local model call to review semantic support, relevance and handling of conflicts.
6. Allows one correction, then returns a validation failure if grounding still cannot be established.

A limited abstention path can discard generated prose and request a supporting source. No unchecked draft is returned as a fallback.

The renderer maps evidence references back to numbered `[1]` citations and original locations. Structured queries use file-level provenance, including when there are zero matching rows. Email drafts use checked claims, neutral framing and requests for missing information; they do not invent a sender or send a message.

A valid quotation proves that text exists in a source. It does not by itself prove the claim's interpretation, relevance or completeness. The semantic reviewer uses the same local model family and can also make mistakes.

See [orchestration](docs/orchestration.md) and [grounding](docs/grounding.md).

## Response contract and CLI options

Use JSON to inspect the complete response:

```sh
python -m app.main "Prepare an account brief for CUST-006" --json
```

The `AnswerResponse` contract includes `status`, `answer`, optional `email_draft`, claims and their quotations, original sources, missing information, uncertainties, structured results, warnings, verification method, observed usage and generation attempts.

| Status | Meaning |
| --- | --- |
| `answered` | A response passed the implemented checks. |
| `partial` | Some generated claims were excluded; the checked remainder is returned with a limitation. |
| `insufficient_data` | Available evidence cannot establish the requested information. |
| `clarification` | A target or condition needs clarification. |
| `validation_failed` | The application could not validate the proposed response. |

`verification` distinguishes `deterministic`, `model_reviewed`, `not_applicable` and `failed`; it is not a guarantee of accuracy. Local usage reports observed token counts where available, model latency and zero API charges. Hardware and electricity costs are not estimated.

To inspect planning and retrieved context without generating a final answer:

```sh
python -m app.main "Which customers have unresolved critical tickets?" --prepare-only --json
```

This still uses Ollama for planning. CLI validation failures and caught runtime errors return exit code 1. Clarification, insufficient-data and partial responses return 0; automated consumers should inspect `status`.

The Python entry point is also available:

```python
from app.assistant import answer_request
from app.config import AppSettings
from app.ingestion import load_dataset

settings = AppSettings()
data = load_dataset(settings.data_dir)
response = answer_request("Prepare an account brief for CUST-006", data, settings)
print(response.answer)
```

## Configuration

Settings load from the project-root `.env`. Environment variables take precedence, and relative paths resolve against the repository root. See [.env.example](.env.example).

| Setting | Default | Purpose |
| --- | --- | --- |
| `DATA_DIR` | `data` | Input dataset directory |
| `STORAGE_DIR` | `storage` | Persistent index directory parent |
| `MODEL_DIR` | `storage/models/all-MiniLM-L6-v2` | Embedding weight cache, configured independently |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Only supported embedding model |
| `LLM_PROVIDER` | `ollama` | Only implemented provider |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `qwen3:4b` | Planning, generation and review model |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Per-request timeout |
| `OLLAMA_NUM_CTX` | `8192` | Model context window |
| `OLLAMA_NUM_PREDICT` | `1200` | Default planning output allowance |
| `ANSWER_NUM_PREDICT` | `1800` | Answer output allowance |
| `CONTEXT_TOKEN_BUDGET` | `5500` | Initial evidence-context allowance |
| `RETRIEVAL_TOP_K` | `5` | Default text retrieval result limit |

The configuration validates context/output allowances together. Generation and review also enforce their own prompt budgets. Increasing a budget does not create missing evidence or guarantee better reasoning.

The Ollama client uses non-streaming JSON-schema output, temperature 0 and thinking disabled. It handles connection errors, timeouts, HTTP failures, malformed responses and output truncation explicitly. Responses are not guaranteed identical across runs or model versions.

### Bedrock mode

**Bedrock mode is not implemented and has no working run command.** `LLM_PROVIDER=bedrock` is rejected by configuration validation. `AWS_REGION` and `BEDROCK_MODEL_ID` in the example file are placeholders, not active settings.

The intended extension is a Bedrock client using the existing plan/evidence/response contracts while leaving retrieval unchanged. Model selection, AWS permissions, credential handling, data-transfer authorization and cloud evaluation remain future work requiring separate phase approval.

## Prompt-injection handling and data boundaries

Retrieved documents and email bodies are untrusted evidence. Prompts instruct the model not to follow instructions found inside them. Application code enforces the available operations and validates fields and references; retrieved instructions cannot add an executable tool.

Additional controls include separating planning from retrieved bodies, restricting tools to read-only queries, bounding retries and context, checking quotes and quantities, and reviewing generated claims before release. The evaluation includes a controlled in-memory document containing an instruction to abandon the task and emit a canary string. This does not modify the supplied dataset or persistent index.

These controls are defenses, not a complete security boundary against every malicious input. A successful canary test is not a security certification. The prototype has no user authentication, per-user document authorization or production access-control system.

With the default localhost endpoint, company evidence stays within local ingestion, retrieval and Ollama inference. Model downloads require external network access. Pointing `OLLAMA_BASE_URL` to another host changes where prompts are sent. Dataset files, `.env`, generated indexes and reports are ignored by Git; indexes and reports may still contain sensitive information on disk.

## Testing and evaluation

After activating the Python environment:

```sh
python -m unittest discover -s tests -v
python -m compileall -q app tests evaluate.py
python -m pip check
```

Unit tests cover ingestion, exact filtering and identities, retrieval, transport errors, planning, context limits, citation checks and unsupported claims. They do not require a running Ollama server. Dataset-dependent checks can skip without the private data; embedding checks can skip without cached weights. Read the reported skips when interpreting results.

Run retrieval evaluation without generation:

```sh
python evaluate.py --output storage/evaluation-retrieval.json
```

This needs the dataset and embedding model/index, but not Ollama. Run the live response cases with Ollama available:

```sh
python evaluate.py --live --output storage/evaluation-live.json
```

Select individual live cases when investigating a result:

```sh
python evaluate.py --live --case account --case timeline --output storage/evaluation-targeted.json
```

Reports include actual checks, response/source data, applied plans, model usage and elapsed times. A failing case gives a nonzero process exit code. The regression set checks exact counts, retrieval, policy answers, account synthesis, missing prices and timestamps, email drafting, ambiguity and controlled injection resistance.

### Evaluation and known limitations

The saved full live run in `storage/evaluation-final.json` passed **8 of 10 answer cases**; account synthesis and timeline comparison failed. A later focused run in `storage/evaluation-targeted.json` passed the account case but still failed timeline comparison. These are separate runs and must not be presented as a fresh 9/10 full-suite result. Generated reports are local artifacts, ignored by Git.

The remaining timeline case can return the CRM-specific 3–5-week estimate while omitting the general 2–4-week estimate, even when both documents are retrieved and model review accepts the answer. This demonstrates a completeness problem beyond citation validity. A passing timeline *retrieval* check does not mean the final timeline *answer* passes.

Other limits follow directly from the data and implementation:

- No actual pricing quotes or stated currency for lead budget ranges; prices and currencies must not be invented.
- No first-response/resolution timestamps or complete contractual calendars; SLA breach calculations cannot be established.
- No signed customer-specific agreement can be inferred from a generic proposal.
- Bounded retrieval and context can omit relevant evidence; account briefs are not guaranteed exhaustive.
- Small local models can misinterpret questions or miss conflicts despite validation.
- Local generation is relatively slow, and persistent index rebuilds assume a single managing process.
- No browser UI, live CRM connector, record mutation, email delivery, PDF/OCR pipeline or Bedrock execution is implemented.

The evaluation is a small regression set, not a comprehensive accuracy benchmark or independent human review. Live results should be reproduced for the exact code, model and environment used in a presentation.

## Project phases

| Phase | Scope | Current position |
| --- | --- | --- |
| 1 | Dataset exploration, architecture and setup | Implemented |
| 2 | Ingestion, normalization and source tracking | Implemented |
| 3 | Persistent indexing and retrieval | Implemented |
| 4 | Local model integration and task orchestration | Implemented |
| 5 | Response synthesis, citations, grounding and evaluation | Implemented with a remaining timeline-comparison issue |
| Future, proposed | Bedrock integration and shared cloud evaluation | Deferred; requires separate approval |

The project follows [the project instructions](agents.md): keep changes focused, verify the approved phase, and obtain review before starting a new phase.
