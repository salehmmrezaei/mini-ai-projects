# Project Instructions

## Objective
- Project description: Build a prototype assistant that lets internal teams query company data in natural language and get
grounded answers with sources.
- Expected outcome:
• Working code repository.
• README covering: project overview and setup; how to run local mode and Bedrock mode; architecture, with model and tool choices; retrieval, grounding and citation approach; handling of structured and unstructured data; prompt-injection risk handling;
• Evaluation script or examples.

## Requirements
- Core functionality:
• Summarize a customer’s history or prepare an account brief before a meeting or sales call.
• Answer questions about products, policies and support SLAs.
• Find records that match a condition, e.g. customers with open critical tickets.
• Draft a reply to a customer email, and identify what information is missing before replying.
• Combine information from CRM records, sales notes, tickets, emails and documents.
• Be based on the dataset only, not on general knowledge.
• List the documents, records or files it used.
• Say clearly when the data is not enough, instead of guessing.
• Synthesize information, not just paste retrieved text.
• State the uncertainty when sources conflict or information is incomplete.


## Inputs and Outputs
- Inputs: You will receive a dataset of internal company data, both structured and unstructured: CRM records,
leads and sales data, sales and meeting notes, support tickets, email threads, product descriptions,
FAQs and policies, and internal documents such as proposals.
It is organized in folders: crm_records/, sales/, tickets/, emails/, documents/, files/.
- Outputs: [To be completed]

## Architecture and Structure
- Architecture: 
## System Architecture

```mermaid
flowchart TD

    subgraph INIT["INITIALIZATION"]
        direction TB

        A["Structured Data<br/>CRM, sales, tickets"]
        B["Unstructured Data<br/>Emails, PDFs, notes"]

        A --> C["Data Ingestion<br/>Load · Normalize · Extract · Chunk"]
        B --> C

        C --> D["Pandas DataFrames<br/>Exact record queries"]
        C --> E["ChromaDB<br/>Searchable text + sources"]
    end

    subgraph REQUEST["REQUEST PROCESSING"]
        direction TB

        F["User Question"]

        F --> G["Simple Query Planner<br/>Local LLM · Structured plan"]

        G --> H["Structured Query<br/>Filter / Lookup / Count"]
        G --> I["Text Retrieval<br/>Semantic + Keyword"]

        H --> J["Context Builder<br/>Combine evidence · Source IDs · Token budget"]
        I --> J

        J --> K["Local LLM<br/>Ollama · Qwen3"]

        K --> N["Response Validation<br/>Structure · Citations"]

        N --> M["Final Answer<br/>Answer + Sources + Uncertainty"]
    end

    D -.-> H
    E -.-> I

    classDef input fill:#f1f3f5,stroke:#64748b,color:#111827
    classDef data fill:#e8f4f2,stroke:#0d9488,color:#111827
    classDef llm fill:#e8efff,stroke:#2563eb,color:#111827
    classDef output fill:#e8f5e9,stroke:#16a34a,color:#111827

    class A,B,F input
    class C,D,E,H,I data
    class G,J,K,N llm
    class M output
```


- Project structure:
crm-assistant/
├── data/
├── app/
│   ├── config.py          # Settings and model selection
│   ├── schemas.py         # Pydantic contracts
│   ├── ingestion.py       # Load and process files
│   ├── retrieval.py       # Structured and text search
│   ├── llm.py             # Ollama and Bedrock clients
│   ├── assistant.py       # Planning, orchestration and answers
│   ├── prompts.py         # LLM instructions
│   └── main.py            # CLI or simple UI
├── storage/               # Local vector index
├── evaluate.py            # Repeatable evaluation
├── requirements.txt
├── .gitignore
├── .env.example
├── AGENTS.md
└── README.md

- Main components and responsibilities:
**config.py**: Manage application settings, file paths, model selection,
  and generation parameters.

**schemas.py**: Define and validate query plans, source metadata,
  and structured responses using Pydantic.

**ingestion.py**: Load, clean, and normalize structured data.
  Extract and chunk unstructured documents while preserving source metadata.

**retrieval.py**: Perform structured filtering, semantic search,
  keyword search, and hybrid retrieval. Manage and rebuild the local index.

**llm.py**: Provide a common interface for Ollama and AWS Bedrock.
  Handle inference, errors, token usage, and cost tracking.

**assistant.py**: Interpret user requests, coordinate retrieval,
  construct context, generate answers, and validate citations.
  Handle missing or conflicting information.

**prompts.py**: Store prompts for query planning, grounded answer
  generation, email drafting, and prompt-injection protection.

**main.py**: Initialize application components, provide the user
  interface, and handle user requests.

**evaluate.py**: Evaluate retrieval quality, answer accuracy,
  citations, latency, and security using representative questions.

**storage/**: Store the persistent local vector index and metadata.

### Design Principles

- Keep the architecture simple, modular, and understandable.
- Prefer simple functions over unnecessary classes and abstractions.
- Avoid overengineering and unnecessary dependencies.
- Keep structured data operations deterministic.
- Keep retrieval independent of the LLM provider.
- Prioritize local functionality before AWS integration.
- Implement only necessary features and meaningful tests.
- Introduce additional components only when justified.


## Project Phases
- Phase 1: Dataset exploration, architecture and project setup
- Phase 2: Data ingestion and preprocessing
- Phase 3: Indexing and retrieval
- Phase 4: Local LLM integration and task orchestration
- Phase 5: Response generation, grounding and citations

## Implementation Guidelines
- Write clean, simple, readable, and maintainable code.
- Add a short comment or docstring at the beginning of every class, function, and method explaining its purpose.
- Keep functions small and focused, with clear and descriptive names.
- Prefer straightforward, explicit logic over complex or clever implementations.
- Avoid overengineering, unnecessary abstractions, dependencies, classes, and helper functions.
- Prioritize core requirements; do not add unrequested features.
- Avoid code duplication where practical without introducing unnecessary complexity.
- Handle relevant errors, invalid inputs, and important edge cases.
- Never hardcode secrets or sensitive information.
- Write code that is easy to review, debug, and explain.

## Agent Workflow
- Read and understand the requirements before writing code.
- Identify ambiguities and state assumptions; ask about important missing requirements.
- Wait for my explicit approval before starting implementation.
- Implement only the currently approved phase, making small, focused changes.
- Do not implement future phases or make unrelated changes.
- At the end of each phase:
  - Verify the implemented functionality.
  - Briefly summarize changes and important design decisions.
  - List created or modified files.
  - Report validation results, issues, and limitations.
- Stop and wait for my explicit review and approval before starting the next phase.
- Apply requested corrections and verify them before requesting approval again.
- Do not proceed automatically, even if the current phase is successful.

## Testing and Documentation
- Keep tests minimal, simple, and easy to understand.
- Test the main functionality and a few important edge cases.
- Avoid redundant tests, complex test setups, and unnecessary mocking.
- Run relevant tests and checks; never claim they pass unless actually executed.
- Keep README.md short, with project overview, setup, execution, and test instructions.
- Document important assumptions, known limitations, and incomplete requirements.