# Dataset reference

Inspected on 2026-12-14. Original files remain unchanged; ZIP members were read
in memory. The dataset has 10 files totaling 110,170 bytes. All 34 archived
documents are UTF-8 text; no PDF extraction or OCR is needed.

## Inventory and schemas

| Path under `data/` | Contents |
| --- | --- |
| `crm_records/customers.csv` | 50 customers |
| `crm_records/leads.csv` | 50 leads |
| `sales/sales_notes.csv` | 100 notes |
| `tickets/support_tickets_80.csv` | 80 tickets |
| `emails/email_threads.json` | 18 threads, 3 messages each; 54 messages |
| `sales/meeting_notes_15_files.zip` | 15 meeting notes |
| `documets/faq_knowledge_docs.zip` | 4 FAQs |
| `documets/services_knowledge_docs.zip` | 4 service descriptions |
| `documets/internal_policy_docs.zip` | 5 policies |
| `files/proposal_and_feature_docs.zip` | 6 proposals, feature sheets and guides |

- **Customers:** `customer_id`, `company_name`, `industry`, `country`,
  `contact_name`, `contact_email`, `phone`, `company_size`, `current_status`,
  `plan_interest`, `lead_source`, `created_at`, `assigned_sales_rep`.
- **Leads:** `lead_id`, `company_name`, `contact_name`, `email`, `interest_area`,
  `budget_range`, `urgency`, `lead_source`, `status`, `notes`.
- **Sales notes:** `note_id`, `customer_id`, `company_name`, `sales_rep`,
  `meeting_date`, `note_text`.
- **Tickets:** `ticket_id`, `customer_id`, `company_name`, `issue_type`,
  `priority`, `subject`, `description`, `status`, `created_at`, `assigned_to`,
  `resolution_note`.
- **Email threads:** `thread_id`, `customer_id`, `company_name`, `subject`,
  `messages`. Messages contain `from_name`, `from_email`, `to_name`, `to_email`,
  `timestamp`, `body`.
- **Meeting notes:** labeled client, customer ID, date, industry, country,
  attendees, summary and next steps.

Knowledge topics: AllMessage, AI Agents, Argo Engine, CRM Platform, pricing,
integrations, implementation, support SLA, data security, onboarding, refunds
and escalation. Proposal documents are generic, not signed customer agreements.

## Relationships and quality checks

- Primary IDs are unique in each CSV and in email threads. CSV records have
  consistent field counts, no blank fields, and no exact duplicate rows.
- All customer-ID references in sales notes, tickets, emails and meeting notes
  resolve to the customer table. Customer coverage: 43 in sales notes, 38 in
  tickets, 13 in emails, and 11 in meeting notes.
- Company-name variations occur in `NOTE-022` (SafeHands Home Care LLC),
  `TKT-007` (CloudNest Solutions FZ-LLC), and `THREAD-008`
  (SilverLine Auto Parts Group). Use IDs for joins and preserve original names.
- Alpha Trading LLC has two records: `CUST-001` and `CUST-036`, with different
  contacts, statuses and representatives. Do not silently merge them.
- Leads have no customer IDs. `LEAD-003` and `LEAD-021` share company names
  with customers but have different contacts. Do not infer identity from names.
- Ticket priorities: Low 17, Medium 31, High 24, Critical 8.
- Ticket statuses: Open 12, In Progress 25, Pending Customer 14, Resolved 18,
  Closed 11. Thirty-eight resolution notes contain `-`; treat these as missing.
- Repeated ticket descriptions belong to distinct records. Similar or overlapping
  meeting notes should retain provenance rather than be removed automatically.
- All five ZIP integrity checks passed. Inspected CSV and email dates parse;
  message timestamps are ordered within every thread.

## Interpretation rules and limitations

- Proposed vocabulary: explicit `Open` means that status only; `unresolved`
  includes Open, In Progress and Pending Customer. Explain the interpretation
  of colloquial "open tickets" and show filters used.
- Structured operations must return complete filtered results and exact counts;
  top-k text retrieval cannot establish an exhaustive result.
- Records span January through June 2025. Timestamps have no time zones.
  Report historical recorded status; the dataset is not a live system.
- First-response/resolution timestamps, customer-specific SLA agreements,
  precise business hours and holidays are absent. Do not calculate SLA breaches.
- Pricing documents give factors, not actual quotes. Lead budget ranges have no
  stated currency. Do not invent prices, currencies or discount percentages.
- General implementation FAQ: 2–4 weeks; CRM proposal: 3–5 weeks; some account
  communications: 4–6 weeks or requested two-week launches. Preserve scope and
  distinguish estimates from requests. Documents have no explicit version or
  effective-date hierarchy; do not infer authority from archive timestamps.
- `NOTE-035` reports conflicting urgency. `THREAD-011` reports a pricing
  discrepancy without enough detail to resolve it.
- `NOTE-010` says "Same account" but its ID is `CUST-008`; `NOTE-009` uses
  `CUST-034`. Do not associate these records merely because they are adjacent.
- Relative dates in notes should retain their source date and uncertainty.
- Data contains contact information. Avoid copying it into routine logs or
  evaluation reports unless required for the task.

## Initial evaluation examples

These are expected evidence and behavior examples, not executed assistant tests.

| Question | Expected result or behavior |
| --- | --- |
| Which tickets have Critical priority and status Open? | `TKT-035`, `CUST-043`; one ticket |
| Which customers have unresolved critical tickets? | Five tickets: `TKT-005`, `TKT-035`, `TKT-055`, `TKT-062`, `TKT-065`; four customers: `CUST-035`, `CUST-043`, `CUST-039`, `CUST-011` |
| Prepare a brief for Alpha Trading LLC | Clarify `CUST-001` versus `CUST-036` before joining history |
| What is the critical-issue support target? | Cite `documents/policies/support_sla.txt` inside the policy ZIP: first response within 2 hours, resolution target within 24 hours; mention support availability limits |
| Which tickets breached the SLA? | State that necessary response/resolution timestamps and calendar details are missing |
| How much will CRM cost? | Explain documented pricing factors; no invented quote or currency |
| Draft a reply to `THREAD-008` | Use Argo Engine evidence for scanned-PDF capability; identify unconfirmed scope, timeline and onboarding effort |
| Resolve the pricing concern in `THREAD-011` | Acknowledge the reported discrepancy; request the previous quote and confirmed scope rather than inventing a resolution |

Later evaluation should check retrieval, answer support, citation validity,
latency and insufficient-evidence behavior. A separate controlled injection
fixture must test resistance to document instructions without altering the data.

## Phase 2 ingestion contract

`app.ingestion.load_dataset()` returns an in-memory `IngestedData` object:

- `tables`: DataFrames keyed by `customers`, `leads`, `sales_notes`, `tickets`.
  Known date fields are Python datetimes (or `None` when missing); company size
  uses Pandas nullable `Int64`. Other values remain trimmed strings or `None`.
  Phone numbers and identifiers retain their original string representation.
  Unknown dates generate warnings. Invalid dates and sizes raise errors.
- `sources`: validated metadata keyed by a stable source locator. CSV sources
  use relative file path plus escaped record ID; email sources also include a
  one-based message position; ZIP sources use relative archive and member paths.
  CSV `row_number` is the logical row including the header, not a physical line
  number when fields contain newlines. Leads have no inferred customer ID.
- `chunks`: bounded text with source metadata, a one-based chunk index, stable
  chunk ID, and `[start_char, end_char)` offsets into the normalized source text.
  CSV text is a labeled representation of nonmissing normalized fields; email
  text includes thread, subject, sender, recipient and timestamp context. ZIP
  text only has its line endings normalized. Metadata is never inferred from
  a document body; meeting identity is read from the explicit opening header.
- `warnings`: source-qualified notices about missing dates, name variations,
  duplicate customer names, overlapping lead names or out-of-order messages.
  They do not resolve factual conflicts in notes or emails.

On the supplied data, default settings yield 368 sources, 373 chunks and eight
warnings. Three warnings refer to the three messages in `THREAD-008`; the
remaining five cover two CSV name variations, the duplicate customer name and
two overlapping lead names. No records are merged or discarded.

Malformed input stops ingestion rather than returning an apparently complete
partial dataset. Source IDs remain stable for the same paths and identifiers;
email IDs depend on original message positions, and chunk IDs on the chunking
configuration. Relocating files or changing message order changes those IDs.
No index, embeddings, persistence, search or LLM calls are implemented here.
