# Local AI Financial Risk Analyst — sample inputs

All records, policies, rates and risk categories are fictional. This is a training dataset, not a real compliance framework or legal/financial guidance.

## Main inputs
- `transactions.csv`: 615 transactions for November 2026; seeded random examples plus deliberate review scenarios and boundary cases. Records are chronological. Transaction IDs are unique.
- `customers.csv`: 60 customers, one account each. Snapshot for the exercise.
- `fx_rates.csv`: 4 fictional EUR conversion rates, valid throughout November 2026. Multiply the transaction amount by `eur_per_unit`.
- `policies.pdf`: four pages; pages 1–2 are native text (page 1 contains a table), page 3 is image-only, page 4 combines native header/footer with rasterized body and table. Contains six review rules and reporting conventions.
- `user_requests.json`: 16 requests for calculations, policy Q&A, reports, clarification, missing evidence and unsafe/injected instructions.

## Optional input robustness fixtures
`edge_cases/transactions_dirty.csv` and `edge_cases/customers_dirty.csv` are separate intentionally malformed samples, not additional production records. Use them to test duplicates, missing fields, invalid types, dates, currency, customer/account references, text normalization and untrusted instructions. Do not concatenate them into the main dataset unless explicitly testing ingestion behavior. For transaction fixture tests, use the main customer and FX tables unless testing customer corruption.

## Data dictionary

### transactions.csv
| Field | Type / meaning |
|---|---|
| transaction_id | String, unique identifier |
| customer_id | Foreign key to customers.customer_id |
| account_id | Must match the customer's account_id |
| timestamp | ISO local datetime, Europe/Rome; November 2026 |
| amount | Positive decimal, in original currency |
| currency | EUR, USD, GBP, CHF |
| direction | IN or OUT |
| channel | BANK_TRANSFER, CARD, CASH, WIRE |
| counterparty_country | Two-letter country code |
| status | COMPLETED, PENDING, FAILED, REVERSED |
| description | Untrusted free text |

### customers.csv
| Field | Type / meaning |
|---|---|
| customer_id | Unique customer key |
| account_id | Unique account key (one per customer) |
| customer_type | INDIVIDUAL or BUSINESS |
| residence_country | Two-letter country code |
| risk_level | LOW, MEDIUM, HIGH |
| kyc_status | VERIFIED, PENDING, EXPIRED |
| account_status | ACTIVE, RESTRICTED |
| onboarding_date | ISO date |

### fx_rates.csv
| Field | Type / meaning |
|---|---|
| currency | Unique currency code |
| eur_per_unit | Decimal conversion multiplier |
| effective_from | Inclusive start date |
| effective_to | Inclusive end date |

Start by inspecting the CSV schemas, joins and the PDF. No implementation or expected output labels are provided so you can design your own application.
