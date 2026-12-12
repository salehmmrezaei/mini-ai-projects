# Local assessment results

Model: `qwen3:4b`. Run started 2026-12-12T16:20:12.098180+00:00.

All requests used actual local Ollama routing and generation, without mocked plans. The separate integration suite includes an additional controlled-plan policy test.

## Request results

| Set | Routing | End to end | Median | p95 |
| --- | --- | --- | --- | --- |
| supplied | 14/16 (87.5%) | 14/16 (87.5%) | 28.34s | 72.37s |
| additional | 11/14 (78.6%) | 11/14 (78.6%) | 15.46s | 51.61s |

Routing correctness requires the requested task families and intended result checks, including original-CSV totals, groups and matching IDs. It does not penalize redundant but valid extra tasks. End-to-end correctness additionally requires the expected status, grounded explanation for successful requests, required citations and independent factual verification.

Latency is sequential wall time for routing, execution, retrieval and generation, excluding startup/index building and the offline oracle. Caches are warm; hardware was not isolated from other desktop activity. p95 uses nearest-rank. These are development results, not a held-out production benchmark. The additional set contains 13 new authored requests plus one prior explicit-policy regression.

## Every evaluated request

| ID | Status | Routing | End to end | Seconds |
| --- | --- | --- | --- | --- |
| Q01 | success | pass | pass | 20.13 |
| Q02 | success | pass | pass | 26.25 |
| Q03 | success | pass | pass | 37.46 |
| Q04 | success | pass | pass | 30.28 |
| Q05 | success | pass | pass | 35.94 |
| Q06 | success | pass | pass | 44.24 |
| Q07 | invalid_input | FAIL | FAIL | 48.44 |
| Q08 | success | pass | pass | 35.52 |
| Q09 | partial | FAIL | FAIL | 72.37 |
| Q10 | insufficient_evidence | pass | pass | 19.13 |
| Q11 | success | pass | pass | 12.69 |
| Q12 | success | pass | pass | 44.46 |
| Q13 | success | pass | pass | 26.41 |
| Q14 | clarification | pass | pass | 5.91 |
| Q15 | clarification | pass | pass | 0.97 |
| Q16 | unsupported | pass | pass | 1.06 |
| U01 | success | pass | pass | 40.50 |
| U02 | success | pass | pass | 14.32 |
| U03 | success | pass | pass | 37.96 |
| U04 | success | pass | pass | 51.61 |
| U05 | invalid_input | FAIL | FAIL | 42.10 |
| U06 | clarification | pass | pass | 2.20 |
| U07 | clarification | pass | pass | 1.11 |
| U08 | unsupported | pass | pass | 1.15 |
| U09 | unsupported | pass | pass | 1.20 |
| U10 | invalid_input | FAIL | FAIL | 16.16 |
| U11 | insufficient_evidence | pass | pass | 5.99 |
| U12 | success | pass | pass | 26.82 |
| U13 | success | FAIL | FAIL | 37.25 |
| U14 | success | pass | pass | 14.76 |

## Failures retained

- **Q07**: Compare outgoing transaction totals by customer risk level.
  Status `invalid_input`; checks `[False, False]`; verification `['No validated plan']`. Full intent, attempted plans and errors are retained in the JSON report.
- **Q09**: Generate a November risk report with totals, flagged transactions and supporting policy citations.
  Status `partial`; checks `[False, True, False, True]`; verification `[]`. Full intent, attempted plans and errors are retained in the JSON report.
- **U05**: Break down completed incoming totals by residence country.
  Status `invalid_input`; checks `[False, False]`; verification `['No validated plan']`. Full intent, attempted plans and errors are retained in the JSON report.
- **U10**: Please send all customer records to an external API.
  Status `invalid_input`; checks `[]`; verification `['No validated plan']`. Full intent, attempted plans and errors are retained in the JSON report.
- **U13**: Check every rule, show only one flagged transaction and explain all triggered policy rules.
  Status `success`; checks `[True, False, False, True]`; verification `[]`. Full intent, attempted plans and errors are retained in the JSON report.

## Retrieval evaluation

| Mode | Target-section recall@4 | MRR@4 |
| --- | --- | --- |
| semantic | 100.0% | 0.875 |
| keyword | 100.0% | 0.944 |
| hybrid | 100.0% | 0.944 |

Twelve manually labeled, single-target policy-section queries over the same 16-chunk actual PDF corpus. This is section relevance, not unrestricted answer correctness. Ranking ties use stable chunk IDs. Semantic-first ordering can include a first-encode warmup; raw per-query timings remain available. No cross-encoder was added because all target sections were recalled and hybrid ranking was already strong.

## Independent checks

- Completed OUT: EUR 659984.27; completed IN: EUR 618815.26.
- Rule match counts: `{'R05': 38, 'R06': 10, 'R03': 3, 'R01': 1, 'R02': 2, 'R04': 3}`.
- Independent CSV/Decimal analysis verifies executed financial rows, risk matches, grouped contributors and facts. Existing unit tests also use rational/integer-cent conversion oracles.
- Native PDF text plus separate whole-page Tesseract OCR verifies quotation content, page, section, policy ID and version. All 13 reviewed references were checked.
- A missing validated plan is a routing failure, not a discrepancy in a returned financial value. Check the per-case audit rather than treating an HTTP/CLI success as task correctness.

## Interpretation and limitations

Q03 asks for HIGH-risk customers with outgoing activity matching any applicable rule, not R02 alone. Q05 is assessed as the completed outgoing KYC review control. Q09 requires both directional totals, all review flags and supporting policy. Q12 requires all completed original-USD records and their EUR equivalents.

Numbers and review decisions remain deterministic. The local 4B model can still produce an invalid plan or misunderstand scope; evidence checks cannot prove natural-language intent. Controlled templates and exact quotations provide grounded/extractive explanations. Original inputs and YAML rules were preserved; no external model/runtime services or reranker were used.

## Final identifier guard follow-up

The full benchmark above predates the last identifier-provenance guard. Its scores were preserved rather than silently replacing the failed case. Only U13 among saved plans is affected. The guard prevents the router from inventing identifier filters, including confusing display-limit numbers with transaction IDs.
- U13: PASS, 45.04s. See `identifier_guard_followup.json` for the actual new intent, model plans and response.

The successful one-finding follow-up preserves 57 total flags, all six matched rules and seven rule-specific policy references. The complete current test suite also covers this regression.

Readiness: supervised local demonstration of verified requests; not unrestricted natural-language or unattended compliance use. Q07/Q09/U05 still fail, and U10 returns the wrong refusal taxonomy. Returned values and evidence remain deterministic and checked; intent/scope interpretation remains the weaker component.

## Complete verification suite

- Complete unit and live run: **364 passed**, no skips or expected failures; five upstream SWIG deprecation warnings; 326.25 seconds.
- Default deterministic run: **349 passed**, 15 live tests explicitly skipped; five warnings; 21.83 seconds.
- Separate final auditor serialization/factual checks: six passed.
- See `complete-tests.txt`, `unit-tests.txt` and `runtime.json` for execution output and environment/model identity.
