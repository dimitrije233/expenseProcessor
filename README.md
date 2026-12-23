# Expense Processor

A command-line pipeline that reads employee expense claims, extracts facts from their PDF
receipts with Google Gemini, applies the reimbursement policy in Python and writes
`results.csv` with `APPROVED`, `REJECTED` or `MANUAL_REVIEW` for each claim.

## Approach: how decisions are made

**The AI reads, Python decides.** Gemini turns each receipt and claim description into
structured facts (category, total, currency, client name, alcohol and so on). It never chooses
`APPROVED` or `REJECTED`. Fixed rules in `policy_engine.py` do that, so every decision can be
traced to a rule and tested.

AI output is not trusted blindly: types and allowed values are validated, the printed total and
client name are checked against the source text, and anything doubtful goes to a person.

The included `results.csv` covers all 40 claims: 17 `APPROVED`, 5 `REJECTED` and
18 `MANUAL_REVIEW`.

## Architecture

Python 3.11+, `google-genai`, PyMuPDF, pandas and the standard library.

| File (`src/`) | Responsibility |
|---|---|
| `main.py` | CLI, CSV input and output, orchestration |
| `pdf_extractor.py` | Safe file lookup, hashing, text extraction |
| `ai_processor.py` | Gemini call, rate limit, retries, validation, evidence checks |
| `duplicate_checker.py` | Duplicate document detection |
| `policy_engine.py` | Deterministic business rules |
| `config.py` | Settings and policy limits |

Every document is analysed first; duplicates are then detected across all claims, so that
*both* sides of a duplicate are flagged; finally the policy is applied.

## Setup and run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then set GEMINI_API_KEY
# put claims.csv here and the PDFs in documents/
python src/main.py
pytest                           # Gemini is mocked, no API quota used
```

Options: `--claims`, `--documents`, `--output`, `--file-column`. Never commit `.env`.

### Input format

`claims.csv` needs an ID column (`id` or `claim_id`), `amount_eur`, and a column naming the PDF
(`document`, `filename`, `file`, `pdf`, `attachment`, `receipt`, `invoice` and similar, or use
`--file-column`). All other columns, such as a stated purpose or client, are passed to the model
as context. The supplied file uses `document` and `description`.

## Model

`gemini-flash-lite-latest`, as the assignment requires: a small, fast, low-cost model suited to
structured extraction. It is called through API version `v1beta` (the alias was not found on
`v1`). The alias can move to a new model version; set `GEMINI_MODEL` to pin one.

## AI extraction and policy evaluation

The model only extracts facts, returned as JSON (temperature 0). Python validates every key and
type, retries once on invalid output, picks the category with the largest line-item total,
discards a client name not found in the claim or document, and flags a total not printed in the
document. These checks reduce, but cannot eliminate, model errors and prompt injection.

Priority: untrustworthy evidence (duplicate, credit note or negative amount, low confidence)
gives `MANUAL_REVIEW`; otherwise a clear violation gives `REJECTED`; otherwise any open question
gives `MANUAL_REVIEW`; otherwise `APPROVED`.

## Rate limits and retries

Request starts are spaced `60 / REQUESTS_PER_MINUTE` seconds apart (default 10/min, so 6 s),
including retries. HTTP 429, 500, 503, 504, timeouts and connection errors are retried up to
`MAX_RETRIES` times with exponential backoff (about 2, 4, 8, 16, 32 s, capped at 60, plus
jitter). Each retry is logged. After that the claim becomes `MANUAL_REVIEW` and the run goes on.
The limiter covers one process only.

## Assumptions

- A meal "during the workday" or "on a business trip" counts as a stated business purpose.
  "misc" and "Expenses" do not.
- Alcohol or a personal item rejects the whole claim; there is no partial reimbursement.
- Public transport needs no business purpose, but alcohol, personal use, duplicates and amount
  mismatches still apply.
- A taxi with no established purpose is rejected (the specific rule beats the general one).
- A client meal without a client name goes to review, or is rejected if above 80 EUR.
- When amounts disagree, a limit rejection requires both amounts to exceed the limit.
- Category `other` has no policy rule and goes to review.
- Foreign currency is converted only with rates you supply in an optional
  `exchange_rates.json`, for example `{"USD": "<EUR per 1 USD>"}`. One rate applies to all
  dates. Without a rate the claim goes to review.
- Duplicates match on path, file hash, normalised text, or merchant plus invoice number (date,
  total and currency if there is no number). This can flag two identical tickets for review.
- `amount_eur` in the output is the claimed amount, or the document amount if the claim's is
  invalid, or blank if neither is known (rather than an invented 0.00).
- Unprocessed claims have category `other`.

## Limitations and improvements

The model is not fully consistent about whether an item description ("Monitor for work",
"Keyboard and mouse") states a business purpose, so similar claims can get different decisions.
A clearer definition of business purpose in the policy would fix this.

No OCR, so scanned receipts go to review. Duplicates are not tracked across runs. Possible
additions: OCR, a persistent document-hash store, dated exchange rates, a result cache and
line-level partial reimbursement.

## Bonus: regression testing for prompt and model changes

1. Keep a fixed, anonymised set of documents covering each rule and edge case (including poor
   layouts, several currencies and injected instructions), with a hand-checked expected file
   holding category, amount, key flags and decision.
2. Run it against the live model whenever the prompt, model or parsing changes, and on a
   schedule because the `latest` alias can move.
3. Compare field by field. Fail on any changed decision, especially a new false `APPROVED`;
   report category and extraction accuracy against agreed thresholds. Do not compare free text.
4. Run each case several times to expose instability, and record model version and prompt hash.
5. Save real responses and replay them in normal CI to test parsing and policy without quota.