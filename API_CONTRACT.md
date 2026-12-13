# Implemented API contract

All requests and responses use JSON. The service listens on port `8000` by default; set `PORT` to change it. Every request completes well within the 60-second limit because the vector index is built once at startup.

## `GET /health`

Response `200`:

```json
{ "status": "ok" }
```

## `POST /ask`

Request:

```json
{ "question": "How much paternity leave do I get?" }
```

`question` must be a string of 1–1000 characters.

Response `200` — answered:

```json
{
  "question": "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?",
  "answered": true,
  "answer": "Yes. The domestic hotel limit is NGN 80,000 per night, so NGN 70,000 is within it. Because NGN 70,000 is above NGN 50,000, the claim needs line manager and Finance approval.",
  "citations": [
    {
      "doc_id": "04_business_travel_policy",
      "section": "4",
      "quote": "Domestic hotels: maximum **NGN 80,000 per night**."
    },
    {
      "doc_id": "05_expense_reimbursement_policy",
      "section": "3",
      "quote": "Items **above NGN 50,000**: line manager **and** Finance approval."
    }
  ]
}
```

Response `200` — refused:

```json
{
  "question": "Can I bring my dog to the office?",
  "answered": false,
  "answer": "The policy documents do not contain information about this.",
  "citations": []
}
```

### Field rules

| Field | Rule |
| --- | --- |
| `question` | Exactly as received. |
| `answered` | `true` only when the answer comes from the documents. |
| `answer` | Plain language. For `false`, a short statement that the documents do not cover the question, with no guess. |
| `citations` | At least one item when `answered` is `true`; exactly `[]` when `false`. |
| `citations[].doc_id` | Policy filename without `.md`. |
| `citations[].section` | Top-level section number from `## N. Heading`. |
| `citations[].quote` | Exact substring of the source file. Markdown symbols and extra spaces are ignored by the grader, but this service validates the literal substring before responding. |

Every fact in an answer is supported by at least one citation. Multi-document answers cite every document used. Only evidence actually used is cited.

### Errors

| Status | Condition | Body |
| --- | --- | --- |
| 400 | Malformed JSON or invalid body framing | `{ "error": "<short message>" }` |
| 422 | `question` missing, empty, non-string, or over 1000 characters | `{ "error": "<short message>" }` |
| 500 | Internal failure such as an unavailable provider | `{ "error": "<short message>" }` |

A failed request never returns `200` with `answered: false`.

## `results.csv`

`scripts/evaluate.py` writes one row per question with these columns:

`id, question, answered, answer, citations, outcome, notes`

- `answered` is lowercase `true` or `false`, copied from the API response.
- `citations` contains `doc_id#section` values separated by `;`.
- `outcome` is one of `correct`, `partially_correct`, `incorrect`, `correct_refusal`, `wrong_refusal`, `missed_refusal`.
- `notes` explains any outcome other than `correct` or `correct_refusal`.
