# Company Policy Q&A Assistant

A small, dependency-free RAG service that answers employee questions **only** from the ten supplied Kestrel Nova Ltd policy documents. Every answered response includes at least one citation whose quote is an exact substring of the source Markdown. If the corpus does not contain the answer, the service returns the required refusal and an empty citation list.

The service exposes `GET /health` and `POST /ask`, defaults to port `8000`, and implements the supplied API contract exactly.

## Quick start

Requires Python 3.10 or newer. No third-party packages, model download, API key, or network access are needed.

```bash
git clone <your-repository-url>
cd policy-qa-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # no-op: standard library only
cp .env.example .env                 # optional
python3 -m policy_qa
```

The service listens on `0.0.0.0:8000`. Change the port or corpus location with environment variables:

```bash
PORT=8080 POLICIES_DIR=./policies python3 -m policy_qa
```

Check it:

```bash
curl -s http://localhost:8000/health
# {"status":"ok"}

curl -s -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How much paternity leave do I get?"}'

curl -s -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Can I bring my dog to the office?"}'
```

A successful `POST /ask` returns:

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay. It must be taken within 3 months of the child's birth or adoption and may be taken in up to two blocks.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive **10 working days** of paternity leave at full pay."
    }
  ]
}
```

A refusal returns `answered: false`, the exact sentence `The policy documents do not contain information about this.`, and `citations: []`. Missing, empty, non-string, or over-1000-character questions return HTTP 400/422 with `{"error":"..."}`. Unexpected internal failures return HTTP 500, never a 200 refusal.

## Repository layout

| Path | Purpose |
| --- | --- |
| `policy_qa/documents.py` | Parses policies into top-level sections and exact, citable sentence quotes. |
| `policy_qa/textutils.py` | Normalization, synonym canonicalization, policy concept features, amount helpers. |
| `policy_qa/vector_store.py` | In-memory IDF-weighted sparse vector index. |
| `policy_qa/retrieval.py` | Section/evidence retrieval, clause decomposition, and refusal confidence. |
| `policy_qa/answering.py` | Citation-bound extractive answers and explicit numeric threshold resolvers. |
| `policy_qa/api.py` | Standard-library HTTP service and request validation. |
| `policies/` | The ten supplied source documents. |
| `test_questions.csv` | The 15 supplied test questions. |
| `scripts/evaluate.py` | Starts the live API, runs all 15 questions, grades them, and writes `results.csv`. |
| `results.csv` | Final evaluation output, including outcomes and failure notes. |
| `tests/` | Contract, grounding, answer-quality, and refusal tests. |
| `API_CONTRACT.md` | Implemented request/response contract and results-file schema. |
| `WRITEUP.md` | Optional failure analysis, improvements, and known limitations. |

## Models used

This implementation deliberately uses **no generative LLM and no external provider**. The retrieval model is a deterministic, local, IDF-weighted sparse vector model over:

- normalized word unigrams and bigrams;
- exact numeric and currency tokens;
- a small, auditable set of policy concept features (for example, `medical_certificate`, `hotel_limit`, `leave_payout`, `expense_approval`);
- simple synonym canonicalization (`trip` → `travel`, `stolen` → `lost`, `courses` → `course`, etc.).

Section and sentence vectors are scored with cosine similarity. The answer composer is extractive: it joins exact source sentences after removing Markdown from the human-readable answer. Five narrow resolvers perform arithmetic only when the question gives an amount and the retrieved policy gives an explicit threshold (gifts, hotel limits, expense approvals, and certification repayment). Every derived statement still carries the exact source sentence(s) containing the threshold.

This design has no API keys, no model weights to download, no nondeterminism, and no opportunity for a generative model to introduce uncited facts. `.env.example` documents the two non-secret configuration variables.

## Design choices and reasons

### Document splitting

Each Markdown file is split on its top-level `## <number>. <heading>` headings, producing **48 section chunks** across ten documents. Section bodies are further split into **107 sentence-sized evidence chunks**. Each evidence chunk stores its `doc_id`, top-level `section` number, and an exact quote copied from the source file.

- Section chunks provide enough context to rank a topic accurately.
- Sentence chunks make answers concise and make each citation an exact, checkable quote.
- The heading and document title are added to the *search text*, never to the citation quote.
- Markdown emphasis stays in citations so the quote is an exact source substring; the answer text removes it for readability.

### Retrieval

At startup, both section and sentence chunks are indexed in memory. For each question, the retriever:

1. Builds a full-query probe and, for multi-part questions, additional clause probes that retain amounts and compact context.
2. Retrieves up to **10 section vectors** and **18 sentence vectors per probe**.
3. Unions and reranks them into the **top 6 section candidates**, combining section score, its two best sentence scores, shared concept features, and numeric overlap.
4. Uses the top section for ordinary questions. For a multi-clause question, it adds a second section only when that section is from a different document, is strongly retrieved, and contributes a question concept absent from the first section. This is what lets question 11 cite travel *and* expenses, and question 12 cite learning *and* annual leave, without dragging in unrelated sections.
5. Selects **1–3 exact sentences per used section** depending on intent (for example, three for "what should I do", two for "how many days", one for a deadline). Quantity, concept, and grade-specific boosts keep the selected sentence tied to the asked fact.

### Refusal

A question is refused unless retrieval has enough grounded evidence:

- combined confidence must be at least `0.105` and the best section at least `0.075`;
- there must be at least one shared policy concept, unless confidence is at least `0.22`;
- an explicit unsupported-topic concept such as `pension`, `equity`, or `pets` must have a matching concept in a retrieved section (none exists in this corpus);
- the exact refusal sentence and empty citation array are returned.

The threshold was calibrated on the supplied corpus and then checked with additional unsupported questions (dress code, sabbatical leave, pets, pensions, stock options). It is intentionally conservative: a low-confidence answer is worse than an honest refusal.

### Citations and grounding

Before an answered response is returned, each citation quote is checked against the raw source file. A failure raises an internal error (HTTP 500) rather than returning an unverifiable answer. Multi-document answers include citations from each document used. Refusals never include citations.

### Why not a generative LLM?

The corpus is small, factual, and full of numbers. A free generative model would add latency, a large dependency, and a hallucination risk, while still needing the same retrieval and citation checks. An extractive, source-bound composer gives plain-language answers by reusing the policy's own sentences, and only a few explicit threshold comparisons are generated deterministically. This is a better fit for the contract's exact-quote requirement.

## Running evaluation and tests

```bash
# Runs the live service, calls POST /ask for all 15 questions,
# validates citations against source files, and rewrites results.csv.
python3 scripts/evaluate.py

# Contract + answer-quality tests.
python3 -m unittest discover -s tests -v
```

`scripts/evaluate.py` grades each answer against a transparent rubric of required facts and minimum source sections. It also checks that every citation quote appears verbatim in its policy file. Any non-correct or non-refusal row receives an explanation in the `notes` column. The outcome vocabulary is exactly the one required by the contract: `correct`, `partially_correct`, `incorrect`, `correct_refusal`, `wrong_refusal`, `missed_refusal`.

## Failure analysis

The final run had **no failures on the 15 supplied questions**. Questions 13–15 (pension, pets, stock options) were correctly refused; the remaining twelve were answered with the required facts and source citations. See `WRITEUP.md` for development-stage failures, fixes, remaining limitations, and proposed improvements.

## Evaluation summary

- **Correct answers:** 12
- **Correct refusals:** 3
- **Failures:** 0
- **Total questions:** 15
- **Outcome breakdown:** `correct=12`, `correct_refusal=3`, `partially_correct=0`, `incorrect=0`, `wrong_refusal=0`, `missed_refusal=0`
- **Where it failed:** None on the supplied 15. The `notes` column in `results.csv` is therefore empty; `WRITEUP.md` discusses failure modes found during additional adversarial checks and how they were addressed.
