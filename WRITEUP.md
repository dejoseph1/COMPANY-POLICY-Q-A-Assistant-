# Failure analysis, improvements, and limitations

## Final result on the supplied evaluation

The final service was run against all 15 supplied questions through `POST /ask` by `scripts/evaluate.py`. It produced **12 correct answers**, **3 correct refusals**, and **0 failures**. The three unanswerable questions (pension contributions, bringing a dog to the office, and employee stock-option vesting) were refused with the required sentence and no citations. All twelve answerable questions included the expected policy facts and at least one exact source quote. Questions 11 and 12 correctly combined evidence from two different documents. Full per-question output is in `results.csv`; because there were no failures, every `notes` cell is empty.

## Where it failed during development

Although the final supplied evaluation has no failures, several useful failure modes appeared while building and adversarially testing the system:

1. **Wrong sentence inside the right section.** For annual-leave entitlement, the first version preferred "Public holidays are in addition to annual leave" over the 25-day long-service rule. For the expense-claim deadline, it preferred the receipt requirement over the 30-day deadline. Both were technically cited facts but failed the question. Fixes: evidence-level concept features (rather than applying a section-heading concept to every sentence), a quantity boost for "how many/how much" questions, and an `expense_deadline` concept shared by the deadline wording and the 30-day rule.

2. **Vocabulary mismatch caused a wrong refusal.** "I lost my work laptop" did not initially match "Report a lost or stolen device ... within 24 hours", so question 7 was refused. Adding a compact `lost_device` concept and synonym mappings (`stolen`/`theft` → `lost`) made the correct section retrievable while preserving the exact quote.

3. **Cross-document leakage.** A carry-over question initially added "Unused budget does not carry over" from the learning policy because it shared the phrase "carry over". A multi-part answer also risked adding loosely related sections. The second-document rule now requires a new question concept that the top section does not already cover, plus a strong retrieval score. This fixed question 2 while retaining the intended two-document answers for questions 11 and 12.

4. **Numeric multi-hop questions needed explicit resolution.** Question 11 requires comparing NGN 70,000 with both the NGN 80,000 hotel cap and the NGN 50,000 approval threshold; question 12 requires applying 50% to NGN 300,000 and also finding the leave-payout rule. Pure nearest-neighbour extraction would not reliably compute these. Small, auditable resolvers now find explicit threshold sentences, perform the comparison, and cite those exact sentences. They also handle variations such as a NGN 10,000 gift, a NGN 90,000 hotel, or a NGN 60,000 expense item.

5. **Additional paraphrase checks exposed retrieval gaps.** "Are pets allowed in the office?" initially bypassed the refusal guard because the concept pattern only matched singular `pet`; "How much overtime am I paid in grade 3?" selected grade-5/TOIL bullets; and "Can I work from Spain for a month?" returned an expense-payment sentence. These were addressed with plural patterns, a grade-range/quantity boost with a one-sentence limit, and a `remote_abroad` concept. Conversely, "Can I work from home?" needed a distinct `work_from_home` concept so it would not be confused with working outside Nigeria. These checks are now regression tests.

These were honest retrieval/ranking failures, not missing source facts. They show why the evaluation script checks both the answer text and the exact cited source sections rather than only checking whether a response was produced.

## What I would improve

- **Semantic retrieval:** replace or augment the hand-authored concept lexicon with a small local sentence-transformer embedding model, while keeping TF-IDF as a lexical fallback. This would generalize better to unseen paraphrases without relying on a hosted API.
- **Constrained local generation:** use a small local instruction model with a strict prompt that can only copy/paraphrase retrieved spans and must emit citation IDs. A post-generation verifier would reject any sentence not entailed by its cited quote. This would improve fluency but adds model weight, latency, and a new failure mode, so it is not the default here.
- **Learned reranking and threshold calibration:** collect a larger set of labelled in-scope, out-of-scope, and adversarial questions; train or tune a cross-encoder/reranker and calibrate refusal thresholds against that set rather than the supplied 15.
- **Structured policy extraction:** convert thresholds, durations, approval matrices, and percentages into a table with pointers back to source sentences. This would make arithmetic and eligibility questions more systematic than the current five narrow resolvers.
- **Production concerns:** persist the index, add structured logs and retrieval traces, add authentication/rate limiting, and run the HTTP service behind a production ASGI/WSGI server if traffic grows.

## Known limitations

- The concept lexicon is specific to these ten policies and their vocabulary. New policy domains may need new concepts, even though the lexical TF-IDF features still work generically.
- Refusal thresholds are tuned to this corpus. A heavily paraphrased but answerable question could be refused; a question that shares many generic words with a policy could, in principle, be answered with an adjacent but irrelevant sentence. The exact-quote check prevents hallucinated citations but does not by itself guarantee perfect answer selection.
- The numeric resolvers cover explicit amount/threshold patterns for gifts, hotels, expense approvals, and certification repayment. More complex calculations, date arithmetic, or multi-step eligibility chains fall back to verbatim policy sentences or a refusal rather than guessing.
- Extractive answers can include a second closely related sentence from the same section. It is always supported by a citation, but it may be slightly less concise than a human-written answer.
- The in-memory index is rebuilt on startup. That is ideal for ten small documents but would need persistence for a large corpus.
- The service has no authentication, rate limiting, or audit storage; it is a demonstration API, not a production employee-data system.
- No external API keys, tokens, or passwords are used or stored. `PORT` and `POLICIES_DIR` are the only configuration values.
