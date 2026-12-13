"""Citation-bound answer composition.

Answers are extractive unless a small, auditable numeric resolver compares an
amount in the question with an explicit threshold in a cited policy sentence.
No text is generated from model memory: every returned fact has an exact source
quote attached.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .documents import Corpus, Evidence
from .retrieval import CLAUSE_SPLIT_RE, RetrievalResult, Retriever
from .textutils import (
    concept_names,
    currency_amounts,
    first_currency_amount,
    first_percentage,
    format_ngn,
    months_in,
    normalize_text,
    plain_text,
)
from .vector_store import Scored

REFUSAL_TEXT = "The policy documents do not contain information about this."

DOC_ANNUAL = "01_annual_leave_policy"
DOC_TRAVEL = "04_business_travel_policy"
DOC_EXPENSES = "05_expense_reimbursement_policy"
DOC_LEARNING = "07_learning_and_development_policy"
DOC_GIFTS = "09_code_of_conduct_gifts_policy"


@dataclass(frozen=True)
class Citation:
    doc_id: str
    section: str
    quote: str

    def as_dict(self) -> dict[str, str]:
        return {"doc_id": self.doc_id, "section": self.section, "quote": self.quote}


@dataclass(frozen=True)
class Answer:
    question: str
    answered: bool
    answer: str
    citations: tuple[Citation, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "answered": self.answered,
            "answer": self.answer,
            "citations": [citation.as_dict() for citation in self.citations],
        }


class AnswerEngine:
    def __init__(self, policies_dir: str | Path):
        self.corpus = Corpus(policies_dir)
        self.retriever = Retriever(self.corpus)

    @staticmethod
    def refuse(question: str) -> Answer:
        return Answer(question=question, answered=False, answer=REFUSAL_TEXT, citations=())

    def _find(self, doc_id: str, section: str, pattern: str) -> Evidence | None:
        matches = self.corpus.find_evidence(doc_id=doc_id, section=section, pattern=pattern)
        return matches[0] if matches else None

    def _make(self, question: str, answer_text: str, evidence: list[Evidence | None]) -> Answer:
        citations: list[Citation] = []
        seen: set[str] = set()
        for item in evidence:
            if item is None or item.uid in seen:
                continue
            seen.add(item.uid)
            if not self.corpus.validate_quote(item.doc_id, item.quote):
                raise ValueError(f"Citation quote is not an exact source substring: {item.uid}")
            citations.append(
                Citation(doc_id=item.doc_id, section=item.section, quote=item.quote)
            )
        if not citations:
            raise ValueError("Answered response has no valid citations")
        return Answer(
            question=question,
            answered=True,
            answer=re.sub(r"\s+", " ", answer_text).strip(),
            citations=tuple(citations),
        )

    def answer(self, question: str) -> Answer:
        result = self.retriever.retrieve(question)
        if not result.answerable:
            return self.refuse(question)

        resolvers: tuple[Callable[[str, RetrievalResult], Answer | None], ...] = (
            self._hotel_and_claim,
            self._certification_repayment,
            self._gift_decision,
            self._hotel_limit,
            self._expense_approval,
        )
        for resolver in resolvers:
            resolved = resolver(question, result)
            if resolved is not None:
                return resolved
        return self._extractive_answer(question, result)

    # ---- Small numeric resolvers for explicit policy thresholds -------------

    def _hotel_and_claim(self, question: str, result: RetrievalResult) -> Answer | None:
        norm = normalize_text(question)
        amounts = currency_amounts(question)
        if not (
            amounts
            and "hotel" in norm
            and "claim" in norm
            and "domestic" in norm
            and ("approv" in norm or "who needs" in norm)
        ):
            return None
        amount = amounts[0]
        limit_ev = self._find(DOC_TRAVEL, "4", r"Domestic hotels: maximum")
        above_ev = self._find(DOC_EXPENSES, "3", r"Items above NGN 50,000")
        upto_ev = self._find(DOC_EXPENSES, "3", r"Items up to NGN 50,000")
        if not limit_ev or not above_ev or not upto_ev:
            return None
        limit = first_currency_amount(limit_ev.quote)
        threshold = first_currency_amount(above_ev.quote)
        if limit is None or threshold is None:
            return None

        if amount <= limit:
            text = (
                f"Yes. The domestic hotel limit is {format_ngn(limit)} per night, "
                f"so {format_ngn(amount)} is within it."
            )
        else:
            text = (
                f"No. The domestic hotel limit is {format_ngn(limit)} per night, "
                f"so {format_ngn(amount)} exceeds it."
            )
        if amount > threshold:
            text += (
                f" Because {format_ngn(amount)} is above {format_ngn(threshold)}, "
                "the claim needs line manager and Finance approval."
            )
            approval_ev = above_ev
        else:
            text += (
                f" Because {format_ngn(amount)} is up to {format_ngn(threshold)}, "
                "the claim needs line manager approval."
            )
            approval_ev = upto_ev
        return self._make(question, text, [limit_ev, approval_ev])

    def _hotel_limit(self, question: str, result: RetrievalResult) -> Answer | None:
        norm = normalize_text(question)
        amounts = currency_amounts(question)
        if not (amounts and "hotel" in norm and ("limit" in norm or "within" in norm or "maximum" in norm)):
            return None
        if "claim" in norm and "approv" in norm:
            return None
        domestic = "domestic" in norm or "ngn" in norm
        pattern = r"Domestic hotels: maximum" if domestic else r"International hotels: maximum"
        evidence = self._find(DOC_TRAVEL, "4", pattern)
        if not evidence:
            return None
        limit = first_currency_amount(evidence.quote)
        if limit is None:
            return None
        currency = "NGN" if domestic else "USD"
        formatted_limit = f"{currency} {limit:,}"
        formatted_amount = f"{currency} {amounts[0]:,}"
        within = amounts[0] <= limit
        text = (
            f"{'Yes' if within else 'No'}. The {'domestic' if domestic else 'international'} "
            f"hotel limit is {formatted_limit} per night, so {formatted_amount} is "
            f"{'within' if within else 'above'} it."
        )
        return self._make(question, text, [evidence])

    def _gift_decision(self, question: str, result: RetrievalResult) -> Answer | None:
        norm = normalize_text(question)
        amounts = currency_amounts(question)
        if not (amounts and "gift" in norm and ("worth" in norm or "value" in norm)):
            return None
        amount = amounts[0]
        threshold_ev = self._find(DOC_GIFTS, "2", r"Gifts with a value of up to")
        above_ev = self._find(DOC_GIFTS, "2", r"Gifts above NGN 15,000")
        cash_ev = self._find(DOC_GIFTS, "2", r"Cash, vouchers and gift cards")
        if not threshold_ev or not above_ev:
            return None
        threshold = first_currency_amount(threshold_ev.quote)
        if threshold is None:
            return None

        if any(word in norm for word in ("cash", "voucher", "gift card")) and cash_ev:
            text = "No. Cash, vouchers and gift cards must never be accepted, whatever the value."
            return self._make(question, text, [cash_ev])

        if amount <= threshold:
            text = (
                f"Yes. {format_ngn(amount)} is within the {format_ngn(threshold)} limit; "
                f"gifts with a value of up to {format_ngn(threshold)} may be accepted without declaration."
            )
            return self._make(question, text, [threshold_ev])

        text = (
            f"Not automatically. Because {format_ngn(amount)} is above {format_ngn(threshold)}, "
            "the gift must be declared to Compliance within 5 working days. Compliance decides "
            "whether the gift may be kept, returned or donated."
        )
        return self._make(question, text, [threshold_ev, above_ev])

    def _expense_approval(self, question: str, result: RetrievalResult) -> Answer | None:
        norm = normalize_text(question)
        amounts = currency_amounts(question)
        if not (
            amounts
            and ("claim" in norm or "expense" in norm or "item" in norm)
            and ("approv" in norm or "who needs" in norm)
        ):
            return None
        above_ev = self._find(DOC_EXPENSES, "3", r"Items above NGN 50,000")
        upto_ev = self._find(DOC_EXPENSES, "3", r"Items up to NGN 50,000")
        if not above_ev or not upto_ev:
            return None
        threshold = first_currency_amount(above_ev.quote)
        if threshold is None:
            return None
        amount = amounts[0]
        if amount > threshold:
            text = (
                f"Because {format_ngn(amount)} is above {format_ngn(threshold)}, "
                "the claim needs line manager and Finance approval."
            )
            evidence = above_ev
        else:
            text = (
                f"Because {format_ngn(amount)} is up to {format_ngn(threshold)}, "
                "the claim needs line manager approval."
            )
            evidence = upto_ev
        return self._make(question, text, [evidence])

    def _certification_repayment(self, question: str, result: RetrievalResult) -> Answer | None:
        norm = normalize_text(question)
        amounts = currency_amounts(question)
        months = months_in(question)
        if not (
            amounts
            and months
            and ("certification" in norm or "course" in norm)
            and ("resign" in norm or "employment ends" in norm or "leave the company" in norm)
        ):
            return None
        rule_ev = self._find(DOC_LEARNING, "4", r"If the company pays for a single course")
        deduction_ev = self._find(DOC_LEARNING, "4", r"The amount is deducted")
        if not rule_ev or not deduction_ev:
            return None
        threshold = first_currency_amount(rule_ev.quote)
        percentage = first_percentage(rule_ev.quote)
        max_months_match = re.search(r"\b(\d+)\s*months\b", plain_text(rule_ev.quote), flags=re.I)
        if threshold is None or percentage is None or not max_months_match:
            return None
        max_months = int(max_months_match.group(1))
        amount = amounts[0]
        months_after = months[0]
        applies = amount > threshold and months_after <= max_months
        if applies:
            owed = amount * percentage / 100
            text = (
                f"You owe {format_ngn(owed)}. The course cost more than {format_ngn(threshold)} "
                f"and resignation is within {max_months} months, so {percentage}% of the cost "
                "must be repaid; the amount is deducted from the final salary where possible."
            )
        else:
            # Do not infer an unstated exception; return the verbatim rule.
            text = f"{plain_text(rule_ev.quote)} {plain_text(deduction_ev.quote)}"
        evidence: list[Evidence | None] = [rule_ev, deduction_ev]

        if "unused annual leave" in norm or "unused leave" in norm:
            payout_ev = self._find(DOC_ANNUAL, "6", r"When employment ends")
            if payout_ev:
                if applies:
                    text += (
                        " Your accrued but unused annual leave for the current year is paid out "
                        "at your basic daily rate in the final salary."
                    )
                else:
                    text += f" {plain_text(payout_ev.quote)}"
                evidence.append(payout_ev)
        return self._make(question, text, evidence)

    # ---- Generic extractive fallback ---------------------------------------

    @staticmethod
    def _evidence_limit(question: str, multi_clause: bool) -> int:
        norm = normalize_text(question)
        if re.search(r"\bgrade\s+\d+\b", norm):
            return 1
        if "what should i do" in norm:
            return 3
        if "remote_abroad" in concept_names(question):
            return 2
        if (
            "how many days" in norm
            or "how much" in norm
            or "which days" in norm
            or "what should" in norm
            or multi_clause
        ):
            return 2
        return 1

    def _selected_sections(self, question: str, result: RetrievalResult) -> list:
        if not result.sections:
            return []
        top = result.sections[0]
        multi_clause = len(CLAUSE_SPLIT_RE.split(question)) > 1
        selected = [top]
        if multi_clause:
            # A second document is included only when it is strongly retrieved
            # AND contributes a question concept absent from the first section.
            # This supports genuine cross-document questions without adding a
            # loosely related "carry over" sentence from another document.
            question_concepts = concept_names(question)
            top_concepts = question_concepts & top.section.concepts
            for candidate in result.sections[1:]:
                if candidate.section.doc_id == top.section.doc_id:
                    continue
                new_concepts = (question_concepts & candidate.section.concepts) - top_concepts
                if new_concepts and candidate.score >= max(0.09, 0.55 * top.score):
                    selected.append(candidate)
                    break
        return selected

    def _extractive_answer(self, question: str, result: RetrievalResult) -> Answer:
        multi_clause = len(CLAUSE_SPLIT_RE.split(question)) > 1
        sections = self._selected_sections(question, result)
        limit_per_section = self._evidence_limit(question, multi_clause)
        question_concepts = concept_names(question)
        selected: list[Evidence] = []

        for retrieved_section in sections:
            scored: list[Scored[Evidence]] = []
            for evidence in retrieved_section.section.evidence:
                retrieval_score = result.evidence_scores.get(evidence.uid, 0.0)
                direct_score = self.retriever.evidence_similarity(question, evidence)
                concept_bonus = 0.075 * len(question_concepts & evidence.concepts)
                # "How many/much ...?" questions should prefer a line carrying
                # the actual quantity over a lexical but non-quantitative line.
                quantity_bonus = 0.0
                if re.search(r"\bhow (?:many|much)\b", normalize_text(question)) and re.search(
                    r"\b\d+\s*(?:working\s+)?(?:days?|weeks?|months?|years?|hours?)\b"
                    r"|\bNGN\s*\d|\b\d+\s*%|\b\d+(?:\.\d+)?\s*times\b",
                    plain_text(evidence.quote),
                    flags=re.I,
                ):
                    quantity_bonus = 0.18
                # Grade-specific overtime questions must not fall through to the
                # grade-5/TOIL bullets just because they share the word "grade".
                grade_bonus = 0.0
                grade_match = re.search(r"\bgrade\s+(\d+)\b", normalize_text(question))
                if grade_match:
                    grade = int(grade_match.group(1))
                    quote_text = plain_text(evidence.quote)
                    if grade <= 4 and re.search(r"grades?\s*1\s*[–-]?\s*4\b", quote_text, flags=re.I):
                        grade_bonus = 0.28
                    elif grade >= 5 and re.search(r"grade\s*5\s+and\s+above", quote_text, flags=re.I):
                        grade_bonus = 0.28
                score = (
                    0.60 * retrieval_score
                    + 0.30 * direct_score
                    + concept_bonus
                    + quantity_bonus
                    + grade_bonus
                )
                scored.append(Scored(item=evidence, score=score))
            scored.sort(key=lambda item: item.score, reverse=True)
            if not scored:
                continue
            floor = max(0.012, 0.24 * scored[0].score)
            chosen = [item for item in scored[:limit_per_section] if item.score >= floor]
            chosen.sort(key=lambda item: item.item.order)
            selected.extend(item.item for item in chosen)

        if not selected:
            return self.refuse(question)
        answer_text = " ".join(plain_text(evidence.quote) for evidence in selected)
        return self._make(question, answer_text, list(selected))
