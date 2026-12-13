"""Answer-quality and source-grounding tests."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

from policy_qa.answering import AnswerEngine, REFUSAL_TEXT

ROOT = Path(__file__).resolve().parents[1]


class AnswerQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = AnswerEngine(ROOT / "policies")
        with (ROOT / "test_questions.csv").open(newline="", encoding="utf-8") as handle:
            cls.questions = list(csv.DictReader(handle))

    def test_supplied_questions_have_expected_answerability(self) -> None:
        unanswerable = {"13", "14", "15"}
        for row in self.questions:
            with self.subTest(id=row["id"]):
                answer = self.engine.answer(row["question"])
                self.assertEqual(answer.answered, row["id"] not in unanswerable)
                if answer.answered:
                    self.assertTrue(answer.citations)
                else:
                    self.assertEqual(answer.answer, REFUSAL_TEXT)
                    self.assertEqual(answer.citations, ())

    def test_every_citation_quote_is_an_exact_source_substring(self) -> None:
        for row in self.questions:
            answer = self.engine.answer(row["question"])
            for citation in answer.citations:
                with self.subTest(id=row["id"], citation=citation.locator if hasattr(citation, "locator") else ""):
                    self.assertTrue(self.engine.corpus.validate_quote(citation.doc_id, citation.quote))

    def test_cross_document_hotel_question(self) -> None:
        question = self.questions[10]["question"]
        answer = self.engine.answer(question)
        self.assertIn("NGN 80,000", answer.answer)
        self.assertIn("line manager and Finance approval", answer.answer)
        self.assertEqual(
            {citation.doc_id for citation in answer.citations},
            {"04_business_travel_policy", "05_expense_reimbursement_policy"},
        )

    def test_cross_document_certification_question(self) -> None:
        question = self.questions[11]["question"]
        answer = self.engine.answer(question)
        self.assertIn("NGN 150,000", answer.answer)
        self.assertIn("paid out", answer.answer)
        self.assertEqual(
            {citation.doc_id for citation in answer.citations},
            {"07_learning_and_development_policy", "01_annual_leave_policy"},
        )

    def test_numeric_threshold_variations(self) -> None:
        cases = [
            ("A supplier sent me a gift worth NGN 10,000. Can I keep it?", "without declaration"),
            ("A supplier sent me a gift worth NGN 25,000. Can I keep it?", "declared to Compliance"),
            ("A NGN 60,000 expense item needs approval. Who approves it?", "line manager and Finance approval"),
            ("A NGN 40,000 expense item needs approval. Who approves it?", "line manager approval"),
            ("A domestic hotel costs NGN 90,000 per night. Is it within the limit?", "above it"),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                answer = self.engine.answer(question)
                self.assertTrue(answer.answered)
                self.assertIn(expected.lower(), answer.answer.lower())
                self.assertTrue(answer.citations)

    def test_paraphrases_and_unsupported_topics(self) -> None:
        supported = [
            ("When is a doctor's certificate needed for sickness?", "2 consecutive working days"),
            ("How long are passwords?", "12 characters"),
            ("What is the monthly internet allowance?", "NGN 25,000 per month"),
            ("Can I expense alcohol?", "not reimbursable"),
        ]
        for question, expected in supported:
            with self.subTest(question=question):
                answer = self.engine.answer(question)
                self.assertTrue(answer.answered)
                self.assertIn(expected.lower(), answer.answer.lower())

        unsupported = [
            "What percentage of salary goes to my pension?",
            "Are pets allowed in the office?",
            "What is the vesting schedule for stock options?",
            "What is the company dress code?",
            "How many weeks of sabbatical leave do employees get?",
        ]
        for question in unsupported:
            with self.subTest(question=question):
                answer = self.engine.answer(question)
                self.assertFalse(answer.answered)
                self.assertEqual(answer.citations, ())


if __name__ == "__main__":
    unittest.main()
