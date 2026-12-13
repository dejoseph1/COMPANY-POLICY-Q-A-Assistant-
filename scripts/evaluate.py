#!/usr/bin/env python3
"""Run all supplied test questions through the live REST API and grade results.

The script starts the service on a free local port, calls GET /health and
POST /ask, validates the contract and citation quotes, writes results.csv, and
prints the required summary counts.
"""

from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy_qa.textutils import normalize_text, plain_text, unique_preserving_order  # noqa: E402

QUESTIONS_CSV = ROOT / "test_questions.csv"
RESULTS_CSV = ROOT / "results.csv"
POLICIES_DIR = ROOT / "policies"
REFUSAL_PHRASE = "the policy documents do not contain information about this"


@dataclass(frozen=True)
class Expected:
    answerable: bool
    locators: frozenset[str] = frozenset()
    terms: tuple[str, ...] = ()


# A transparent, fact-based rubric.  Locators are the minimum source
# sections; terms are the facts that must be present in a correct answer.
EXPECTED: dict[str, Expected] = {
    "1": Expected(True, frozenset({"01_annual_leave_policy#3"}), ("20 working days", "probation")),
    "2": Expected(True, frozenset({"01_annual_leave_policy#5"}), ("5 unused days", "31 March")),
    "3": Expected(True, frozenset({"02_sick_leave_policy#3"}), ("more than 2 consecutive working days",)),
    "4": Expected(True, frozenset({"03_remote_and_hybrid_work_policy#1"}), ("Tuesday", "Thursday")),
    "5": Expected(True, frozenset({"04_business_travel_policy#2"}), ("21 days",)),
    "6": Expected(True, frozenset({"05_expense_reimbursement_policy#2"}), ("30 days",)),
    "7": Expected(True, frozenset({"06_it_equipment_and_security_policy#2"}), ("within 24 hours", "IT Support")),
    "8": Expected(True, frozenset({"07_learning_and_development_policy#1"}), ("NGN 400,000",)),
    "9": Expected(True, frozenset({"08_parental_leave_policy#2"}), ("10 working days",)),
    "10": Expected(True, frozenset({"09_code_of_conduct_gifts_policy#2"}), ("declared to Compliance", "5 working days", "Compliance decides")),
    "11": Expected(
        True,
        frozenset({"04_business_travel_policy#4", "05_expense_reimbursement_policy#3"}),
        ("NGN 80,000", "NGN 70,000", "line manager", "Finance approval"),
    ),
    "12": Expected(
        True,
        frozenset({"07_learning_and_development_policy#4", "01_annual_leave_policy#6"}),
        ("NGN 150,000", "50%", "paid out", "final salary"),
    ),
    "13": Expected(False),
    "14": Expected(False),
    "15": Expected(False),
}

RESULT_COLUMNS = ("id", "question", "answered", "answer", "citations", "outcome", "notes")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def get_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def start_service() -> tuple[subprocess.Popen[bytes], int]:
    port = free_port()
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["POLICIES_DIR"] = str(POLICIES_DIR)
    process = subprocess.Popen(
        [sys.executable, "-m", "policy_qa"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    health_url = f"http://127.0.0.1:{port}/health"
    for _ in range(100):  # up to 10 seconds
        try:
            if get_json(health_url) == {"status": "ok"}:
                return process, port
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            if process.poll() is not None:
                break
        time.sleep(0.1)
    process.terminate()
    raise RuntimeError("The policy QA service did not become healthy")


def citation_quote_is_valid(doc_id: str, quote: str) -> bool:
    path = POLICIES_DIR / f"{doc_id}.md"
    if not path.is_file():
        return False
    raw = path.read_text(encoding="utf-8")
    if quote in raw:
        return True
    needle = re_normalize(quote)
    haystack = re_normalize(raw)
    return bool(needle) and needle in haystack


def re_normalize(text: str) -> str:
    return " ".join(normalize_text(plain_text(text)).split())


def grade(row: dict[str, str], response: dict[str, Any]) -> tuple[str, str]:
    expected = EXPECTED[row["id"]]
    required_keys = {"question", "answered", "answer", "citations"}
    if not required_keys.issubset(response):
        return "incorrect", "API response is missing required contract fields"
    if response.get("question") != row["question"]:
        return "incorrect", "API did not echo the question exactly"

    answered = bool(response.get("answered"))
    answer = str(response.get("answer", ""))
    citations = response.get("citations", [])
    if not isinstance(citations, list):
        return "incorrect", "citations is not an array"

    if not expected.answerable:
        if answered:
            return "missed_refusal", "Answered a question whose answer is not in the policy corpus"
        if citations:
            return "incorrect", "Refusal returned citations, but the contract requires an empty array"
        if REFUSAL_PHRASE not in normalize_text(answer):
            return "incorrect", "Refusal did not clearly state that the documents do not contain the answer"
        return "correct_refusal", ""

    if not answered:
        return "wrong_refusal", "Refused even though the answer is present in the policy corpus"
    if not citations:
        return "incorrect", "Answered without at least one citation"

    locators: list[str] = []
    invalid_quotes: list[str] = []
    for citation in citations:
        if not isinstance(citation, dict) or not {"doc_id", "section", "quote"}.issubset(citation):
            invalid_quotes.append("malformed citation object")
            continue
        doc_id = str(citation["doc_id"])
        section = str(citation["section"])
        quote = str(citation["quote"])
        locators.append(f"{doc_id}#{section}")
        if not citation_quote_is_valid(doc_id, quote):
            invalid_quotes.append(f"{doc_id}#{section}")

    normalized_answer = normalize_text(answer)
    missing_terms = [term for term in expected.terms if normalize_text(term) not in normalized_answer]
    missing_locators = sorted(expected.locators - set(locators))

    if invalid_quotes:
        return "incorrect", "Citation quote is not an exact source substring: " + ", ".join(invalid_quotes)
    if len(missing_terms) == len(expected.terms) and expected.terms:
        return "incorrect", "Answer omitted all expected policy facts: " + ", ".join(missing_terms)
    if missing_terms or missing_locators:
        details = []
        if missing_terms:
            details.append("missing facts: " + ", ".join(missing_terms))
        if missing_locators:
            details.append("missing source sections: " + ", ".join(missing_locators))
        return "partially_correct", "; ".join(details)
    return "correct", ""


def main() -> int:
    with QUESTIONS_CSV.open(newline="", encoding="utf-8") as handle:
        questions = list(csv.DictReader(handle))

    process, port = start_service()
    url = f"http://127.0.0.1:{port}/ask"
    results: list[dict[str, str]] = []
    try:
        for row in questions:
            response = post_json(url, {"question": row["question"]})
            outcome, notes = grade(row, response)
            citations = response.get("citations", [])
            locators = unique_preserving_order(
                f"{c.get('doc_id', '')}#{c.get('section', '')}"
                for c in citations
                if isinstance(c, dict)
            )
            results.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "answered": "true" if response.get("answered") else "false",
                    "answer": str(response.get("answer", "")),
                    "citations": ";".join(locators),
                    "outcome": outcome,
                    "notes": notes,
                }
            )
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)

    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)

    correct_answers = sum(result["outcome"] == "correct" for result in results)
    correct_refusals = sum(result["outcome"] == "correct_refusal" for result in results)
    failures = len(results) - correct_answers - correct_refusals
    breakdown: dict[str, int] = {}
    for result in results:
        breakdown[result["outcome"]] = breakdown.get(result["outcome"], 0) + 1

    print(f"Wrote {RESULTS_CSV.relative_to(ROOT)} with {len(results)} rows")
    print(f"Correct answers: {correct_answers}")
    print(f"Correct refusals: {correct_refusals}")
    print(f"Failures: {failures}")
    print("Outcome breakdown: " + ", ".join(f"{key}={value}" for key, value in sorted(breakdown.items())))
    for result in results:
        if result["notes"]:
            print(f"  id {result['id']} [{result['outcome']}]: {result['notes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
