"""Contract tests for the live HTTP service."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from policy_qa.api import create_server

ROOT = Path(__file__).resolve().parents[1]
POLICIES_DIR = ROOT / "policies"


class ServiceContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0, policies_dir=POLICIES_DIR)
        cls.port = int(cls.server.server_address[1])
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, method: str, path: str, payload: object | bytes | None = None):
        data: bytes | None
        if isinstance(payload, bytes):
            data = payload
        elif payload is None:
            data = None
        else:
            data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, dict(response.headers), json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), json.loads(error.read().decode("utf-8"))

    def test_health(self) -> None:
        status, headers, body = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", "").startswith("application/json"))
        self.assertEqual(body, {"status": "ok"})

    def test_answered_question_contract(self) -> None:
        question = "How much paternity leave do I get?"
        status, headers, body = self.request("POST", "/ask", {"question": question})
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", "").startswith("application/json"))
        self.assertEqual(set(body), {"question", "answered", "answer", "citations"})
        self.assertEqual(body["question"], question)
        self.assertIs(body["answered"], True)
        self.assertIn("10 working days", body["answer"])
        self.assertGreaterEqual(len(body["citations"]), 1)
        citation = body["citations"][0]
        self.assertEqual(set(citation), {"doc_id", "section", "quote"})
        source = (POLICIES_DIR / f"{citation['doc_id']}.md").read_text(encoding="utf-8")
        self.assertIn(citation["quote"], source)
        self.assertEqual(citation["section"], "2")

    def test_refusal_contract(self) -> None:
        status, _, body = self.request("POST", "/ask", {"question": "Can I bring my dog to the office?"})
        self.assertEqual(status, 200)
        self.assertIs(body["answered"], False)
        self.assertEqual(body["answer"], "The policy documents do not contain information about this.")
        self.assertEqual(body["citations"], [])

    def test_validation_errors(self) -> None:
        cases = [
            {},
            {"question": ""},
            {"question": "   "},
            {"question": 42},
            {"question": "x" * 1001},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                status, _, body = self.request("POST", "/ask", payload)
                self.assertIn(status, (400, 422))
                self.assertEqual(set(body), {"error"})
                self.assertIsInstance(body["error"], str)

        status, _, body = self.request("POST", "/ask", b"{not-json")
        self.assertIn(status, (400, 422))
        self.assertEqual(set(body), {"error"})

    def test_internal_failure_is_not_a_refusal(self) -> None:
        with patch.object(self.server.engine, "answer", side_effect=RuntimeError("boom")):
            status, _, body = self.request("POST", "/ask", {"question": "How much paternity leave do I get?"})
        self.assertEqual(status, 500)
        self.assertEqual(set(body), {"error"})


if __name__ == "__main__":
    unittest.main()
