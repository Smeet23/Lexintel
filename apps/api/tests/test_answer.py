import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import httpx
from benchmarks.answer_eval import fact_supported, score, summarize

from lexintel.chat import generation, queries, service
from lexintel.chat.grounding import ABSTENTION, build_prompt, parse_output, render, verify


def passage(text, name):
    return {
        "document_name": name,
        "page_label": "2",
        "content": text,
        "chunk_id": name + ":0",
        "document_id": name,
        "source_spans": [{"page_number": 2, "text": text, "start": 100}],
    }


SETTINGS = SimpleNamespace(answer_url="http://local", answer_timeout=60)


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.passages = [
            passage("The fee is exactly fifty dollars.", "fee"),
            passage("Before: The “approved payment” is\n  ninety dollars.", "payment"),
        ]

    def claim(self, quote, citations=(1,), text="The fee is fifty dollars."):
        return {"text": text, "citations": list(citations), "quote": quote}

    def result(self, *claims, answerable=True):
        return verify({"answerable": answerable, "claims": list(claims)}, self.passages)

    def test_prompt(self):
        prompt = build_prompt("How much?", self.passages)
        self.assertIn("[1] fee (page 2)", prompt[1]["content"])
        self.assertIn("[2] payment (page 2)", prompt[1]["content"])
        self.assertIn("How much?", prompt[1]["content"])

    def test_parse(self):
        raw = '{"answerable": false, "claims": []}'
        for wrapper in (raw, f"left ```json\n{raw}\n``` right", f'<think>{{"ignored": true}}</think> {raw}'):
            self.assertEqual(parse_output(wrapper), {"answerable": False, "claims": []})
        with self.assertRaises(ValueError):
            parse_output("garbage")

    def test_exact_and_normalized_quote(self):
        result = self.result(
            self.claim("The fee is exactly fifty dollars."),
            self.claim('THE "approved payment" is ninety dollars.', [2]),
        )
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.verification["claims_verified"], 2)
        citation = result.citations[1]
        self.assertEqual(
            (citation["page_number"], citation["start"], citation["end"]), (2, 8, len(self.passages[1]["content"]))
        )

    def test_rejections(self):
        for claim in (
            self.claim("The fee totals fifty dollars."),
            self.claim("The fee is exactly fifty dollars.", [9]),
            self.claim("The fee is exactly fifty dollars.", [2]),
            self.claim("The fee"),
            self.claim("The fee is exactly fifty dollars.", [True]),
        ):
            result = self.result(claim)
            self.assertEqual(result.status, "unsupported")
            self.assertEqual(result.verification["claims_dropped"], 1)
            self.assertEqual(render(result), ABSTENTION)

    def test_outcomes_and_markers(self):
        result = self.result(
            self.claim("approved payment” is ninety dollars.", [2], "Payment."),
            self.claim("The fee is exactly fifty dollars.", [1], "Fee."),
            self.claim("not present"),
        )
        self.assertEqual(render(result), "Payment. [1] Fee. [2]")
        self.assertEqual([c["marker"] for c in result.citations], [1, 2])
        self.assertEqual(result.verification, {"claims_total": 3, "claims_verified": 2, "claims_dropped": 1})
        self.assertEqual(render(self.result()), ABSTENTION)
        self.assertEqual(
            self.result(self.claim("The fee is exactly fifty dollars."), answerable=False).status, "abstained"
        )
        self.assertEqual(verify({}, self.passages).status, "error")

    def test_abstention_without_claims_key(self):
        self.assertEqual(verify({"answerable": False}, []).status, "abstained")

    def test_pdf_spacing_and_control_characters(self):
        passage = {
            "chunk_id": "d:0",
            "document_id": "d",
            "document_name": "j.pdf",
            "page_label": "2",
            "content": "imposed on the 2 nd appellant was reduced; the de\x02claring code",
            "source_spans": [
                {
                    "page_number": 2,
                    "start": 0,
                    "end": 60,
                    "text": "imposed on the 2 nd appellant was reduced; the de\x02claring code",
                }
            ],
        }
        result = verify(
            {
                "answerable": True,
                "claims": [
                    {"text": "Reduced.", "citations": [1], "quote": "imposed on the 2nd appellant was reduced"},
                    {"text": "Code.", "citations": [1], "quote": "the declaring code is"},
                ],
            },
            [passage],
        )
        self.assertEqual(result.verification["claims_verified"], 1)
        self.assertEqual((result.citations[0]["page_number"], result.citations[0]["start"]), (2, 0))
        self.assertEqual(result.citations[0]["end"], len("imposed on the 2 nd appellant was reduced"))

    def test_ambiguous_location(self):
        self.passages[0]["source_spans"] *= 2
        result = self.result(self.claim("The fee is exactly fifty dollars."))
        self.assertIsNone(result.citations[0]["start"])

    def test_chat_fallback(self):
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = {"id": uuid4()}
        with (
            patch.object(service, "connection") as connection,
            patch.object(service, "search_passages", return_value=([{}], "bm25")),
            patch.object(service, "serialize_source", return_value=self.passages[0]),
            patch.object(service, "settings", SETTINGS),
            patch.object(generation, "settings", SETTINGS),
            patch.object(generation.httpx.Client, "post", side_effect=httpx.ConnectError("unreachable")),
        ):
            connection.return_value.__enter__.return_value = conn
            body = service.ask(uuid4(), "How much?")
        self.assertEqual(body["answer_status"], "error")
        self.assertEqual(body["answer"], "1 matching passage from this matter.")
        self.assertEqual(body["sources"], self.passages[:1])
        self.assertEqual(body["tokens_used"], 0)

    def test_chat_generation_and_saved_citations(self):
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = {"id": uuid4()}
        payload = {
            "text": json.dumps({"answerable": True, "claims": [self.claim("The fee is exactly fifty dollars.")]}),
            "model": "local-test",
            "prompt_tokens": 100,
            "completion_tokens": 20,
        }
        response = httpx.Response(200, json=payload, request=httpx.Request("POST", "http://local/generate"))
        with (
            patch.object(service, "connection") as connection,
            patch.object(service, "search_passages", return_value=([{}], "bm25")),
            patch.object(service, "serialize_source", return_value=self.passages[0]),
            patch.object(service, "settings", SETTINGS),
            patch.object(generation, "settings", SETTINGS),
            patch.object(generation.httpx.Client, "post", return_value=response),
        ):
            connection.return_value.__enter__.return_value = conn
            body = service.ask(uuid4(), "How much?")
        self.assertEqual(body["answer_status"], "answered")
        self.assertEqual(body["answer"], "The fee is fifty dollars. [1]")
        self.assertEqual((body["model"], body["tokens_used"], body["local_tokens"]), ("local-test", 0, 120))
        stored = conn.execute.call_args.args[1][-1].obj
        restored = queries.restore_query({"citations": stored})
        self.assertEqual(restored["citations"], body["sources"])
        self.assertEqual(restored["verified_citations"], body["citations"])
        self.assertEqual(restored["answer_status"], "answered")
        self.assertEqual(queries.restore_query({"citations": body["sources"]})["citations"], body["sources"])


class FactTests(unittest.TestCase):
    def test_overlap(self):
        self.assertTrue(fact_supported("The “fee” is fifty dollars", 'THE "fee" is\n fifty dollars'))
        self.assertTrue(fact_supported("abcdefghij", "zzabcdefzz"))
        self.assertTrue(fact_supported("abc", "xxabcxx"))
        self.assertFalse(fact_supported("abcdefghij", "zzabcdezz"))
        self.assertFalse(fact_supported("abcdefghij", ""))

    def test_score_separates_retrieval_from_generation(self):
        item = {
            "id": "1",
            "matter": "heldout",
            "question": "How much?",
            "answerable": True,
            "required_facts": [{"fact": "Fee", "evidence": "exactly fifty dollars"}],
        }
        response = {
            "answer_status": "unsupported",
            "citations": [],
            "sources": [{"content": "The fee is exactly fifty dollars."}],
            "local_tokens": 20,
            "verification": {"claims_total": 1, "claims_verified": 0, "claims_dropped": 1},
        }
        row = score(item, response, 0.5)
        self.assertTrue(row["false_abstention"])
        self.assertTrue(row["facts"][0]["retrieved"])
        self.assertFalse(row["facts"][0]["supported"])
        totals = summarize([row])
        self.assertEqual(totals["Fact support"], "0/1")
        self.assertEqual(totals["Evidence retrieved"], "1/1")
        self.assertEqual(totals["Citation validity"], "0/1")
