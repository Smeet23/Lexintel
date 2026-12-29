"""Metadata extraction through the worker and API against a disposable PostgreSQL database."""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from lexintel import config
from lexintel.db import connection
from lexintel.db.migrate import migration_files
from lexintel.http.app import app
from lexintel.ingestion.worker import run_once
from lexintel.metadata import resolve_fields

NOTICE = b"""R. K. MEHTA
Advocate
Date: 05.06.2024
To,
Shri Prakash Desai
Subject: Legal notice under Section 138 of the Negotiable Instruments Act, 1881
Under instructions from my client, Mr. Arvind Shah, residing at Surat, I hereby serve you this notice.
You are hereby called upon to pay the sum of Rs. 2,50,000/- within 15 days of receipt of this notice.
"""
MINUTES = b"""Minutes of the managing committee meeting held on 3 May 2024.
The committee approved the repainting of the building.
The secretary will write to the contractor.
"""


class ScriptedModel:
    """Stands in for the Codex service. Replies are a queue, or (marker, reply) pairs answered in order
    for prompts that contain the marker, so the result does not depend on which document runs first."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def complete(self, prompt, schema):
        self.calls += 1
        if isinstance(self.replies[0], tuple):
            index = next(i for i, (marker, _) in enumerate(self.replies) if marker in prompt)
            reply = self.replies.pop(index)[1]
        else:
            reply = self.replies.pop(0)
        if reply == "empty":
            return {key: [] for key in schema["properties"]}
        return reply


@unittest.skipUnless(os.getenv("LEXINTEL_INTEGRATION_TESTS") == "1", "requires a dedicated PostgreSQL database")
class MetadataIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.api = TestClient(app)
        self.matter_ids = []

    def tearDown(self):
        for matter_id in self.matter_ids:
            self.api.delete(f"/matters/{matter_id}")
        self.api.close()

    def _matter(self, files):
        response = self.api.post(
            "/matters", data={"name": "Metadata fixture"}, files=[("files", (name, content)) for name, content in files]
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.matter_ids.append(response.json()["id"])
        return response.json()["id"]

    def _documents(self, matter_id, **filters):
        response = self.api.get(f"/matters/{matter_id}/documents", params=filters)
        response.raise_for_status()
        return {doc["name"]: doc for doc in response.json()}

    def _process(self, model):
        with patch("lexintel.metadata.extractor.default_model", return_value=model):
            while run_once():
                pass

    def test_worker_extracts_and_api_serves_corrects_and_filters(self):
        amount_quote = {
            "value": "Rs. 2,50,000/-",
            "role": "",
            "quote": "pay the sum of Rs. 2,50,000/-",
            "passage": "P1",
        }
        notice_reply = {
            field.key: [] for field in resolve_fields("legal_notice") if field.key not in {"document_date", "language"}
        }
        notice_reply["amount_demanded"] = [amount_quote]
        notice_reply["parties"] = [
            {"value": "Mr. Arvind Shah", "role": "sender", "quote": "my client, Mr. Arvind Shah", "passage": "P1"},
            {"value": "Shri Prakash Desai", "role": "recipient", "quote": "Shri Prakash Desai", "passage": "P1"},
        ]
        # Rules are sure about the notice; the minutes need a model classification, which here is refused
        # for lack of a verifiable quote, followed by an empty extraction for the unknown schema.
        model = ScriptedModel(
            [
                ("Arvind Shah", notice_reply),
                ("managing committee", {"type": "judgment", "subtype": "", "quote": "IN THE HIGH COURT"}),
                ("managing committee", "empty"),
            ]
        )
        matter = self._matter([("notice.txt", NOTICE), ("minutes.txt", MINUTES)])
        self._process(model)
        documents = self._documents(matter)
        notice, minutes = documents["notice.txt"], documents["minutes.txt"]
        self.assertEqual(notice["ingestion_status"], "ready")
        self.assertEqual(notice["document_type"], "legal_notice")
        self.assertEqual(notice["document_date"], "2024-06-05")
        self.assertEqual(notice["extraction_status"], "complete")
        self.assertEqual(minutes["document_type"], "unknown")

        view = self.api.get(f"/matters/{matter}/documents/{notice['id']}/metadata").json()
        self.assertEqual(view["values"]["amount_demanded"]["value"], {"amount": 250000, "currency": "INR"})
        self.assertEqual(view["values"]["parties"]["method"], "model")
        self.assertEqual(view["schema"]["key"], "legal_notice")
        self.assertNotIn("pages", view)

        # Filters by type, date and party.
        self.assertEqual(set(self._documents(matter, type="legal_notice")), {"notice.txt"})
        self.assertEqual(set(self._documents(matter, date_from="2024-06-01", date_to="2024-06-30")), {"notice.txt"})
        self.assertEqual(set(self._documents(matter, date_from="2024-07-01")), set())
        self.assertEqual(set(self._documents(matter, party="arvind")), {"notice.txt"})
        self.assertEqual(self.api.get(f"/matters/{matter}/documents", params={"date_from": "June"}).status_code, 422)

        # A field correction keeps the search passages in place.
        with connection() as conn:
            chunks_before = conn.execute(
                "SELECT count(*) AS n FROM lexical_passages WHERE document_id = %s", (notice["id"],)
            ).fetchone()["n"]
        response = self.api.patch(
            f"/matters/{matter}/documents/{notice['id']}/metadata", json={"fields": {"notice_date": "2024-06-06"}}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["values"]["notice_date"]["method"], "user")
        self.assertEqual(response.json()["values"]["notice_date"]["previous"]["value"], "2024-06-05")
        self.assertEqual(self._documents(matter)["notice.txt"]["ingestion_status"], "ready")
        with connection() as conn:
            self.assertEqual(
                conn.execute(
                    "SELECT count(*) AS n FROM lexical_passages WHERE document_id = %s", (notice["id"],)
                ).fetchone()["n"],
                chunks_before,
            )
        bad = self.api.patch(
            f"/matters/{matter}/documents/{notice['id']}/metadata", json={"fields": {"notice_date": "soon"}}
        )
        self.assertEqual(bad.status_code, 422)

        # A type correction rebuilds the document in place; the document stays ready and searchable.
        with config.override(answer_url=""):
            response = self.api.patch(
                f"/matters/{matter}/documents/{minutes['id']}/metadata",
                json={"type": "correspondence", "subtype": "letter"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["classification"]["method"], "user")
        minutes = self._documents(matter)["minutes.txt"]
        self.assertEqual(
            (minutes["document_type"], minutes["document_subtype"], minutes["ingestion_status"]),
            ("correspondence", "letter", "ready"),
        )

        # Re-running extraction in the background uses the model and keeps the user's date.
        rerun_reply = {
            field.key: []
            for field in resolve_fields("legal_notice")
            if field.key not in {"document_date", "language", "notice_date"}
        }
        rerun_reply["response_deadline"] = [
            {"value": "15 days of receipt", "role": "", "quote": "within 15 days of receipt", "passage": "P1"}
        ]
        rerun_model = ScriptedModel([rerun_reply])
        with (
            config.override(answer_url="http://model", metadata_model=True),
            patch("lexintel.metadata.extractor.default_model", return_value=rerun_model),
        ):
            response = self.api.post(f"/matters/{matter}/documents/{notice['id']}/metadata/rerun")
            self.assertEqual(response.status_code, 202, response.text)
            # The job row is the queue: a second request is refused, and the worker runs the extraction.
            self.assertEqual(self._documents(matter)["notice.txt"]["ingestion_status"], "extract_queued")
            again = self.api.post(f"/matters/{matter}/documents/{notice['id']}/metadata/rerun")
            self.assertEqual(again.status_code, 409)
            while run_once():
                pass
        self.assertEqual(self._documents(matter)["notice.txt"]["ingestion_status"], "ready")
        view = self.api.get(f"/matters/{matter}/documents/{notice['id']}/metadata").json()
        self.assertEqual(view["extraction"]["status"], "complete")
        self.assertEqual(view["values"]["notice_date"]["value"], "2024-06-06")
        self.assertEqual(rerun_model.calls, 1)

        schemas = self.api.get("/schemas").json()
        self.assertIn("legal_notice", {schema["key"] for schema in schemas})

    def _extraction(self, matter):
        document = self._documents(matter)["minutes.txt"]
        return document["ingestion_status"], document["extraction_status"]

    def test_model_reclassification_is_saved_and_searchable(self):
        reply = {"type": "correspondence", "subtype": "", "quote": "Minutes of the managing committee"}
        matter = self._matter([("minutes.txt", MINUTES)])
        self._process(ScriptedModel([reply, "empty"]))
        document = self._documents(matter)["minutes.txt"]
        self.assertEqual(document["document_type"], "correspondence")
        self.assertEqual(document["classification_method"], "model")
        self.assertEqual(self._extraction(matter), ("ready", "complete"))
        with connection() as conn:
            passages = conn.execute(
                "SELECT count(*) AS n FROM lexical_passages WHERE document_id = %s", (document["id"],)
            ).fetchone()["n"]
        self.assertEqual(passages, document["chunk_count"])

    def test_finished_jobs_never_leave_extraction_running(self):
        matter = self._matter([("minutes.txt", MINUTES)])
        self._process(ScriptedModel(["empty", "empty"]))
        document_id = self._documents(matter)["minutes.txt"]["id"]

        def stall(job):
            with connection() as conn:
                conn.execute(
                    """UPDATE parsed_documents SET artifact =
                       jsonb_set(artifact, '{profile,extraction,status}', '"running"') WHERE document_id = %s""",
                    (document_id,),
                )
                conn.execute(f"UPDATE ingestion_jobs SET {job} WHERE document_id = %s", (document_id,))

        # The worker died on its last attempt; then a published document's job was queued again.
        dead = (
            "status = 'extracting', attempts = 3, lease_token = gen_random_uuid(), lease_until = now() - interval '1s'"
        )
        for job in (dead, "status = 'retrying', attempts = 1, available_at = now()"):
            with self.subTest(job):
                stall(job)
                while run_once():
                    pass
                self.assertEqual(self._extraction(matter), ("ready", "partial"))

        # Documents already stuck are repaired by the migration; one still being extracted is left alone.
        repair = next(path for path in migration_files() if path.stem == "0005_clear_stale_extractions").read_text()
        for status, expected in (("ready", "partial"), ("extract_queued", "running")):
            with self.subTest(status):
                stall(f"status = '{status}', available_at = now() + interval '1 hour'")
                with connection() as conn:
                    conn.execute(repair)
                self.assertEqual(self._extraction(matter), (status, expected))


if __name__ == "__main__":
    unittest.main()
