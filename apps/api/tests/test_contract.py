"""Every JSON route answers real data without breaking its declared response model.

FastAPI validates each response against the route's model; the models forbid undeclared fields, so a
field the code returns but the contract does not describe (or a wrong type) surfaces here as a 500.
"""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from lexintel.http.app import app
from lexintel.ingestion.worker import run_once
from test_integration import AGREEMENT


@unittest.skipUnless(os.getenv("LEXINTEL_INTEGRATION_TESTS") == "1", "requires a dedicated PostgreSQL database")
class ContractTests(unittest.TestCase):
    def setUp(self):
        self.api = TestClient(app, raise_server_exceptions=True)
        response = self.api.post(
            "/matters", data={"name": "Contract fixture"}, files=[("files", ("msa.txt", AGREEMENT))]
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.matter = response.json()["id"]
        with (
            patch("lexintel.ingestion.worker.embedding_key", return_value=""),
            patch("lexintel.metadata.extractor.default_model", return_value=None),
        ):
            # No embedding key: documents parse and wait for indexing, so cancel and retry both apply.
            while run_once():
                pass

    def tearDown(self):
        self.api.delete(f"/matters/{self.matter}")
        self.api.close()

    def ok(self, method, url, **kwargs):
        response = self.api.request(method, url, **kwargs)
        self.assertLess(response.status_code, 300, f"{method} {url}: {response.text}")
        return response.json()

    def test_every_json_route_matches_its_model(self):
        matter = f"/matters/{self.matter}"
        self.ok("GET", "/health")
        self.ok("GET", "/matters")
        self.ok("GET", matter)
        self.ok("GET", f"{matter}/status")
        documents = self.ok("GET", f"{matter}/documents")
        self.assertEqual(documents[0]["ingestion_status"], "awaiting_index")
        document = f"{matter}/documents/{documents[0]['id']}"
        self.ok("GET", f"{matter}/documents", params={"type": "agreement", "date_from": "2000-01-01", "party": "a"})
        self.ok("GET", document)
        self.ok("GET", f"{document}/artifact")
        self.ok("GET", f"{matter}/chunks")
        self.ok("GET", f"{matter}/chunks", params={"document_id": documents[0]["id"]})
        schemas = self.ok("GET", "/schemas")
        self.ok("GET", f"/schemas/{schemas[0]['key']}")
        view = self.ok("GET", f"{document}/metadata")
        self.ok("PATCH", f"{document}/metadata", json={"fields": {"title": "Corrected title"}})
        self.assertEqual(view["type"], self.ok("GET", f"{document}/metadata")["type"])

        answer = self.ok("POST", f"{matter}/ask", json={"question": "What is the payment term?"})
        conversation = answer["conversation_id"]
        self.ok("POST", f"{matter}/ask", json={"question": "Who are the parties?", "conversation_id": conversation})
        self.ok("GET", f"{matter}/conversations")
        self.ok("GET", f"{matter}/conversations/{conversation}")
        created = self.ok("POST", f"{matter}/conversations")
        self.ok("DELETE", f"{matter}/conversations/{created['id']}")
        history = self.ok("GET", f"{matter}/queries")
        self.ok("DELETE", f"{matter}/queries/{history[0]['id']}")
        self.ok("DELETE", f"{matter}/queries")
        self.ok("POST", f"{matter}/cancel")
        self.ok("POST", f"{document}/retry")
        uploaded = self.ok(
            "POST", f"{matter}/documents", files={"file": ("note.txt", b"A short note about the matter.")}
        )
        self.ok("DELETE", f"{matter}/documents/{uploaded['id']}")
