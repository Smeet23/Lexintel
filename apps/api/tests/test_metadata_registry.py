import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lexintel_ingest.metadata import REGISTRY, bind_schema, resolve_fields
from lexintel_ingest.native_pdf import Page
from lexintel_ingest.pipeline import parse_document
from lexintel_ingest.structure import classify, extract_metadata


class RegistryTests(unittest.TestCase):
    def test_every_schema_resolves_unique_common_fields(self):
        for key in REGISTRY:
            with self.subTest(key=key):
                fields = resolve_fields(key)
                names = [field.key for field in fields]
                self.assertEqual(len(names), len(set(names)))
                self.assertIn("title", names)
                self.assertTrue(all(field.evidence_required for field in fields))

    def test_subtype_inherits_contract_fields(self):
        fields = {field.key for field in resolve_fields("lease")}
        self.assertTrue({"title", "governing_law", "monthly_rent"} <= fields)
        self.assertNotIn("monthly_rent", {field.key for field in resolve_fields("nda")})

    def test_legacy_output_preserved_and_unsearched_fields_explicit(self):
        text = "SERVICES AGREEMENT\nEffective Date: February 1, 2025\n"
        page = Page(1, None, (0, 0, 0, 0), 0, "text_layer", text, (None,) * len(text))
        profile = extract_metadata(classify([page], []), [page])
        existing = dict(profile["metadata"])
        bind_schema(profile)
        self.assertEqual(profile["metadata_schema"], {"key": "agreement", "version": 1, "family": "contract"})
        self.assertEqual(profile["type"], "agreement")
        for key, value in existing.items():
            self.assertEqual(profile["metadata"][key], value)
        self.assertEqual(profile["metadata"]["obligations"]["status"], "not_evaluated")
        self.assertEqual(profile["metadata"]["governing_law"]["status"], "not_found")
        self.assertEqual(profile["metadata"]["effective_date"]["value"], "2025-02-01")

    def test_unknown_uses_common_contract_without_guessing(self):
        profile = bind_schema({"type": "unknown", "metadata": {}})
        self.assertEqual(profile["metadata_schema"]["family"], "other")
        self.assertNotIn("decision_date", profile["metadata"])
        self.assertEqual(profile["metadata"]["title"]["status"], "not_evaluated")

    def test_text_pipeline_emits_versioned_schema_and_preserves_evidence(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "contract.txt"
            source.write_text("SERVICES AGREEMENT\nEffective Date: February 1, 2025\n1. Services must be provided.\n")
            artifact = parse_document(source, "txt", root / "parsed")
        profile = artifact["profile"]
        self.assertEqual(profile["metadata_schema"]["key"], "agreement")
        self.assertEqual(profile["metadata"]["obligations"]["status"], "not_evaluated")
        field = profile["metadata"]["effective_date"]
        self.assertEqual(field["value"], "2025-02-01")
        for span in field["sources"]:
            page = artifact["pages"][span["page_number"] - 1]
            self.assertEqual(page["text"][span["start"]:span["end"]], span["text"])
        self.assertTrue(artifact["chunks"])
