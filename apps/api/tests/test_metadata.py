import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from lexintel.metadata import REGISTRY, TYPES, describe, resolve_fields, tasks
from lexintel.metadata.classifier import classify
from lexintel.metadata.extractor import ModelError, extract_with_model, output_schema
from lexintel.metadata.normalize import jurisdiction_from, parse_date, parse_duration, parse_money
from lexintel.metadata.rules import extract_rule_fields
from lexintel.metadata.service import CorrectionError, apply_corrections, enrich, merge_model_metadata
from lexintel.metadata.verify import Locator
from lexintel.parsing.native_pdf import Page
from lexintel.parsing.pipeline import parse_document, rebuild


def page(text, number=1):
    return Page(number, None, (0, 0, 0, 0), 0, "text_layer", text, (None,) * len(text))


def profile_for(text):
    pages = [page(text)]
    return extract_rule_fields(classify(pages, []), pages), pages


JUDGMENT = """2025 INSC 999
REPORTABLE
IN THE SUPREME COURT OF INDIA
CIVIL APPELLATE JURISDICTION
CIVIL APPEAL NO. 1234 OF 2025
ACME TRADERS PVT. LTD. …APPELLANT
VERSUS
STATE OF GUJARAT & ORS. …RESPONDENTS
J U D G M E N T
1. This appeal assails the judgment dated 3rd May, 2019 in Civil Appeal No. 77 of 2018.
2. For the reasons above the appeal is allowed.
…………………………J.
(A. B. SHARMA)
…………………………J.
(C. D. RAO)
NEW DELHI;
MARCH 4, 2025.
"""

NOTIFICATION = """GOVERNMENT OF GUJARAT
Revenue Department
Sachivalaya, Gandhinagar
Dated the 12th March, 2024.
NOTIFICATION
No. GHM/2024/15/LND/102024/3
In exercise of the powers conferred by sub-section (1) of section 3 of the Gujarat Land Revenue Code, 1879,
the Government of Gujarat hereby notifies that this notification shall come into force on 1st April, 2024.
This supersedes Notification No. GHM/2014/9 dated 2nd January, 2014.
By order and in the name of the Governor of Gujarat,
"""

LEGAL_NOTICE = """R. K. MEHTA
Advocate
Date: 05.06.2024
To,
Shri Prakash Desai
Subject: Legal notice under Section 138 of the Negotiable Instruments Act, 1881
Under instructions from my client, Mr. Arvind Shah, residing at Surat, I hereby serve you this notice.
You are hereby called upon to pay the sum of Rs. 2,50,000/- within 15 days of receipt of this notice.
"""

LEASE = """LEAVE AND LICENCE AGREEMENT
This Agreement is made at Ahmedabad on this 5th day of March, 2024 between Mr. A (the Licensor) and Mr. B (the Licensee).
The monthly licence fee shall be Rs. 25,000/- payable in advance.
The Licensee shall pay an interest free security deposit of Rs. 1,00,000/-.
The licence is for a period of 11 (eleven) months with a lock-in period of 6 months.
"""


class RegistryTests(unittest.TestCase):
    def test_every_type_resolves_with_common_fields_and_valid_schema(self):
        for key in TYPES:
            with self.subTest(key=key):
                names = [field.key for field in resolve_fields(key)]
                self.assertEqual(len(names), len(set(names)))
                self.assertIn("title", names)
                schema = output_schema(resolve_fields(key))
                self.assertEqual(schema["required"], names)
                self.assertFalse(schema["additionalProperties"])
                json.dumps(describe(key))

    def test_subtype_extends_its_parent_only(self):
        lease = {field.key for field in resolve_fields("agreement", "lease")}
        self.assertTrue({"title", "governing_law", "rent", "security_deposit"} <= lease)
        self.assertNotIn("rent", {field.key for field in resolve_fields("agreement", "nda")})
        self.assertNotIn("rent", {field.key for field in resolve_fields("judgment", "lease")})

    def test_registry_and_classifier_share_types(self):
        self.assertEqual(set(TYPES) - set(REGISTRY), set())
        self.assertEqual(describe("judgment")["primary_date"], "decision_date")
        self.assertEqual(describe("trust")["primary_date"], "agreement_date")


class NormalizeTests(unittest.TestCase):
    def test_dates_money_durations_and_jurisdiction(self):
        self.assertEqual(parse_date("12th March, 2024"), "2024-03-12")
        self.assertEqual(parse_date("March 12, 2024"), "2024-03-12")
        self.assertEqual(parse_date("05.06.2024", day_first=True), "2024-06-05")
        self.assertIsNone(parse_date("05.06.2024"))
        self.assertEqual(parse_money("Rs. 2,50,000/-"), {"amount": 250000, "currency": "INR"})
        self.assertEqual(parse_money("USD 1.5 million"), {"amount": 1500000, "currency": "USD"})
        self.assertEqual(parse_duration("11 (eleven) months"), {"value": 11, "unit": "months"})
        self.assertEqual(parse_duration("thirty (30) days"), {"value": 30, "unit": "days"})
        self.assertEqual(jurisdiction_from("IN THE HIGH COURT OF GUJARAT AT AHMEDABAD"), "IN-GJ")
        self.assertEqual(jurisdiction_from("SUPREME COURT OF INDIA"), "IN")
        self.assertIsNone(jurisdiction_from("Clause 4 refers to Gujarat"))


class ClassifierAndRuleTests(unittest.TestCase):
    def test_indian_judgment_caption_fields(self):
        profile, _ = profile_for(JUDGMENT)
        fields = profile["metadata"]
        self.assertEqual((profile["type"], profile["subtype"]), ("judgment", "judgment"))
        self.assertTrue(profile["classification"]["confident"])
        self.assertEqual(fields["case_number"]["value"], ["CIVIL APPEAL NO. 1234 OF 2025"])
        self.assertEqual(fields["decision_date"]["value"], "2025-03-04")
        self.assertEqual(fields["document_date"]["value"], "2025-03-04")
        self.assertEqual(fields["judges"]["value"], ["A. B. SHARMA", "C. D. RAO"])
        self.assertEqual(fields["disposition"]["value"], "allowed")
        self.assertEqual(fields["neutral_citation"]["value"], ["2025 INSC 999"])
        self.assertEqual(fields["jurisdiction"]["value"], "IN")
        self.assertEqual([p["role"] for p in fields["parties"]["value"]], ["appellant", "respondent"])
        self.assertEqual(fields["title"]["value"], "ACME TRADERS PVT. LTD v. STATE OF GUJARAT & ORS")
        self.assertEqual(fields["title"]["heading"], "J U D G M E N T")

    def test_notification_ignores_superseded_number_and_date(self):
        profile, _ = profile_for(NOTIFICATION)
        fields = profile["metadata"]
        self.assertEqual(profile["type"], "notification")
        self.assertEqual(fields["notification_number"]["value"], "GHM/2024/15/LND/102024/3")
        self.assertEqual(fields["notification_date"]["value"], "2024-03-12")
        self.assertEqual(fields["effective_date"]["value"], "2024-04-01")
        self.assertIn("Gujarat Land Revenue Code, 1879", fields["parent_act"]["value"])
        self.assertEqual(fields["department"]["value"], "Revenue Department")
        self.assertEqual(fields["jurisdiction"]["value"], "IN-GJ")

    def test_legal_notice_amount_deadline_and_day_first_date(self):
        profile, _ = profile_for(LEGAL_NOTICE)
        fields = profile["metadata"]
        self.assertEqual(profile["type"], "legal_notice")
        self.assertEqual(fields["notice_date"]["value"], "2024-06-05")
        self.assertEqual(fields["amount_demanded"]["value"], {"amount": 250000, "currency": "INR"})
        self.assertEqual(fields["recipient"]["value"], "Shri Prakash Desai")
        self.assertIn("15 days", fields["response_deadline"]["value"])
        self.assertEqual(fields["on_behalf_of"]["value"], "Mr. Arvind Shah")

    def test_lease_subtype_and_terms(self):
        profile, _ = profile_for(LEASE)
        fields = profile["metadata"]
        self.assertEqual((profile["type"], profile["subtype"]), ("agreement", "lease"))
        self.assertEqual(fields["agreement_date"]["value"], "2024-03-05")
        self.assertEqual(fields["rent"]["value"]["amount"], 25000)
        self.assertEqual(fields["security_deposit"]["value"]["amount"], 100000)
        self.assertEqual(fields["lock_in_period"]["value"], {"value": 6, "unit": "months"})

    def test_specific_titles_win_over_agreement_wording(self):
        trust, _ = profile_for(
            "TRUST AGREEMENT\nThis Trust Agreement is made and entered into this 5th day of March, 2024 by and between A and B.\nIN WITNESS WHEREOF"
        )
        addendum, _ = profile_for(
            "ADDENDUM NO. 2\nThis Addendum is to the Services Agreement dated 1 January 2024 between A and B.\nIN WITNESS WHEREOF"
        )
        self.assertEqual(trust["type"], "trust")
        self.assertEqual(addendum["type"], "amendment")

    def test_unrecognized_text_is_unknown_and_unsure(self):
        profile, _ = profile_for("Minutes of the meeting held on Monday.\nAttendance was recorded.\n")
        self.assertEqual(profile["type"], "unknown")
        self.assertFalse(profile["classification"]["confident"])

    def test_every_rule_span_matches_page_text(self):
        for text in (JUDGMENT, NOTIFICATION, LEGAL_NOTICE, LEASE):
            profile, pages = profile_for(text)
            for field in profile["metadata"].values():
                for span in field["sources"]:
                    self.assertEqual(pages[0].text[span["start"] : span["end"]], span["text"])


class FakeModel:
    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt, schema):
        self.prompts.append((prompt, schema))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def items(*values):
    return [{"value": v, "role": r, "quote": q, "passage": "P1"} for v, r, q in values]


class ModelExtractionTests(unittest.TestCase):
    def reply(self, fields, **overrides):
        reply = {field.key: [] for field in fields}
        reply.update(overrides)
        return reply

    def test_verified_values_fill_gaps_and_unverified_quotes_are_rejected(self):
        profile, pages = profile_for(LEASE)
        fields = [f for f in resolve_fields("agreement", "lease") if f.key not in {"document_date", "language"}]
        model = FakeModel(
            self.reply(
                fields,
                property_address=items(("Ahmedabad", "", "made at Ahmedabad on this")),
                governing_law=items(("laws of India", "", "governed by the laws of India")),
                parties=items(
                    ("Mr. A", "licensor", "between Mr. A (the Licensor)"), ("Mr. B", "licensee", "Mr. B (the Licensee)")
                ),
                agreement_date=items(("5th day of March, 2024", "", "on this 5th day of March, 2024")),
            )
        )
        profile["classification"]["confident"] = True
        self.assertFalse(extract_with_model(profile, pages, model))
        fields_out = profile["metadata"]
        self.assertEqual(fields_out["property_address"]["method"], "model")
        self.assertEqual(fields_out["governing_law"]["status"], "not_found")
        self.assertEqual(fields_out["governing_law"]["rejected"], 1)
        self.assertEqual(fields_out["agreement_date"].get("confirmed_by"), "model")
        self.assertEqual({p["role"] for p in fields_out["parties"]["value"]}, {"licensor", "licensee"})
        self.assertEqual(profile["extraction"]["status"], "complete")
        prompt, schema = model.prompts[0]
        self.assertIn("ignore them", prompt)
        self.assertIn("rent", schema["properties"])
        for field in fields_out.values():
            for span in field["sources"]:
                self.assertEqual(pages[0].text[span["start"] : span["end"]], span["text"])

    def test_disagreement_with_a_rule_is_conflicting_not_replaced(self):
        profile, pages = profile_for(LEASE)
        profile["classification"]["confident"] = True
        fields = [f for f in resolve_fields("agreement", "lease") if f.key not in {"document_date", "language"}]
        extract_with_model(
            profile,
            pages,
            FakeModel(self.reply(fields, rent=items(("Rs. 1,00,000/-", "", "security deposit of Rs. 1,00,000/-")))),
        )
        rent = profile["metadata"]["rent"]
        self.assertEqual(rent["status"], "conflicting")
        self.assertEqual(rent["value"]["amount"], 25000)
        self.assertEqual(len(rent["candidates"]), 2)

    def test_uncertain_type_is_classified_by_model_and_reported_as_changed(self):
        profile, pages = profile_for("Minutes of the meeting held on Monday.\nThe society agreed to repaint.\n")
        model = FakeModel({"type": "correspondence", "subtype": "letter", "quote": "Minutes of the meeting"})
        self.assertTrue(extract_with_model(profile, pages, model))
        self.assertEqual(profile["type"], "correspondence")
        self.assertEqual(profile["classification"]["method"], "model")
        self.assertEqual(profile["classification"]["rule_type"], "unknown")

    def test_model_classification_needs_a_real_quote(self):
        profile, pages = profile_for("Minutes of the meeting held on Monday.\n")
        fields = resolve_fields("unknown")
        model = FakeModel({"type": "judgment", "subtype": "", "quote": "IN THE SUPREME COURT"}, self.reply(fields))
        self.assertFalse(extract_with_model(profile, pages, model))
        self.assertEqual(profile["type"], "unknown")

    def test_user_corrections_survive_reextraction(self):
        profile, pages = profile_for(LEASE)
        profile["classification"]["confident"] = True
        profile["metadata"]["rent"] = {
            "value": {"amount": 30000, "currency": "INR"},
            "status": "found",
            "method": "user",
            "sources": [],
        }
        fields = [f for f in resolve_fields("agreement", "lease") if f.key not in {"document_date", "language"}]
        model = FakeModel(self.reply([f for f in fields if f.key != "rent"]))
        extract_with_model(profile, pages, model)
        self.assertEqual(profile["metadata"]["rent"]["value"]["amount"], 30000)
        self.assertNotIn("rent", model.prompts[0][1]["properties"])


class ArtifactServiceTests(unittest.TestCase):
    def artifact(self, text, name="doc.txt"):
        with TemporaryDirectory() as folder:
            source = Path(folder) / name
            source.write_text(text)
            return parse_document(source, "txt", Path(folder) / "out")

    def test_pipeline_stamps_rules_extraction_and_keeps_spans_valid(self):
        artifact = self.artifact(JUDGMENT)
        profile = artifact["profile"]
        self.assertEqual(profile["extraction"]["status"], "rules")
        self.assertEqual(profile["metadata_schema"]["key"], "judgment")
        self.assertNotIn("counsel", profile["metadata"])  # unsearched fields are not padded

    def test_model_failure_leaves_a_partial_artifact(self):
        artifact = self.artifact(LEASE)
        artifact["profile"]["classification"]["confident"] = True
        artifact, changed = enrich(artifact, FakeModel(ModelError("ConnectError")), rebuild=rebuild)
        self.assertFalse(changed)
        self.assertEqual(artifact["profile"]["extraction"]["status"], "partial")
        self.assertEqual(artifact["profile"]["metadata"]["rent"]["value"]["amount"], 25000)

    def test_type_correction_rebuilds_chunks_and_keeps_user_fields(self):
        artifact = self.artifact(LEASE)
        artifact, changed = apply_corrections(artifact, rebuild=rebuild, fields={"title": "Licence of Flat 4"})
        self.assertFalse(changed)
        self.assertEqual(artifact["profile"]["metadata"]["title"]["previous"]["value"], "LEAVE AND LICENCE AGREEMENT")
        rebuilt, changed = apply_corrections(artifact, rebuild=rebuild, document_type="correspondence")
        self.assertTrue(changed)
        self.assertEqual(rebuilt["profile"]["type"], "correspondence")
        self.assertEqual(rebuilt["profile"]["classification"]["method"], "user")
        self.assertEqual(rebuilt["profile"]["metadata"]["title"]["value"], "Licence of Flat 4")
        self.assertTrue(rebuilt["chunks"])
        with self.assertRaises(CorrectionError):
            apply_corrections(rebuilt, rebuild=rebuild, fields={"rent": "x"})
        with self.assertRaises(CorrectionError):
            apply_corrections(artifact, rebuild=rebuild, fields={"agreement_date": "sometime"})

    def test_background_merge_keeps_corrections_made_meanwhile(self):
        artifact = self.artifact(LEASE)
        corrected, _ = apply_corrections(artifact, rebuild=rebuild, fields={"rent": {"amount": 1, "currency": "INR"}})
        updated = json.loads(json.dumps(artifact))
        updated["profile"]["metadata"]["rent"] = {
            "value": {"amount": 9},
            "status": "found",
            "method": "model",
            "sources": [],
        }
        updated["profile"]["metadata"]["property_address"] = {
            "value": "Ahmedabad",
            "status": "found",
            "method": "model",
            "sources": [],
        }
        merged = merge_model_metadata(corrected, updated)
        self.assertEqual(merged["profile"]["metadata"]["rent"]["value"]["amount"], 1)
        self.assertEqual(merged["profile"]["metadata"]["property_address"]["value"], "Ahmedabad")


NOTES = """Notes about the flat
The parties met and discussed the repairs at length.
Nothing further was agreed on that day.
"""


class ReclassificationTests(unittest.TestCase):
    """The rules cannot type NOTES, so the model does; storage is replaced by `self.stored`."""

    def setUp(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "notes.txt"
            source.write_text(NOTES)
            self.stored = json.loads(json.dumps(parse_document(source, "txt", Path(folder) / "out")))
        self.assertEqual(self.stored["profile"]["type"], "unknown")
        self.stored["profile"]["extraction"]["status"] = "running"

    def extract(self, reply=None, meanwhile=None):
        """Run the worker's extraction. `reply` answers the second model call; `meanwhile` runs during it."""

        class Model:
            name = "fake"

            def complete(_, prompt, schema):
                if "type" in schema["properties"]:
                    return {"type": "correspondence", "subtype": "letter", "quote": "Notes about the flat"}
                if meanwhile:
                    meanwhile()
                if reply:
                    raise reply
                return {key: [] for key in schema["properties"]}

        def save(conn, document_id, artifact):
            self.stored = json.loads(json.dumps(artifact))

        with (
            patch.object(tasks, "connection", MagicMock()),
            patch.object(tasks, "get_artifact", lambda *_, **__: json.loads(json.dumps(self.stored))),
            patch.object(tasks.queries, "save_artifact", save),
            patch.object(tasks.extractor, "default_model", Model),
        ):
            tasks.extract("document")
        return self.stored["profile"]

    def correct(self, **changes):
        self.stored, _ = apply_corrections(self.stored, rebuild=rebuild, **changes)

    def test_a_type_chosen_by_the_model_is_saved(self):
        profile = self.extract()
        self.assertEqual((profile["type"], profile["subtype"]), ("correspondence", "letter"))
        self.assertEqual(profile["classification"]["method"], "model")
        self.assertEqual(profile["extraction"]["status"], "complete")

    def test_the_type_is_saved_when_field_extraction_then_fails(self):
        profile = self.extract(reply=ModelError("ReadTimeout"))
        self.assertEqual(profile["type"], "correspondence")
        self.assertEqual(profile["extraction"]["status"], "partial")

    def test_corrections_made_before_and_during_the_run_survive(self):
        self.correct(fields={"title": "Flat 4 notes"})
        profile = self.extract(meanwhile=lambda: self.correct(fields={"jurisdiction": "IN-GJ"}))
        self.assertEqual(profile["type"], "correspondence")
        self.assertEqual(profile["metadata"]["title"]["value"], "Flat 4 notes")
        self.assertEqual(profile["metadata"]["jurisdiction"]["value"], "IN-GJ")

    def test_a_type_the_user_sets_during_the_run_wins(self):
        for kind in ("agreement", "unknown"):
            with self.subTest(kind):
                self.setUp()
                profile = self.extract(meanwhile=lambda kind=kind: self.correct(document_type=kind))
                self.assertEqual((profile["type"], profile["classification"]["method"]), (kind, "user"))


class BackfillTests(unittest.TestCase):
    def test_refresh_keeps_user_type_and_fields_and_reports_unchanged_chunks(self):
        from lexintel.metadata.backfill import refresh

        with TemporaryDirectory() as folder:
            source = Path(folder) / "lease.txt"
            source.write_text(LEASE)
            artifact = json.loads(json.dumps(parse_document(source, "txt", Path(folder) / "out")))
        fresh, changed = refresh(artifact)
        self.assertFalse(changed)
        self.assertEqual(fresh["profile"]["metadata"]["rent"]["value"]["amount"], 25000)
        corrected, _ = apply_corrections(artifact, rebuild=rebuild, document_type="correspondence", fields=None)
        corrected, _ = apply_corrections(corrected, rebuild=rebuild, fields={"subject": "Flat 4"})
        fresh, changed = refresh(corrected)
        self.assertEqual(fresh["profile"]["type"], "correspondence")
        self.assertEqual(fresh["profile"]["metadata"]["subject"]["value"], "Flat 4")


class PassageTests(unittest.TestCase):
    def test_long_single_page_keeps_opening_and_closing(self):
        from lexintel.metadata.extractor import CONTEXT_CHARACTERS, select_passages

        body = "\n\n".join(f"Clause {n}. " + "The parties agree. " * 60 for n in range(200))
        text = "LEASE AGREEMENT\n\n" + body + "\n\nSigned on 5 March 2024 by the Lessor."
        passages = select_passages([page(text)], resolve_fields("agreement"))
        joined = "".join(text for _, _, text in passages)
        self.assertIn("LEASE AGREEMENT", joined)
        self.assertIn("Signed on 5 March 2024", joined)
        self.assertLessEqual(len(joined), CONTEXT_CHARACTERS)


class LocatorTests(unittest.TestCase):
    def test_quotes_match_across_line_breaks_and_quote_styles(self):
        pages = [page("The Licensee shall pay\nthe “deposit” of Rs. 5,000 with-\nin seven days.")]
        located = Locator(pages).find('pay the "deposit" of Rs. 5,000 within seven days')
        self.assertIsNotNone(located)
        _, start, end = located
        self.assertTrue(pages[0].text[start:end].startswith("pay"))
        self.assertTrue(pages[0].text[start:end].endswith("days"))
        self.assertIsNone(Locator(pages).find("pay the deposit of Rs. 9,000"))


if __name__ == "__main__":
    unittest.main()
