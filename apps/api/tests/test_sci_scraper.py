import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import botocore.exceptions

from lexintel_ingest.sci_scraper import (
    Judgment,
    JudgmentScraper,
    ScrapeError,
    ScrapeStats,
    _parse_date,
    main,
    parse_results,
    split_window,
)
from lexintel_ingest.storage import R2Config, StorageError, load_dotenv, load_storage, object_key


RESULTS = """
<div class="distTableContent">
  <table>
    <thead><tr><th>Serial Number</th><th>Diary Number</th><th>Case Number</th>
    <th>Petitioner / Respondent</th><th>Advocate</th><th>Bench</th><th>Judgment By</th><th>Judgment</th></tr></thead>
    <tbody>
      <tr id="abc" data-diary-no="531/2025">
        <td>1</td>
        <td>531/2025</td>
        <td>C.A. No.-006395-006397 - 2025</td>
        <td class="petitioners text-center"><div>A JOHN KENNEDY</div><div>VS</div><div>STATE OF TAMIL NADU</div></td>
        <td><p class="respondents"><div>PRASANNA S.- 2919</div><div><br> <center> __ </center> <br></div></p></td>
        <td></td>
        <td>HON'BLE MR. JUSTICE SANDEEP MEHTA</td>
        <td>
          <a href="https://api.sci.gov.in/supremecourt/2025/531/531_2025_14_1501_76171_Judgement_06-Nov-2026.pdf">06-11-2026(English) <br></a><br/>
          <a href="https://api.sci.gov.in/supremecourt/2025/531/531_2025_14_1501_76171_Judgement_06-Nov-2026.pdf">2026 INSC 1204(English) <br></a><br/>
          <a href="https://api.sci.gov.in/"></a><br/>
        </td>
      </tr>
      <tr id="def" data-diary-no="1966/2022">
        <td>2</td>
        <td>1966/2022</td>
        <td>C.A. No.-000894 - 2022</td>
        <td><div>TWINSTAR TECHNOLOGIES LIMITED</div><div>VS</div><div>BANK OF MAHARASHTRA</div></td>
        <td><p class="respondents"><div>KARUN MEHTA- 1972</div></p></td>
        <td>HON'BLE MR. JUSTICE PAMIDIGHANTAM SRI NARASIMHA<br> HON'BLE MR. JUSTICE ALOK ARADHE</td>
        <td>HON'BLE MR. JUSTICE ALOK ARADHE</td>
        <td>
          <a href="https://api.sci.gov.in/supremecourt/2022/1966/1966_2022_4_1502_75976_Judgement_16-Nov-2026.pdf">16-11-2026(English) <br></a><br/>
          <a href="https://api.sci.gov.in//pdfdate/index1.php?dt=2026-11-16&dno=19662022&filename=supremecourt/2022/1966/1966_2022_4_1502_75976_Judgement_16-Nov-2026.pdf">2026 INSC 1214(English) <br></a>
        </td>
      </tr>
    </tbody>
  </table>
</div>
"""


class SplitWindowTests(unittest.TestCase):
    def test_splits_long_period_into_inclusive_windows_without_gaps(self):
        windows = list(split_window(date(2024, 1, 1), date(2024, 3, 31)))
        self.assertEqual(windows[0], (date(2024, 1, 1), date(2024, 1, 31)))
        self.assertEqual(windows[1], (date(2024, 2, 1), date(2024, 3, 2)))
        self.assertEqual(windows[-1], (date(2024, 3, 3), date(2024, 3, 31)))
        # Every window fits the service limit of 31 inclusive days.
        self.assertTrue(all((end - start).days + 1 <= 31 for start, end in windows))
        for (_, previous_end), (next_start, _) in zip(windows, windows[1:]):
            self.assertEqual((next_start - previous_end).days, 1)

    def test_single_day_and_exact_limit_do_not_split(self):
        self.assertEqual(list(split_window(date(2024, 5, 5), date(2024, 5, 5))), [(date(2024, 5, 5), date(2024, 5, 5))])
        self.assertEqual(list(split_window(date(2024, 5, 1), date(2024, 5, 31))), [(date(2024, 5, 1), date(2024, 5, 31))])

    def test_rejects_reversed_period(self):
        with self.assertRaises(ValueError):
            list(split_window(date(2024, 5, 5), date(2024, 5, 4)))


class ParseResultsTests(unittest.TestCase):
    def test_extracts_parties_bench_date_and_deduplicates_pdf_links(self):
        judgments = parse_results(RESULTS)
        self.assertEqual(len(judgments), 2)

        first = judgments[0]
        self.assertEqual(first.diary_number, "531/2025")
        self.assertEqual(first.case_number, "C.A. No.-006395-006397 - 2025")
        self.assertEqual(first.petitioners, ("A JOHN KENNEDY",))
        self.assertEqual(first.respondents, ("STATE OF TAMIL NADU",))
        self.assertEqual(first.advocates, ("PRASANNA S.- 2919",))
        self.assertEqual(first.bench, ())
        self.assertEqual(first.judgment_date, date(2026, 11, 6))
        self.assertEqual(
            first.pdf_urls,
            ("https://api.sci.gov.in/supremecourt/2025/531/531_2025_14_1501_76171_Judgement_06-Nov-2026.pdf",),
        )

    def test_ignores_the_pdf_viewer_link_and_keeps_bench_lines(self):
        second = parse_results(RESULTS)[1]
        self.assertEqual(
            second.bench,
            ("HON'BLE MR. JUSTICE PAMIDIGHANTAM SRI NARASIMHA", "HON'BLE MR. JUSTICE ALOK ARADHE"),
        )
        self.assertEqual(second.judgment_date, date(2026, 11, 16))
        self.assertFalse(any("/pdfdate/" in url for url in second.pdf_urls))
        self.assertEqual(len(second.pdf_urls), 1)

    def test_skips_header_and_rows_without_a_pdf(self):
        header_only = "<table><thead><tr><th>Serial</th></tr></thead><tbody></tbody></table>"
        self.assertEqual(parse_results(header_only), [])
        no_pdf = RESULTS.replace("https://api.sci.gov.in/supremecourt", "https://example.invalid/supremecourt")
        self.assertEqual(parse_results(no_pdf), [])


class DateParsingTests(unittest.TestCase):
    def test_reads_both_label_formats(self):
        self.assertEqual(_parse_date("06-11-2026(English)"), date(2026, 11, 6))
        self.assertEqual(_parse_date("Judgement 06-Nov-2026"), date(2026, 11, 6))

    def test_returns_none_for_unparseable_text(self):
        self.assertIsNone(_parse_date("2026 INSC 1204(English)"))
        self.assertIsNone(_parse_date("31-02-2026"))


class _StubResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _StubClient:
    def __init__(self, page, responses):
        self._page = page
        self._responses = list(responses)
        self.requests = []
        self.headers = {}

    def get(self, url, **kwargs):
        self.requests.append(("GET", url))
        return _StubResponse({"text": self._page})

    def post(self, url, data=None, **kwargs):
        self.requests.append(("POST", url, dict(data or {})))
        return self._responses.pop(0)

    def close(self):
        pass


FORM_PAGE = """
<form id="sciapi-services-judgements-judgement-date">
  <input type="text" name="from_date" id="from_date" value="">
  <input type="hidden" name="scid" id="input_siwp_captcha_id_0" value="abc123">
  <input type="hidden" name="tok_deadbeef" id="tok_deadbeef" value="tok">
  <input type="hidden" name="sci_form_nonce" id="sci_form_nonce" value="nonce1">
  <input type="hidden" name="_wp_http_referer" value="/judgements-judgement-date/">
  <input type="hidden" name="_form_time" value="1795716626">
  <input type="hidden" name="_form_signature" value="sig">
  <input type="hidden" name="es_ajax_request" value="1">
  <input type="text" name="siwp_captcha_value" value="">
</form>
"""


def success_response(html):
    return _StubResponse({"success": True, "data": {"pagination": False, "resultsHtml": html}})


class ScraperTests(unittest.TestCase):
    def test_search_submits_form_fields_and_parses_results(self):
        client = _StubClient(FORM_PAGE, [success_response(RESULTS)])
        with JudgmentScraper(client=client) as scraper:
            judgments = scraper.search(date(2026, 11, 5), date(2026, 11, 6))

        self.assertEqual(len(judgments), 2)
        method, url, payload = client.requests[-1]
        self.assertEqual(method, "POST")
        self.assertEqual(url, "https://www.sci.gov.in/wp-admin/admin-ajax.php")
        self.assertEqual(payload["action"], "get_judgements_judgement_date")
        self.assertEqual(payload["from_date"], "05-11-2026")
        self.assertEqual(payload["to_date"], "06-11-2026")
        self.assertEqual(payload["siwp_captcha_value"], ".")
        self.assertEqual(payload["sci_auto_submit"], "1")
        self.assertEqual(payload["sci_form_nonce"], "nonce1")
        self.assertEqual(payload["_form_signature"], "sig")

    def test_search_rejects_window_at_or_over_the_limit(self):
        with JudgmentScraper(client=_StubClient(FORM_PAGE, [])) as scraper:
            with self.assertRaises(ValueError):
                scraper.search(date(2026, 1, 1), date(2026, 2, 1))

    def test_search_accepts_a_full_31_day_window(self):
        client = _StubClient(FORM_PAGE, [success_response(RESULTS)])
        with JudgmentScraper(client=client) as scraper:
            scraper.search(date(2026, 1, 1), date(2026, 1, 31))
        self.assertEqual(len(client.requests), 2)  # one page GET, one search POST

    def test_missing_nonce_is_reported_once(self):
        client = _StubClient("<html><body>No form here</body></html>", [])
        with JudgmentScraper(client=client) as scraper:
            with self.assertRaises(ScrapeError):
                scraper.search(date(2026, 11, 5), date(2026, 11, 6))

    def test_service_failure_is_raised_as_scrape_error(self):
        failure = _StubResponse({"success": False, "data": '{"message":"Nonce Verification Failed."}'})
        client = _StubClient(FORM_PAGE, [failure])
        with JudgmentScraper(client=client) as scraper:
            with self.assertRaises(ScrapeError):
                scraper.search(date(2026, 11, 5), date(2026, 11, 6))

    def test_download_skips_existing_file_and_writes_pdf(self):
        judgment = Judgment(
            record_id="abc",
            diary_number="531/2025",
            case_number="C.A. No.-0001 - 2025",
            petitioners=("A",),
            respondents=("B",),
            advocates=(),
            bench=(),
            judgment_by="J",
            judgment_date=date(2026, 11, 6),
            pdf_urls=("https://api.sci.gov.in/supremecourt/2025/531/x.pdf",),
        )
        pdf = _StubResponse(b"%PDF-1.7 body")
        pdf.headers = {"content-type": "application/pdf"}
        pdf.content = b"%PDF-1.7 body"
        client = _StubClient(FORM_PAGE, [pdf])
        client.get = lambda url, **kwargs: pdf  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with JudgmentScraper(client=client) as scraper:
                path = scraper.download(judgment, out)
                self.assertTrue(path is not None and path.read_bytes().startswith(b"%PDF"))

                second = scraper.download(judgment, out)
                self.assertEqual(second, path)

    def test_download_rejects_non_pdf_response(self):
        judgment = Judgment(
            record_id="abc",
            diary_number="531/2025",
            case_number="C.A. No.-0001 - 2025",
            petitioners=("A",),
            respondents=("B",),
            advocates=(),
            bench=(),
            judgment_by="J",
            judgment_date=date(2026, 11, 6),
            pdf_urls=("https://api.sci.gov.in/supremecourt/2025/531/x.pdf",),
        )
        not_pdf = _StubResponse(b"<html>select name from x</html>")
        not_pdf.headers = {"content-type": "text/html"}
        not_pdf.content = b"<html>select name from x</html>"
        client = _StubClient(FORM_PAGE, [not_pdf])
        client.get = lambda url, **kwargs: not_pdf  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as tmp:
            with JudgmentScraper(client=client) as scraper:
                self.assertIsNone(scraper.download(judgment, Path(tmp)))
                self.assertEqual(list(Path(tmp).iterdir()), [])


def _pdf_judgment(name: str = "x.pdf") -> Judgment:
    return Judgment(
        record_id="abc",
        diary_number="531/2025",
        case_number="C.A. No.-0001 - 2025",
        petitioners=("A",),
        respondents=("B",),
        advocates=(),
        bench=(),
        judgment_by="J",
        judgment_date=date(2026, 11, 6),
        pdf_urls=(f"https://api.sci.gov.in/supremecourt/2025/531/{name}",),
    )


def _pdf_response() -> _StubResponse:
    pdf = _StubResponse(b"%PDF-1.7 body")
    pdf.headers = {"content-type": "application/pdf"}
    pdf.content = b"%PDF-1.7 body"
    return pdf


def _client_serving_pdfs() -> _StubClient:
    """A stub client whose GET returns the form page and every PDF link returns a PDF."""
    client = _StubClient(FORM_PAGE, [])

    def get(url, **kwargs):
        client.requests.append(("GET", url))
        if url.endswith(".pdf"):
            return _pdf_response()
        return _StubResponse({"text": FORM_PAGE})

    client.get = get  # type: ignore[method-assign]
    return client


class _FakeS3:
    """Minimal stand-in for a boto3 S3 client that records objects in memory."""

    def __init__(self, fail_on: set[str] | None = None):
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.puts: list[str] = []
        self.fail_on = fail_on or set()
        self.exceptions = type("Exceptions", (), {"NoSuchKey": type("NoSuchKey", (Exception,), {})})()

    def put_object(self, Bucket, Key, Body, ContentType, **kwargs):  # noqa: N803
        if Key in self.fail_on:
            raise ConnectionError("simulated network failure")
        self.puts.append(Key)
        self.objects[Key] = (Body, ContentType)

    def head_object(self, Bucket, Key, **kwargs):  # noqa: N803
        if Key not in self.objects:
            error = botocore.exceptions.ClientError(
                {"Error": {"Code": "404", "Message": "Not Found"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "HeadObject",
            )
            raise error

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, Bucket, Prefix):  # noqa: N803
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        return [{"Contents": [{"Key": k} for k in keys]}]


class ObjectKeyTests(unittest.TestCase):
    def test_applies_prefix_and_strips_directory_components(self):
        self.assertEqual(object_key("a.pdf", "judgments"), "judgments/a.pdf")
        self.assertEqual(object_key("a.pdf", "judgments/2026/"), "judgments/2026/a.pdf")
        self.assertEqual(object_key("a.pdf", ""), "a.pdf")
        self.assertEqual(object_key("../../etc/passwd.pdf", "judgments"), "judgments/passwd.pdf")

    def test_rejects_empty_name(self):
        with self.assertRaises(ValueError):
            object_key("", "judgments")


class R2ConfigTests(unittest.TestCase):
    def test_returns_none_when_nothing_is_configured(self):
        with tempfile.TemporaryDirectory() as cwd, mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            Path, "cwd", return_value=Path(cwd)
        ):
            self.assertIsNone(R2Config.from_env())

    def test_reads_all_variables_and_normalises_prefix(self):
        env = {
            "R2_ACCOUNT_ID": "acct",
            "R2_ACCESS_KEY_ID": "key",
            "R2_SECRET_ACCESS_KEY": "secret",
            "R2_BUCKET": "bucket",
            "R2_PREFIX": "/judgments/2026/",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = R2Config.from_env()
        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(config.prefix, "judgments/2026")
        self.assertEqual(config.resolved_endpoint, "https://acct.r2.cloudflarestorage.com")

    def test_partial_configuration_is_an_error(self):
        env = {"R2_ACCOUNT_ID": "acct", "R2_BUCKET": "bucket"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaises(StorageError) as caught:
                R2Config.from_env()
        self.assertIn("R2_ACCESS_KEY_ID", str(caught.exception))


class DotEnvTests(unittest.TestCase):
    def test_parses_comments_quotes_export_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "# comment\n"
                "\n"
                "R2_ACCOUNT_ID=acct\n"
                "export R2_BUCKET=\"quoted-bucket\"\n"
                "R2_PREFIX='judgments/sci'\n"
                "R2_SECRET_ACCESS_KEY=s3cr3t=with=equals\n"
                "NOT_AN_ASSIGNMENT\n"
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                applied = load_dotenv(env_file)
                self.assertEqual(applied, 4)
                self.assertEqual(os.environ["R2_ACCOUNT_ID"], "acct")
                self.assertEqual(os.environ["R2_BUCKET"], "quoted-bucket")
                self.assertEqual(os.environ["R2_PREFIX"], "judgments/sci")
                self.assertEqual(os.environ["R2_SECRET_ACCESS_KEY"], "s3cr3t=with=equals")
                self.assertNotIn("NOT_AN_ASSIGNMENT", os.environ)

    def test_exported_variables_override_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("R2_BUCKET=from-file\nR2_ACCOUNT_ID=from-file\n")
            with mock.patch.dict(os.environ, {"R2_BUCKET": "from-shell"}, clear=True):
                load_dotenv(env_file)
                self.assertEqual(os.environ["R2_BUCKET"], "from-shell")
                self.assertEqual(os.environ["R2_ACCOUNT_ID"], "from-file")

    def test_missing_file_is_a_no_op(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_dotenv(Path("/nonexistent/.env")), 0)
            self.assertEqual(os.environ, {})

    def test_load_storage_reads_cwd_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ".env").write_text(
                "R2_ACCOUNT_ID=acct\nR2_ACCESS_KEY_ID=key\nR2_SECRET_ACCESS_KEY=secret\nR2_BUCKET=bucket\n"
            )
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
                Path, "cwd", return_value=Path(tmp)
            ), mock.patch("lexintel_ingest.storage.boto3.client") as client:
                storage = load_storage()
            self.assertIsNotNone(storage)
            assert storage is not None
            self.assertEqual(storage.config.bucket, "bucket")
            self.assertEqual(client.call_args.kwargs["aws_access_key_id"], "key")

    def test_empty_env_file_leaves_storage_unconfigured(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ".env").write_text("R2_ACCOUNT_ID=\nR2_ACCESS_KEY_ID=\nR2_SECRET_ACCESS_KEY=\nR2_BUCKET=\n")
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(Path, "cwd", return_value=Path(tmp)):
                self.assertIsNone(load_storage())


def _r2_storage(fake: _FakeS3, prefix: str = "judgments"):
    from lexintel_ingest.storage import R2Storage

    config = R2Config(
        account_id="acct",
        access_key_id="key",
        secret_access_key="secret",
        bucket="bucket",
        prefix=prefix,
        public_base_url="https://files.example.com",
    )
    return R2Storage(config, client=fake)


class DownloadWithR2Tests(unittest.TestCase):
    def test_uploads_downloaded_pdf_and_skips_existing_object(self):
        fake = _FakeS3()
        pdf = _pdf_response()
        client = _StubClient(FORM_PAGE, [])
        client.get = lambda url, **kwargs: pdf  # type: ignore[method-assign]
        stats = ScrapeStats()

        with tempfile.TemporaryDirectory() as tmp:
            with JudgmentScraper(client=client, storage=_r2_storage(fake)) as scraper:
                path = scraper.download(_pdf_judgment(), Path(tmp), stats)
                self.assertIsNotNone(path)
                self.assertEqual(fake.objects["judgments/x.pdf"][0], b"%PDF-1.7 body")
                self.assertEqual(fake.objects["judgments/x.pdf"][1], "application/pdf")
                self.assertEqual(stats.uploaded, 1)
                self.assertEqual(stats.downloaded, 1)

                # Second download: local file exists, object exists, nothing re-uploaded.
                scraper.download(_pdf_judgment(), Path(tmp), stats)
                self.assertEqual(fake.puts, ["judgments/x.pdf"])
                self.assertEqual(stats.upload_skipped, 1)
                self.assertEqual(stats.downloaded, 1)

    def test_does_not_download_when_object_already_in_r2(self):
        fake = _FakeS3()
        fake.objects["judgments/x.pdf"] = (b"%PDF-old", "application/pdf")
        client = _StubClient(FORM_PAGE, [])
        client.get = lambda url, **kwargs: self.fail("should not download")  # type: ignore[method-assign,assignment]
        stats = ScrapeStats()

        with tempfile.TemporaryDirectory() as tmp:
            with JudgmentScraper(client=client, storage=_r2_storage(fake)) as scraper:
                self.assertIsNone(scraper.download(_pdf_judgment(), Path(tmp), stats))
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(stats.upload_skipped, 1)
        self.assertEqual(stats.downloaded, 0)

    def test_local_file_is_uploaded_to_r2_when_missing_there(self):
        fake = _FakeS3()
        client = _StubClient(FORM_PAGE, [])
        stats = ScrapeStats()

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "x.pdf").write_bytes(b"%PDF-on-disk")
            with JudgmentScraper(client=client, storage=_r2_storage(fake)) as scraper:
                scraper.download(_pdf_judgment(), Path(tmp), stats)
        self.assertEqual(fake.objects["judgments/x.pdf"][0], b"%PDF-on-disk")
        self.assertEqual(stats.uploaded, 1)

    def test_upload_failure_is_counted_not_raised(self):
        fake = _FakeS3(fail_on={"judgments/x.pdf"})
        client = _StubClient(FORM_PAGE, [])
        client.get = lambda url, **kwargs: _pdf_response()  # type: ignore[method-assign]
        stats = ScrapeStats()

        with tempfile.TemporaryDirectory() as tmp:
            with JudgmentScraper(client=client, storage=_r2_storage(fake)) as scraper:
                path = scraper.download(_pdf_judgment(), Path(tmp), stats)
                # The local PDF is still written even though the upload failed.
                self.assertTrue(path is not None and path.exists())
        self.assertEqual(stats.upload_failed, 1)
        self.assertEqual(stats.uploaded, 0)
        self.assertTrue(any("judgments/x.pdf" in e for e in stats.errors))

    def test_without_storage_behaves_like_before(self):
        client = _StubClient(FORM_PAGE, [])
        client.get = lambda url, **kwargs: _pdf_response()  # type: ignore[method-assign]
        stats = ScrapeStats()
        with tempfile.TemporaryDirectory() as tmp:
            with JudgmentScraper(client=client) as scraper:
                scraper.download(_pdf_judgment(), Path(tmp), stats)
        self.assertEqual(stats.uploaded, 0)
        self.assertEqual(stats.upload_skipped, 0)


class ScrapeWithR2Tests(unittest.TestCase):
    def test_manifest_is_written_locally_and_uploaded_with_storage_section(self):
        fake = _FakeS3()
        client = _client_serving_pdfs()
        client._responses = [success_response(RESULTS)]

        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "index.json"
            with JudgmentScraper(client=client, storage=_r2_storage(fake), politeness_delay=0) as scraper:
                judgments, stats = scraper.scrape(
                    date(2026, 11, 5), date(2026, 11, 6), Path(tmp), manifest=manifest
                )
            self.assertEqual(len(judgments), 2)
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["storage"]["kind"], "r2")
            self.assertEqual(payload["storage"]["prefix"], "judgments")
            first = payload["judgments"][0]
            self.assertEqual(
                first["r2_key"], "judgments/531_2025_14_1501_76171_Judgement_06-Nov-2026.pdf"
            )
            self.assertEqual(
                first["r2_url"],
                "https://files.example.com/judgments/531_2025_14_1501_76171_Judgement_06-Nov-2026.pdf",
            )
            self.assertIn("judgments/index.json", fake.objects)
            self.assertEqual(fake.objects["judgments/index.json"][1], "application/json")
            self.assertEqual(stats.uploaded, 3)  # two PDFs + manifest

    def test_manifest_without_storage_reports_local(self):
        client = _client_serving_pdfs()
        client._responses = [success_response(RESULTS)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "index.json"
            with JudgmentScraper(client=client, politeness_delay=0) as scraper:
                scraper.scrape(date(2026, 11, 5), date(2026, 11, 6), Path(tmp), manifest=manifest)
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["storage"], {"kind": "local"})
            self.assertNotIn("r2_key", payload["judgments"][0])


class SyncDirectoryTests(unittest.TestCase):
    def test_uploads_missing_pdfs_and_skips_existing(self):
        fake = _FakeS3()
        fake.objects["judgments/old.pdf"] = (b"%PDF-old", "application/pdf")
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.pdf").write_bytes(b"%PDF-a")
            Path(tmp, "b.pdf").write_bytes(b"%PDF-b")
            Path(tmp, "old.pdf").write_bytes(b"%PDF-local-old")
            Path(tmp, "notes.txt").write_text("ignored")
            Path(tmp, "empty.pdf").write_bytes(b"")
            stats = ScrapeStats()
            with JudgmentScraper(storage=_r2_storage(fake)) as scraper:
                uploaded = scraper.sync_directory(Path(tmp), stats)
        self.assertEqual(uploaded, 2)
        self.assertEqual(sorted(fake.puts), ["judgments/a.pdf", "judgments/b.pdf"])
        self.assertEqual(fake.objects["judgments/old.pdf"][0], b"%PDF-old")
        self.assertEqual(stats.upload_skipped, 1)
        self.assertEqual(stats.skipped, 1)

    def test_dry_run_reports_without_writing(self):
        fake = _FakeS3()
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.pdf").write_bytes(b"%PDF-a")
            with JudgmentScraper(storage=_r2_storage(fake)) as scraper:
                uploaded = scraper.sync_directory(Path(tmp), ScrapeStats(), dry_run=True)
        self.assertEqual(uploaded, 1)
        self.assertEqual(fake.puts, [])

    def test_requires_r2_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            with JudgmentScraper(client=_StubClient(FORM_PAGE, [])) as scraper:
                with self.assertRaises(StorageError):
                    scraper.sync_directory(Path(tmp))


class MainTests(unittest.TestCase):
    def test_partial_upload_failure_returns_nonzero(self):
        stats = ScrapeStats(upload_failed=1, errors=["upload failed"])
        with mock.patch("lexintel_ingest.sci_scraper.JudgmentScraper") as scraper:
            scraper.return_value.__enter__.return_value.scrape.return_value = ([_pdf_judgment()], stats)
            self.assertEqual(main(["--from", "27-11-2026", "--to", "27-11-2026", "--no-r2"]), 1)

    def test_dry_run_cannot_accidentally_scrape_and_upload(self):
        with self.assertRaises(SystemExit):
            main(["--from", "27-11-2026", "--to", "27-11-2026", "--dry-run"])

    def test_from_and_to_are_required_unless_syncing(self):
        with self.assertRaises(SystemExit):
            main([])

    def test_sync_without_r2_configuration_exits_with_error(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            Path, "cwd", return_value=Path(tmp)
        ):
            with self.assertRaises(SystemExit) as caught:
                main(["--sync", tmp])
        self.assertNotEqual(caught.exception.code, 0)

    def test_sync_uploads_directory(self):
        fake = _FakeS3()
        env = {
            "R2_ACCOUNT_ID": "acct",
            "R2_ACCESS_KEY_ID": "key",
            "R2_SECRET_ACCESS_KEY": "secret",
            "R2_BUCKET": "bucket",
            "R2_PREFIX": "judgments",
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, env, clear=True), mock.patch.object(
            Path, "cwd", return_value=Path(tmp)
        ), mock.patch("lexintel_ingest.storage.boto3.client", return_value=fake):
            Path(tmp, "a.pdf").write_bytes(b"%PDF-a")
            self.assertEqual(main(["--sync", tmp]), 0)
        self.assertEqual(fake.puts, ["judgments/a.pdf"])

    def test_sync_reads_r2_settings_from_dotenv_in_cwd(self):
        fake = _FakeS3()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(
            Path, "cwd", return_value=Path(tmp)
        ), mock.patch("lexintel_ingest.storage.boto3.client", return_value=fake):
            (Path(tmp) / ".env").write_text(
                "R2_ACCOUNT_ID=acct\nR2_ACCESS_KEY_ID=key\nR2_SECRET_ACCESS_KEY=secret\nR2_BUCKET=bucket\nR2_PREFIX=judgments\n"
            )
            Path(tmp, "a.pdf").write_bytes(b"%PDF-a")
            self.assertEqual(main(["--sync", tmp]), 0)
        self.assertEqual(fake.puts, ["judgments/a.pdf"])


class ReliabilityTests(unittest.TestCase):
    def test_r2_api_error_is_wrapped(self):
        fake = _FakeS3()
        error = botocore.exceptions.ClientError(
            {"Error": {"Code": "AccessDenied", "Message": "Denied"}}, "PutObject"
        )
        with mock.patch.object(fake, "put_object", side_effect=error):
            with self.assertRaises(StorageError):
                _r2_storage(fake).upload("judgments/x.pdf", b"%PDF-test")

    def test_rejects_lookalike_pdf_host(self):
        self.assertEqual(parse_results(RESULTS.replace("api.sci.gov.in/", "api.sci.gov.in.evil.test/")), [])

    def test_rejects_nonpositive_window(self):
        with self.assertRaises(ValueError):
            list(split_window(date(2026, 11, 1), date(2026, 11, 2), max_days=0))

    def test_rate_limit_is_retried(self):
        client = _StubClient(FORM_PAGE, [_StubResponse({}, 429), success_response(RESULTS)])
        with mock.patch("lexintel_ingest.sci_scraper.time.sleep"), JudgmentScraper(client=client) as scraper:
            self.assertEqual(len(scraper.search(date(2026, 11, 1), date(2026, 11, 2))), 2)

    def test_invalid_json_shape_is_reported(self):
        with JudgmentScraper(client=_StubClient(FORM_PAGE, [])) as scraper:
            for payload in ([], {"success": True, "data": "invalid"}):
                with self.assertRaises(ScrapeError):
                    scraper._parse_response(_StubResponse(payload))


class RecordTests(unittest.TestCase):
    def test_to_dict_round_trips_dates_and_lists(self):
        judgment = Judgment(
            record_id="abc",
            diary_number="531/2025",
            case_number="C.A. No.-0001 - 2025",
            petitioners=("A",),
            respondents=("B",),
            advocates=("C",),
            bench=("D",),
            judgment_by="J",
            judgment_date=date(2026, 11, 6),
            pdf_urls=("https://api.sci.gov.in/x.pdf",),
        )
        payload = judgment.to_dict()
        self.assertEqual(payload["judgment_date"], "2026-11-06")
        self.assertEqual(payload["petitioners"], ["A"])
        self.assertEqual(payload["pdf_urls"], ["https://api.sci.gov.in/x.pdf"])


if __name__ == "__main__":
    unittest.main()
