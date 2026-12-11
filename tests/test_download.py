import hashlib
from datetime import datetime

import httpx
import pytest

from ingestion.download import Outcome, check_response, download_one, print_summary

PDF_BYTES = b"%PDF-1.7\n" + b"0" * 20_000 + b"\n%%EOF\n"
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@pytest.mark.parametrize(
    ("status", "ctype", "head", "ext", "fragment"),
    [
        (403, "text/html", b"<html>Forbidden</html>", "pdf", "blocked"),
        (401, "text/html", b"", "pdf", "blocked"),
        (429, "text/plain", b"slow down", "pdf", "blocked"),
        (404, "text/html", b"<html>Not found</html>", "pdf", "HTTP 404"),
        (500, "application/pdf", PDF_BYTES[:100], "pdf", "HTTP 500"),
        (200, "text/html", b"<html><div class='g-recaptcha'>", "pdf", "captcha"),
        (200, "text/html; charset=utf-8", "<html>Đăng nhập</html>".encode(), "pdf", "đăng nhập"),
        (200, "application/octet-stream", b"<!DOCTYPE html><title>x</title>", "pdf", "HTML page"),
        (200, "application/pdf", b"PK\x03\x04rest", "pdf", "not a .pdf"),
        (200, "application/msword", b"%PDF-1.4", "doc", "not a .doc"),
        (200, "application/pdf", PDF_BYTES[:100], "txt", "unsupported"),
    ],
)
def test_check_response_reports_blocks(status, ctype, head, ext, fragment):
    reason = check_response(status, ctype, head, ext)
    assert reason is not None and fragment in reason


@pytest.mark.parametrize(
    ("ctype", "head", "ext"),
    [
        ("application/pdf; charset=utf-8", PDF_BYTES[:100], "pdf"),
        ("application/octet-stream", PDF_BYTES[:100], "pdf"),
        (DOCX_TYPE, b"PK\x03\x04", "docx"),
        ("application/msword", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "doc"),
    ],
)
def test_check_response_accepts_real_files(ctype, head, ext):
    assert check_response(200, ctype, head, ext) is None


def _doc(slug="52-2024-nd-cp", url="https://congbaocdn.chinhphu.vn/x/52.pdf"):
    return {
        "doc_id": "52/2024/NĐ-CP",
        "slug": slug,
        "title": "Nghị định quy định về thanh toán không dùng tiền mặt",
        "source_url": url,
        "local_path": f"data/raw/{slug}.pdf",
        "sha256": "",
        "retrieved_at": "",
    }


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


def test_download_saves_file_and_fills_metadata(tmp_path):
    client = _client(lambda request: httpx.Response(200, content=PDF_BYTES))
    doc = _doc()
    outcome = download_one(client, doc, root=tmp_path)

    target = tmp_path / "data/raw/52-2024-nd-cp.pdf"
    assert outcome.status == "downloaded"
    assert target.read_bytes() == PDF_BYTES
    assert doc["sha256"] == hashlib.sha256(PDF_BYTES).hexdigest()
    assert datetime.fromisoformat(doc["retrieved_at"]).utcoffset().total_seconds() == 7 * 3600
    assert not list(target.parent.glob("*.part"))


def test_blocked_download_saves_nothing(tmp_path):
    client = _client(lambda request: httpx.Response(403, html="<html>Forbidden</html>"))
    doc = _doc()
    outcome = download_one(client, doc, root=tmp_path)

    assert outcome.status == "manual" and "403" in outcome.detail
    assert not (tmp_path / "data/raw").exists() or not any((tmp_path / "data/raw").iterdir())
    assert doc["sha256"] == "" and doc["retrieved_at"] == ""


def test_login_page_with_status_200_is_a_block(tmp_path):
    client = _client(lambda request: httpx.Response(200, html="<form>Đăng nhập</form>"))
    outcome = download_one(client, _doc(), root=tmp_path)
    assert outcome.status == "manual" and "login" in outcome.detail


def test_redirect_to_unofficial_host_is_refused(tmp_path):
    def handler(request):
        if request.url.host == "congbaocdn.chinhphu.vn":
            return httpx.Response(302, headers={"Location": "https://mirror.example.com/52.pdf"})
        return httpx.Response(200, content=PDF_BYTES)

    outcome = download_one(_client(handler), _doc(), root=tmp_path)
    assert outcome.status == "manual" and "non-official host" in outcome.detail
    assert not (tmp_path / "data/raw/52-2024-nd-cp.pdf").exists()


def test_unofficial_url_is_not_requested(tmp_path):
    requested = []

    def handler(request):
        requested.append(request.url)
        return httpx.Response(200, content=PDF_BYTES)

    outcome = download_one(_client(handler), _doc(url="https://example.com/52.pdf"), root=tmp_path)
    assert outcome.status == "manual" and requested == []


def test_missing_url_goes_to_manual_list(tmp_path):
    outcome = download_one(_client(lambda r: httpx.Response(500)), _doc(url=""), root=tmp_path)
    assert outcome.status == "manual" and "source_url is empty" in outcome.detail


def test_text_held_by_a_consolidated_text_is_skipped_without_a_request(tmp_path):
    def handler(request):  # must not be called
        raise AssertionError("nothing to download")

    doc = _doc(slug="22-2026-tt-nhnn", url="")
    outcome = download_one(_client(handler), doc, root=tmp_path, held_by="40-2024-tt-nhnn-vbhn")
    assert outcome.status == "skipped" and "40-2024-tt-nhnn-vbhn" in outcome.detail
    assert doc["sha256"] == "" and doc["retrieved_at"] == ""


def test_summary_lists_skipped_entries_apart_from_manual_downloads(capsys):
    held = _doc(slug="22-2026-tt-nhnn", url="")
    held["doc_id"] = "22/2026/TT-NHNN"
    missing = _doc(slug="436-2026-nd-cp", url="")
    missing["doc_id"] = "436/2026/NĐ-CP"
    skipped = (held, Outcome(held["slug"], "skipped", "its text is already in the corpus"))
    manual = (missing, Outcome(missing["slug"], "manual", "source_url is empty"))

    assert print_summary([skipped]) == 0
    out = capsys.readouterr().out
    assert "22/2026/TT-NHNN" in out and "Manual downloads needed: none" in out

    assert print_summary([skipped, manual]) == 1
    out = capsys.readouterr().out
    manual_part = out.split("MANUAL DOWNLOAD NEEDED", 1)[1]
    assert "436-2026-nd-cp.pdf" in manual_part and "22/2026/TT-NHNN" not in manual_part


def test_existing_file_is_kept_and_hashed(tmp_path):
    target = tmp_path / "data/raw/52-2024-nd-cp.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(PDF_BYTES)

    def handler(request):  # must not be called
        raise AssertionError("existing files must not be downloaded again")

    doc = _doc()
    outcome = download_one(_client(handler), doc, root=tmp_path)
    assert outcome.status == "exists"
    assert doc["sha256"] == hashlib.sha256(PDF_BYTES).hexdigest()
    assert doc["retrieved_at"]  # taken from the file's modification time


def test_changed_raw_file_is_reported(tmp_path):
    target = tmp_path / "data/raw/52-2024-nd-cp.pdf"
    target.parent.mkdir(parents=True)
    target.write_bytes(PDF_BYTES)
    doc = _doc()
    doc["sha256"] = "0" * 64

    outcome = download_one(_client(lambda r: httpx.Response(500)), doc, root=tmp_path)
    assert outcome.status == "changed"
    assert doc["sha256"] == "0" * 64  # left for a human to look at


def test_network_error_goes_to_manual_list(tmp_path):
    def handler(request):
        raise httpx.ConnectTimeout("timed out", request=request)

    outcome = download_one(_client(handler), _doc(), root=tmp_path)
    assert outcome.status == "manual" and "ConnectTimeout" in outcome.detail
    assert not (tmp_path / "data/raw/52-2024-nd-cp.pdf").exists()
