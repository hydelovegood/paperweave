from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest

from paperlab.enrich import (
    crossref_client,
    openalex_client,
    pmc_client,
    pubmed_client,
    semanticscholar_client,
    unpaywall_client,
)
from paperlab.enrich.forward_citations import _normalize_doi, track_forward_citations
from paperlab.enrich.identifiers import (
    encode_path_segment,
    encode_s2_id,
    normalize_doi,
    validate_arxiv_id,
    validate_doi,
    validate_pmcid,
    validate_s2_id,
)
from paperlab.parsing.pdf_utils import extract_doi

# --- Shared validator unit tests ---


@pytest.mark.parametrize("pmcid", ["PMC1234567", "PMC1", "PMC99999999"])
def test_validate_pmcid_accepts_valid(pmcid: str):
    assert validate_pmcid(pmcid) == pmcid


@pytest.mark.parametrize(
    "pmcid",
    [
        "",
        None,
        "1234567",
        "pmc1234567",
        "PMC1234567\n",
        "PMC123/fullTextXML",
        "../../canary_pmc#",
        "PMC123?foo=bar",
        "PMC123#frag",
        "PMC 123",
    ],
)
def test_validate_pmcid_rejects_invalid(pmcid):
    assert validate_pmcid(pmcid) is None


@pytest.mark.parametrize("arxiv_id", ["2401.12345", "2401.1234", "2401.12345v2", "1905.00001v10"])
def test_validate_arxiv_id_accepts_valid(arxiv_id: str):
    assert validate_arxiv_id(arxiv_id) == arxiv_id


@pytest.mark.parametrize(
    "arxiv_id",
    [
        "",
        None,
        "arXiv:2401.12345",
        "2401.12345\n",
        "2401.12345/../canary",
        "../../canary",
        "2401.12345?foo=1",
        "2401.12345#frag",
        "2401.123",
        "2401.123456",
        "2401.12345v",
    ],
)
def test_validate_arxiv_id_rejects_invalid(arxiv_id):
    assert validate_arxiv_id(arxiv_id) is None


@pytest.mark.parametrize(
    "s2_id",
    [
        "649def34f8be52c8b66281af98ae884c09aef38b",
        "s2-seed-id",
        "S2_123",
        "CorpusId:123456",
        "PMID:12345678",
        "PMCID:PMC1234567",
        "ARXIV:2401.12345v1",
        "MAG:987654321",
        "ACL:P18-1001",
    ],
)
def test_validate_s2_id_accepts_valid(s2_id: str):
    assert validate_s2_id(s2_id) == s2_id


@pytest.mark.parametrize(
    "s2_id",
    [
        "",
        None,
        "../../canary_s2_citations#",
        "../other",
        "abc/def",
        "abc\\def",
        "abc?limit=1",
        "abc#frag",
        "abc def",
        "abc\ndef",
        "abc\x00def",
        "UnknownPrefix:123",
        "CorpusId:abc",
        "PMCID:../../canary",
        "ARXIV:../../canary",
        "ACL:../canary",
        "DOI:10.1234/abc",
    ],
)
def test_validate_s2_id_rejects_invalid(s2_id):
    assert validate_s2_id(s2_id) is None


@pytest.mark.parametrize(
    "doi",
    [
        "10.1038/s41586-024-07146-0",
        "10.1016/j.cell.2024.01.001",
        "10.1002/(SICI)1097-0258(19980815)17:15/16;1661",
        "10.1234/a/b/c",
        "10.123456789/foo-bar_baz.1:2;3(4)",
    ],
)
def test_validate_doi_accepts_valid(doi: str):
    assert validate_doi(doi) == doi
    assert normalize_doi(f"https://doi.org/{doi}") == doi
    assert _normalize_doi(f"doi:{doi}") == doi


@pytest.mark.parametrize(
    "doi",
    [
        "",
        None,
        "10.1234/../../../canary_endpoint",
        "10.1234/foo/..",
        "10.1234/foo..bar",
        "10.1234/./foo",
        "10.1234/foo?bar=1",
        "10.1234/foo#frag",
        "10.1234/foo bar",
        "10.1234/foo\tbar",
        "10.1234/foo\nbar",
        "10.1234/foo\x00bar",
        "10.1234/foo\\bar",
        "10.123/too-short-registrant",
        "not-a-doi",
        "https://doi.org/10.1234/../../../canary_endpoint",
        "doi:10.1234/abc?x=1",
        "http://dx.doi.org/10.1234/abc#frag",
    ],
)
def test_validate_and_normalize_doi_reject_invalid(doi):
    assert validate_doi(doi) is None
    assert normalize_doi(doi) is None
    assert _normalize_doi(doi) is None


def test_encode_path_segment_encodes_reserved_chars():
    assert encode_path_segment("10.1002/(SICI)1097-0258/1998;17:15") == (
        "10.1002%2F%28SICI%291097-0258%2F1998%3B17%3A15"
    )
    assert encode_s2_id("CorpusId:12345") == "CorpusId:12345"
    assert encode_s2_id("s2-seed-id") == "s2-seed-id"


# --- extract_doi tests ---


def test_extract_doi_rejects_traversal_query_and_fragment():
    assert extract_doi("Reference DOI: 10.1234/../../../canary_endpoint end") is None
    assert extract_doi("Reference DOI: 10.1234/abc/.. end") is None
    assert extract_doi("Reference DOI: 10.1234/abc?foo=bar end") is None
    assert extract_doi("Reference DOI: 10.1234/abc#frag end") is None


def test_extract_doi_accepts_valid_dois_with_punctuation():
    assert extract_doi("See DOI: 10.1038/s41586-024-07146-0.") == "10.1038/s41586-024-07146-0"
    assert extract_doi("Published at (10.1016/j.cell.2024.01.001).") == "10.1016/j.cell.2024.01.001"
    assert (
        extract_doi("DOI: 10.1002/(SICI)1097-0258/1998;17:15, next word")
        == "10.1002/(SICI)1097-0258/1998;17:15"
    )
    # Skips malformed first match and finds valid subsequent DOI
    assert (
        extract_doi("Bad 10.1234/../../../canary and good 10.1038/s41586-024-07146-0.")
        == "10.1038/s41586-024-07146-0"
    )


# --- Client-level unit tests (mocked get_json) ---


def test_clients_reject_malformed_identifiers_without_http_calls(monkeypatch):
    calls: list[tuple] = []

    def _fail_get_json(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("get_json must not be called for invalid identifiers")

    for module in (
        pmc_client,
        openalex_client,
        crossref_client,
        unpaywall_client,
        semanticscholar_client,
    ):
        monkeypatch.setattr(module, "get_json", _fail_get_json)

    assert pmc_client.fetch_fulltext_xml("../../canary_pmc#") is None
    assert openalex_client.resolve_by_doi("10.1234/../../../canary_endpoint") is None
    assert crossref_client.resolve_by_doi("10.1234/../../../canary_endpoint") is None
    assert unpaywall_client.check_oa("10.1234/../../../canary_endpoint", "a@b.com") is None
    assert semanticscholar_client.resolve_by_doi("10.1234/../../../canary_endpoint", api_key="secret") is None
    assert semanticscholar_client.resolve_by_arxiv("../../canary_arxiv#", api_key="secret") is None
    assert (
        semanticscholar_client.get_forward_citations("../../canary_s2_citations#", 2020, 2026, 10, api_key="secret")
        == []
    )
    assert semanticscholar_client._resolve("DOI:10.1234/../../../canary", "secret") is None
    assert semanticscholar_client._resolve("ARXIV:../../canary", "secret") is None
    assert semanticscholar_client._resolve("../../canary#", "secret") is None
    assert calls == []


def test_clients_percent_encode_valid_identifiers(monkeypatch):
    captured_urls: list[str] = []

    def _fake_get_json(url: str, **kwargs):
        captured_urls.append(url)
        return type(
            "Resp",
            (),
            {
                "status_code": 404,
                "text": "",
                "raise_for_status": lambda self: None,
                "json": lambda self: {"data": []},
            },
        )()

    for module in (
        pmc_client,
        openalex_client,
        crossref_client,
        unpaywall_client,
        semanticscholar_client,
    ):
        monkeypatch.setattr(module, "get_json", _fake_get_json)

    complex_doi = "10.1002/(SICI)1097-0258/1998;17:15"
    encoded_doi = "10.1002%2F%28SICI%291097-0258%2F1998%3B17%3A15"

    assert pmc_client.fetch_fulltext_xml("PMC1234567") is None
    assert openalex_client.resolve_by_doi(complex_doi) is None
    assert crossref_client.resolve_by_doi(complex_doi) is None
    assert unpaywall_client.check_oa(complex_doi, "a@b.com") is None
    assert semanticscholar_client.resolve_by_doi(complex_doi, api_key="secret") is None
    assert semanticscholar_client.resolve_by_arxiv("2401.12345v2", api_key="secret") is None
    assert semanticscholar_client.get_forward_citations("649def34f8be52c8b66281af98ae884c09aef38b", 2020, 2026, 5) == []

    assert captured_urls == [
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1234567/fullTextXML",
        f"https://api.openalex.org/works/doi:{encoded_doi}",
        f"https://api.crossref.org/works/{encoded_doi}",
        f"https://api.unpaywall.org/v2/{encoded_doi}",
        f"https://api.semanticscholar.org/graph/v1/paper/DOI:{encoded_doi}",
        "https://api.semanticscholar.org/graph/v1/paper/ARXIV:2401.12345v2",
        "https://api.semanticscholar.org/graph/v1/paper/649def34f8be52c8b66281af98ae884c09aef38b/citations",
    ]


# --- Localhost HTTP server end-to-end verification test ---


def _write_project_files(project_root: Path) -> None:
    prompts_dir = project_root / "configs" / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    (project_root / "configs" / "app.yaml").write_text(
        "\n".join(
            [
                "database:",
                "  path: db/papers.db",
                "paths:",
                "  parsed_dir: data/parsed",
                "  cache_dir: data/cache",
                "  export_dir: data/exports",
                "  logs_dir: data/logs",
                "llm:",
                "  summary_model: glm-5.1",
                "  qa_model: glm-5.1",
                "  lang: zh",
                "  max_retries: 2",
                "citations:",
                "  default_year_start: 2024",
                "  default_year_end: 2026",
                "  default_max_results: 30",
                "  download_oa_only: true",
                "export:",
                "  summary_file: data/exports/summary.md",
                "  qa_file: data/exports/QA.md",
            ]
        ),
        encoding="utf-8",
    )
    for filename in (
        "summary_system_v1.txt",
        "summary_user_v1.txt",
        "qa_system_v1.txt",
        "qa_user_v1.txt",
    ):
        (prompts_dir / filename).write_text("placeholder", encoding="utf-8")


def test_localhost_server_blocks_traversal_and_truncation(monkeypatch):
    recorded: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            recorded.append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                }
            )
            body = json.dumps({"data": [], "results": [], "message": {"items": []}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(openalex_client, "_BASE", base)
    monkeypatch.setattr(semanticscholar_client, "_BASE", f"{base}/graph/v1")
    monkeypatch.setattr(crossref_client, "_BASE", f"{base}/works")
    monkeypatch.setattr(unpaywall_client, "_BASE", f"{base}/v2")
    monkeypatch.setattr(pmc_client, "_EPMC_BASE", f"{base}/europepmc/webservices/rest")
    monkeypatch.setattr(pubmed_client, "_BASE", f"{base}/entrez/eutils")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-s2-secret")
    monkeypatch.setenv("UNPAYWALL_EMAIL", "test@example.com")

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    doi_input = "10.1234/../../../canary_endpoint"
    s2_input = "../../canary_s2_citations#"
    pmc_input = "../../canary_pmc#"

    try:
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(project_root)
        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, doi, s2_paper_id, parse_status, enrich_status, "
                "summary_status, qa_status, graph_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (f"paper-{uuid4()}", "", doi_input, s2_input, now, now),
            )
            paper_id = cursor.lastrowid
            conn.commit()

        citing_ids = track_forward_citations(project_root, paper_id)
        assert citing_ids == []

        assert pmc_client.fetch_fulltext_xml(pmc_input) is None
        assert unpaywall_client.check_oa(doi_input, "test@example.com") is None
        assert semanticscholar_client.resolve_by_arxiv("../../canary_arxiv#", api_key="test-s2-secret") is None

        # No crafted path-interpolated request may hit the server or leak x-api-key
        for req in recorded:
            url_path = req["path"].split("?", 1)[0]
            assert "canary_endpoint" not in url_path
            assert "canary_s2_citations" not in url_path
            assert "canary_pmc" not in url_path
            assert "canary_arxiv" not in url_path
            assert url_path == "/entrez/eutils/esearch.fcgi"
            assert "x-api-key" not in req["headers"]

        # Valid identifiers still work and stay confined to their expected endpoint prefixes
        recorded.clear()
        valid_doi = "10.1002/(SICI)1097-0258/1998;17:15"
        encoded_doi = "10.1002%2F%28SICI%291097-0258%2F1998%3B17%3A15"
        openalex_client.resolve_by_doi(valid_doi)
        crossref_client.resolve_by_doi(valid_doi)
        unpaywall_client.check_oa(valid_doi, "test@example.com")
        semanticscholar_client.resolve_by_doi(valid_doi, api_key="test-s2-secret")
        semanticscholar_client.get_forward_citations("649def34f8be52c8b66281af98ae884c09aef38b", 2024, 2026, 5)
        pmc_client.fetch_fulltext_xml("PMC1234567")

        paths = [r["path"].split("?", 1)[0] for r in recorded]
        assert paths == [
            f"/works/doi:{encoded_doi}",
            f"/works/{encoded_doi}",
            f"/v2/{encoded_doi}",
            f"/graph/v1/paper/DOI:{encoded_doi}",
            "/graph/v1/paper/649def34f8be52c8b66281af98ae884c09aef38b/citations",
            "/europepmc/webservices/rest/PMC1234567/fullTextXML",
        ]
    finally:
        server.shutdown()
        server.server_close()
        shutil.rmtree(project_root, ignore_errors=True)
