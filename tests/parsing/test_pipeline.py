from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import types
from pathlib import Path
from uuid import uuid4

import pytest

from paperlab.parsing.canonical import CanonicalPaper, CanonicalSection
from paperlab.parsing.deepxiv_parser import DeepXivRecoverableError


def _sample_paper(source: str, arxiv_id: str | None = None) -> CanonicalPaper:
    return CanonicalPaper(
        source=source,
        paper_id="paper-test",
        title="Sample Title",
        authors=[{"name": "Alice"}],
        abstract="Sample abstract",
        year=2025,
        venue="arXiv",
        doi=None,
        arxiv_id=arxiv_id,
        sections=[
            CanonicalSection(name="Introduction", text="Intro text", order=1),
            CanonicalSection(name="Method", text="Method text", order=2),
        ],
        references_raw=["Ref A"],
        full_text="Intro text\nMethod text",
        parse_quality=0.95,
    )


def test_parse_document_routes_arxiv_pdf_to_deepxiv(monkeypatch) -> None:
    calls: list[str] = []

    def fake_read_pdf_head_text(_path, max_pages=2):
        return "This paper is on arXiv:2501.12345 and has structured text."

    def fake_deepxiv(arxiv_id: str, token: str | None = None):
        calls.append(f"deepxiv:{arxiv_id}:{token}")
        return _sample_paper(source="deepxiv", arxiv_id=arxiv_id)

    def fail_pymupdf(_path):
        raise AssertionError("PyMuPDF fallback should not be used when DeepXiv succeeds")

    monkeypatch.setattr("paperlab.parsing.pipeline.read_pdf_head_text", fake_read_pdf_head_text)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_arxiv_paper", fake_deepxiv)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_pdf", fail_pymupdf)

    from paperlab.parsing.pipeline import parse_document

    result = parse_document("dummy.pdf", deepxiv_token="token-123")

    assert result.source == "deepxiv"
    assert result.arxiv_id == "2501.12345"
    assert calls == ["deepxiv:2501.12345:token-123"]


def test_parse_document_falls_back_to_pymupdf_when_deepxiv_fails(monkeypatch) -> None:
    def fake_read_pdf_head_text(_path, max_pages=2):
        return "arXiv:2502.54321"

    def fail_deepxiv(_arxiv_id: str, token: str | None = None):
        raise DeepXivRecoverableError("DeepXiv unavailable")

    def fake_pymupdf(_path):
        return _sample_paper(source="pymupdf")

    monkeypatch.setattr("paperlab.parsing.pipeline.read_pdf_head_text", fake_read_pdf_head_text)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_arxiv_paper", fail_deepxiv)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_pdf", fake_pymupdf)

    from paperlab.parsing.pipeline import parse_document

    result = parse_document("dummy.pdf", deepxiv_token="token-123")

    assert result.source == "pymupdf"
    assert result.title == "Sample Title"


def test_canonical_paper_normalizes_to_expected_shape() -> None:
    paper = _sample_paper(source="deepxiv", arxiv_id="2501.12345")

    payload = paper.to_dict()

    assert payload["paper_id"] == "paper-test"
    assert payload["title"] == "Sample Title"
    assert payload["sections"] == [
        {"name": "Introduction", "text": "Intro text", "order": 1},
        {"name": "Method", "text": "Method text", "order": 2},
    ]
    assert payload["references_raw"] == ["Ref A"]
    assert payload["parse_quality"] == 0.95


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
                "  summary_model: gpt-5.4",
                "  qa_model: gpt-5.4",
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


def test_parse_document_uses_deepxiv_search_for_plain_query(monkeypatch) -> None:
    calls: list[str] = []

    def fake_search(query: str, token: str | None = None):
        calls.append(f"search:{query}:{token}")
        return "2503.11111"

    def fake_parse(arxiv_id: str, token: str | None = None):
        calls.append(f"parse:{arxiv_id}:{token}")
        return _sample_paper(source="deepxiv", arxiv_id=arxiv_id)

    monkeypatch.setattr("paperlab.parsing.pipeline.search_arxiv_paper", fake_search)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_arxiv_paper", fake_parse)

    from paperlab.parsing.pipeline import parse_document

    result = parse_document("batch size invariance", deepxiv_token="token-xyz")

    assert result.arxiv_id == "2503.11111"
    assert calls == [
        "search:batch size invariance:token-xyz",
        "parse:2503.11111:token-xyz",
    ]


def test_parse_and_persist_writes_sections_and_parsed_json(monkeypatch) -> None:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        from paperlab.parsing.pipeline import parse_and_persist

        db_path = init_project(project_root)
        now = "2026-04-10T00:00:00+00:00"

        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO papers (
                    paper_uid,
                    parse_status,
                    enrich_status,
                    summary_status,
                    qa_status,
                    graph_status,
                    created_at,
                    updated_at
                )
                VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)
                """,
                ("paper-123", now, now),
            )
            paper_row_id = cursor.lastrowid
            conn.commit()

        monkeypatch.setattr(
            "paperlab.parsing.pipeline.parse_document",
            lambda input_path, deepxiv_token=None: _sample_paper(
                source="deepxiv",
                arxiv_id="2501.12345",
            ),
        )
        monkeypatch.setattr(
            "paperlab.enrich.biomed_pre_enrich.pre_enrich_biomed_metadata",
            lambda *args, **kwargs: None,
        )

        canonical = parse_and_persist(
            project_root=project_root,
            paper_id=paper_row_id,
            input_path="anything.pdf",
        )

        parsed_json_path = project_root / "data" / "parsed" / f"{paper_row_id}.json"
        assert parsed_json_path.exists()
        assert canonical.title == "Sample Title"

        payload = json.loads(parsed_json_path.read_text(encoding="utf-8"))
        assert payload["title"] == "Sample Title"
        assert len(payload["sections"]) == 2

        with sqlite3.connect(db_path) as conn:
            section_rows = conn.execute(
                "SELECT section_name, text_content, section_order FROM sections WHERE paper_id = ? ORDER BY section_order",
                (paper_row_id,),
            ).fetchall()
            paper_rows = conn.execute(
                "SELECT canonical_title, abstract, arxiv_id, year, venue, doi, parse_quality, parse_status FROM papers WHERE id = ?",
                (paper_row_id,),
            ).fetchall()

        assert section_rows == [
            ("Introduction", "Intro text", 1),
            ("Method", "Method text", 2),
        ]
        assert paper_rows == [("Sample Title", "Sample abstract", "2501.12345", 2025, "arXiv", None, 0.95, "done")]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_and_persist_pre_enriches_biomed_metadata_and_uses_pmc(monkeypatch) -> None:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        from paperlab.parsing.pipeline import parse_and_persist

        db_path = init_project(project_root)
        now = "2026-04-10T00:00:00+00:00"

        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO papers (
                    paper_uid,
                    parse_status,
                    enrich_status,
                    summary_status,
                    qa_status,
                    graph_status,
                    citation_status,
                    created_at,
                    updated_at
                )
                VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)
                """,
                ("paper-biomed", now, now),
            )
            paper_row_id = cursor.lastrowid
            conn.commit()

        monkeypatch.setattr(
            "paperlab.parsing.pipeline.read_pdf_head_text",
            lambda _path, max_pages=2: "Nature Medicine\nhttps://doi.org/10.1038/s41591-026-04247-3",
        )
        monkeypatch.setattr(
            "paperlab.enrich.biomed_pre_enrich.read_pdf_head_text",
            lambda _path, max_pages=2: "Nature Medicine\nhttps://doi.org/10.1038/s41591-026-04247-3",
        )
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_doi",
            lambda doi, api_key='': {
                "pmid": "41862772",
                "pmcid": "PMC1234567",
                "doi": "10.1038/s41591-026-04247-3",
                "journal": "Nature Medicine",
                "publication_type": "Journal Article",
                "mesh_terms": ["Heart Failure", "Smartwatch"],
                "title": "Remote monitoring of heart failure exacerbations using a smartwatch",
            },
        )
        monkeypatch.setattr(
            "paperlab.enrich.pmc_client.fetch_fulltext_xml",
            lambda pmcid: "<article></article>",
        )
        monkeypatch.setattr(
            "paperlab.enrich.pmc_client.parse_jats_xml",
            lambda xml_text: CanonicalPaper(
                source="pmc",
                paper_id="pmc-paper",
                title="Remote monitoring of heart failure exacerbations using a smartwatch",
                authors=[{"name": "Author"}],
                abstract="Structured abstract",
                year=2026,
                venue="Nature Medicine",
                doi="10.1038/s41591-026-04247-3",
                arxiv_id=None,
                sections=[CanonicalSection(name="Introduction", text="Intro", order=1)],
                references_raw=[],
                full_text="Intro",
                parse_quality=1.0,
            ),
        )

        canonical = parse_and_persist(
            project_root=project_root,
            paper_id=paper_row_id,
            input_path="biomed.pdf",
        )

        assert canonical.source == "pmc"

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT pmid, pmcid, journal, publication_type, mesh_terms, parse_status FROM papers WHERE id = ?",
                (paper_row_id,),
            ).fetchone()

        assert row[0] == "41862772"
        assert row[1] == "PMC1234567"
        assert row[2] == "Nature Medicine"
        assert row[3] == "Journal Article"
        assert json.loads(row[4]) == ["Heart Failure", "Smartwatch"]
        assert row[5] == "done"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_document_does_not_hide_unexpected_deepxiv_errors(monkeypatch) -> None:
    def fake_read_pdf_head_text(_path, max_pages=2):
        return "arXiv:2504.00001"

    def unexpected_deepxiv_bug(_arxiv_id: str, token: str | None = None):
        raise ValueError("unexpected parser bug")

    def fail_pymupdf(_path):
        raise AssertionError("PyMuPDF fallback should not run on unexpected DeepXiv bugs")

    monkeypatch.setattr("paperlab.parsing.pipeline.read_pdf_head_text", fake_read_pdf_head_text)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_arxiv_paper", unexpected_deepxiv_bug)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_pdf", fail_pymupdf)

    from paperlab.parsing.pipeline import parse_document

    with pytest.raises(ValueError, match="unexpected parser bug"):
        parse_document("dummy.pdf", deepxiv_token="token-123")


def test_parse_arxiv_paper_ignores_unmatched_list_entries(monkeypatch) -> None:
    class FakeReader:
        def __init__(self, token=None):
            self.token = token

        def head(self, arxiv_id):
            return {
                "title": "Phasic Policy Gradient",
                "abstract": "Abstract",
                "authors": [{"name": "Author"}],
                "year": 2020,
                "venue": "arXiv",
                "doi": None,
            }

        def json(self, arxiv_id):
            return {
                "arxiv_id": arxiv_id,
                "data": {
                    "heading": {"content": "Heading"},
                    "Introduction": {"content": "Intro"},
                    "Method": {"content": "Method"},
                    "unmatched": [{"content": "Loose fragment"}],
                },
            }

    fake_sdk = types.SimpleNamespace(
        APIError=RuntimeError,
        NotFoundError=RuntimeError,
        Reader=FakeReader,
    )
    monkeypatch.setitem(sys.modules, "deepxiv_sdk", fake_sdk)

    from paperlab.parsing.deepxiv_parser import parse_arxiv_paper

    paper = parse_arxiv_paper("2009.04416", token="dummy-token")

    assert paper.title == "Phasic Policy Gradient"
    assert [section.name for section in paper.sections] == ["Introduction", "Method"]
    assert "Loose fragment" not in paper.full_text


def test_parse_document_does_not_use_reference_arxiv_id_from_late_pages(monkeypatch) -> None:
    def fake_head_text(_path, max_pages=2):
        return "On the Spectral Bias of Neural Networks\\nNo arXiv id on the front page."

    def fail_deepxiv(*args, **kwargs):
        raise AssertionError("DeepXiv should not run when only reference sections contain arXiv IDs")

    def fake_pymupdf(_path):
        return _sample_paper(source="pymupdf")

    monkeypatch.setattr("paperlab.parsing.pipeline.read_pdf_head_text", fake_head_text)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_arxiv_paper", fail_deepxiv)
    monkeypatch.setattr("paperlab.parsing.pipeline.parse_pdf", fake_pymupdf)

    from paperlab.parsing.pipeline import parse_document

    result = parse_document("dummy.pdf", deepxiv_token="token-123")

    assert result.source == "pymupdf"


def test_parse_and_persist_continues_when_biomed_pre_enrich_lookup_fails(monkeypatch) -> None:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        import requests

        from paperlab.cli.init_cmd import init_project
        from paperlab.parsing.pipeline import parse_and_persist

        db_path = init_project(project_root)
        now = "2026-04-10T00:00:00+00:00"

        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO papers (
                    paper_uid,
                    parse_status,
                    enrich_status,
                    summary_status,
                    qa_status,
                    graph_status,
                    citation_status,
                    created_at,
                    updated_at
                )
                VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)
                """,
                ("paper-pre-enrich-fail", now, now),
            )
            paper_row_id = cursor.lastrowid
            conn.commit()

        monkeypatch.setattr(
            "paperlab.enrich.biomed_pre_enrich.read_pdf_head_text",
            lambda _path, max_pages=2: "Nature Medicine\n10.1038/test",
        )
        monkeypatch.setattr(
            "paperlab.enrich.biomed_pre_enrich.extract_doi",
            lambda text: "10.1038/test",
        )
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_doi",
            lambda *args, **kwargs: (_ for _ in ()).throw(requests.RequestException("pubmed down")),
        )
        monkeypatch.setattr(
            "paperlab.parsing.pipeline.parse_document",
            lambda input_path, deepxiv_token=None: _sample_paper(source="pymupdf"),
        )

        canonical = parse_and_persist(project_root, paper_row_id, "anything.pdf")

        assert canonical.source == "pymupdf"
        with sqlite3.connect(db_path) as conn:
            status = conn.execute(
                "SELECT parse_status FROM papers WHERE id = ?",
                (paper_row_id,),
            ).fetchone()[0]
        assert status == "done"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def _create_synthetic_pdf(
    pdf_path: Path,
    pages_lines: list[list[str]],
    *,
    title: str = "Synthetic Test Paper",
    author: str = "Alice Smith; Bob Jones",
) -> None:
    import fitz

    doc = fitz.open()
    doc.set_metadata({"title": title, "author": author})
    for lines in pages_lines:
        page = doc.new_page()
        y = 72
        for line in lines:
            page.insert_text((72, y), line, fontsize=11)
            y += 18
    doc.save(pdf_path)
    doc.close()


def _insert_pending_paper(db_path: Path, paper_uid: str) -> int:
    now = "2026-04-10T00:00:00+00:00"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO papers (
                paper_uid,
                parse_status,
                enrich_status,
                summary_status,
                qa_status,
                graph_status,
                citation_status,
                created_at,
                updated_at
            )
            VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)
            """,
            (paper_uid, now, now),
        )
        paper_row_id = cursor.lastrowid
        conn.commit()
    return int(paper_row_id)


def test_parse_and_persist_reuses_single_pdf_handle_and_single_pass_dict(monkeypatch) -> None:
    import fitz

    from paperlab.cli.init_cmd import init_project
    from paperlab.parsing.pipeline import parse_and_persist
    from paperlab.parsing.pymupdf_parser import parse_pdf

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        db_path = init_project(project_root)
        paper_row_id = _insert_pending_paper(db_path, "paper-single-pass")
        pdf_path = project_root / "synthetic_5p.pdf"
        pages_lines = [
            [
                "Single-Pass PDF Parsing Evaluation",
                "DOI: 10.1000/test.2026.001",
                "Abstract",
                "We evaluate single-pass dict extraction in PaperWeave.",
                "1. Introduction",
                "Introductory paragraph on page one.",
            ],
            [
                "2. Method",
                "Methodology details on page two.",
            ],
            [],  # Empty page
            [
                "3. Results",
                "Benchmark results on page four.",
            ],
            [
                "4. Conclusion",
                "Concluding remarks on page five.",
            ],
        ]
        _create_synthetic_pdf(pdf_path, pages_lines, title="Single-Pass PDF Parsing Evaluation")

        expected_standalone = parse_pdf(pdf_path)

        opened_docs: list[fitz.Document] = []
        get_text_modes: list[str] = []
        orig_open = fitz.open
        orig_get_text = fitz.Page.get_text

        def counted_open(*args, **kwargs):
            doc = orig_open(*args, **kwargs)
            opened_docs.append(doc)
            return doc

        def counted_get_text(self, option="text", *args, **kwargs):
            get_text_modes.append(option)
            return orig_get_text(self, option, *args, **kwargs)

        monkeypatch.setattr(fitz, "open", counted_open)
        monkeypatch.setattr(fitz.Page, "get_text", counted_get_text)
        monkeypatch.setattr("paperlab.enrich.pubmed_client.resolve_by_doi", lambda doi, api_key="": None)
        monkeypatch.setattr("paperlab.enrich.pubmed_client.resolve_by_title", lambda title, api_key="": None)

        canonical = parse_and_persist(project_root, paper_row_id, pdf_path)

        assert len(opened_docs) == 1
        assert opened_docs[0].is_closed
        assert len(get_text_modes) == len(pages_lines)
        assert get_text_modes == ["dict"] * len(pages_lines)

        assert canonical.source == "pymupdf"
        assert canonical.title == "Single-Pass PDF Parsing Evaluation"
        assert canonical.abstract == expected_standalone.abstract
        assert "single-pass dict extraction" in canonical.abstract
        assert canonical.doi is None
        assert canonical.arxiv_id is None
        assert [s.name for s in canonical.sections] == [s.name for s in expected_standalone.sections]
        assert [s.text for s in canonical.sections] == [s.text for s in expected_standalone.sections]
        assert canonical.full_text == expected_standalone.full_text
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_and_persist_short_pdf_and_early_return_close_handle(monkeypatch) -> None:
    import fitz

    from paperlab.cli.init_cmd import init_project
    from paperlab.parsing.pipeline import parse_and_persist

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        db_path = init_project(project_root)

        # Case 1: Short 1-page PDF (< 2 head pages)
        short_paper_id = _insert_pending_paper(db_path, "paper-short-1p")
        short_pdf = project_root / "short_1p.pdf"
        _create_synthetic_pdf(
            short_pdf,
            [
                [
                    "Short Note Paper",
                    "Abstract",
                    "A concise one-page paper.",
                    "1. Introduction",
                    "Short intro body.",
                ]
            ],
            title="Short Note Paper",
        )

        # Case 2: 5-page arXiv PDF that returns early via DeepXiv after reading head pages
        arxiv_paper_id = _insert_pending_paper(db_path, "paper-arxiv-5p")
        arxiv_pdf = project_root / "arxiv_5p.pdf"
        _create_synthetic_pdf(
            arxiv_pdf,
            [
                ["arXiv:2501.99999", "Title on Page 1"],
                ["Page 2 text"],
                ["Page 3 should not be read"],
                ["Page 4 should not be read"],
                ["Page 5 should not be read"],
            ],
            title="ArXiv Early Return",
        )

        # Case 3: 5-page biomed PDF that returns early via PMC after reading head pages
        pmc_paper_id = _insert_pending_paper(db_path, "paper-pmc-5p")
        pmc_pdf = project_root / "pmc_5p.pdf"
        _create_synthetic_pdf(
            pmc_pdf,
            [
                ["Nature Medicine", "https://doi.org/10.1038/s41591-026-99999-0"],
                ["Page 2 biomed text"],
                ["Page 3 should not be read"],
                ["Page 4 should not be read"],
                ["Page 5 should not be read"],
            ],
            title="Biomed PMC Early Return",
        )

        orig_open = fitz.open
        orig_get_text = fitz.Page.get_text
        opened_docs: list[fitz.Document] = []
        get_text_calls = 0

        def counted_open(*args, **kwargs):
            doc = orig_open(*args, **kwargs)
            opened_docs.append(doc)
            return doc

        def counted_get_text(self, *args, **kwargs):
            nonlocal get_text_calls
            get_text_calls += 1
            return orig_get_text(self, *args, **kwargs)

        monkeypatch.setattr(fitz, "open", counted_open)
        monkeypatch.setattr(fitz.Page, "get_text", counted_get_text)
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_doi",
            lambda doi, api_key="": (
                {
                    "pmid": "99999999",
                    "pmcid": "PMC9999999",
                    "doi": doi,
                    "journal": "Nature Medicine",
                    "publication_type": "Journal Article",
                    "mesh_terms": ["Biomedical"],
                    "title": "Biomed PMC Early Return",
                }
                if doi == "10.1038/s41591-026-99999-0"
                else None
            ),
        )
        monkeypatch.setattr("paperlab.enrich.pubmed_client.resolve_by_title", lambda title, api_key="": None)
        monkeypatch.setattr(
            "paperlab.parsing.pipeline.parse_arxiv_paper",
            lambda arxiv_id, token=None: _sample_paper(source="deepxiv", arxiv_id=arxiv_id),
        )
        monkeypatch.setattr("paperlab.enrich.pmc_client.fetch_fulltext_xml", lambda pmcid: "<article/>")
        monkeypatch.setattr(
            "paperlab.enrich.pmc_client.parse_jats_xml",
            lambda xml_text: _sample_paper(source="pmc"),
        )

        # Verify short 1-page PDF
        short_canonical = parse_and_persist(project_root, short_paper_id, short_pdf)
        assert len(opened_docs) == 1
        assert opened_docs[0].is_closed
        assert get_text_calls == 1
        assert short_canonical.title == "Short Note Paper"
        assert "concise one-page paper" in short_canonical.abstract

        # Verify arXiv early return reads only first 2 pages and closes handle
        opened_docs.clear()
        get_text_calls = 0
        arxiv_canonical = parse_and_persist(project_root, arxiv_paper_id, arxiv_pdf)
        assert len(opened_docs) == 1
        assert opened_docs[0].is_closed
        assert get_text_calls == 2
        assert arxiv_canonical.source == "deepxiv"
        assert arxiv_canonical.arxiv_id == "2501.99999"

        # Verify PMC early return reads only first 2 pages, resolves DOI, and closes handle
        opened_docs.clear()
        get_text_calls = 0
        pmc_canonical = parse_and_persist(project_root, pmc_paper_id, pmc_pdf)
        assert len(opened_docs) == 1
        assert opened_docs[0].is_closed
        assert get_text_calls == 2
        assert pmc_canonical.source == "pmc"
        assert pmc_canonical.doi == "10.1038/s41591-026-99999-0"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_and_persist_skips_pubmed_for_non_biomedical_arxiv_pdf(monkeypatch) -> None:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        from paperlab.parsing.pipeline import parse_and_persist

        db_path = init_project(project_root)
        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            paper_row_id = conn.execute(
                """
                INSERT INTO papers (
                    paper_uid, parse_status, enrich_status, summary_status,
                    qa_status, graph_status, citation_status, created_at, updated_at
                )
                VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)
                """,
                ("paper-arxiv-cs", now, now),
            ).lastrowid
            conn.commit()

        pubmed_calls: list[str] = []
        head_reads = 0

        def fake_head(_path, max_pages=2):
            nonlocal head_reads
            head_reads += 1
            return (
                "Scaling Laws for Distributed Reinforcement Learning\n"
                "arXiv:2501.12345 [cs.LG]\n"
                "https://doi.org/10.48550/arXiv.2501.12345"
            )

        monkeypatch.setattr("paperlab.enrich.biomed_pre_enrich.read_pdf_head_text", fake_head)
        monkeypatch.setattr("paperlab.parsing.pipeline.read_pdf_head_text", fake_head)
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_doi",
            lambda *args, **kwargs: pubmed_calls.append("doi") or None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_title",
            lambda *args, **kwargs: pubmed_calls.append("title") or None,
        )
        monkeypatch.setattr(
            "paperlab.parsing.pipeline.parse_arxiv_paper",
            lambda arxiv_id, token=None: _sample_paper(source="deepxiv", arxiv_id=arxiv_id),
        )

        canonical = parse_and_persist(project_root, paper_row_id, "arxiv_cs.pdf")

        assert canonical.source == "deepxiv"
        assert canonical.arxiv_id == "2501.12345"
        assert pubmed_calls == []
        assert head_reads == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_and_persist_force_pubmed_arxiv_overrides_gating(monkeypatch) -> None:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        from paperlab.parsing.pipeline import parse_and_persist

        db_path = init_project(project_root)
        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            paper_row_id = conn.execute(
                """
                INSERT INTO papers (
                    paper_uid, parse_status, enrich_status, summary_status,
                    qa_status, graph_status, citation_status, created_at, updated_at
                )
                VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)
                """,
                ("paper-arxiv-override", now, now),
            ).lastrowid
            conn.commit()

        pubmed_calls: list[str] = []
        monkeypatch.setattr(
            "paperlab.enrich.biomed_pre_enrich.read_pdf_head_text",
            lambda _path, max_pages=2: "Scaling Laws for Neural Networks\narXiv:2501.99999 [cs.LG]",
        )
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_doi",
            lambda *args, **kwargs: pubmed_calls.append("doi") or None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_title",
            lambda *args, **kwargs: pubmed_calls.append("title") or None,
        )
        monkeypatch.setattr(
            "paperlab.parsing.pipeline.parse_arxiv_paper",
            lambda arxiv_id, token=None: _sample_paper(source="deepxiv", arxiv_id=arxiv_id),
        )

        parse_and_persist(project_root, paper_row_id, "arxiv_cs.pdf", force_pubmed_arxiv=True)

        assert pubmed_calls == ["title"]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_and_persist_runs_pubmed_for_biomedical_arxiv_cue(monkeypatch) -> None:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        from paperlab.parsing.pipeline import parse_and_persist

        db_path = init_project(project_root)
        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            paper_row_id = conn.execute(
                """
                INSERT INTO papers (
                    paper_uid, parse_status, enrich_status, summary_status,
                    qa_status, graph_status, citation_status, created_at, updated_at
                )
                VALUES (?, 'pending', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)
                """,
                ("paper-arxiv-qbio", now, now),
            ).lastrowid
            conn.commit()

        pubmed_calls: list[str] = []
        monkeypatch.setattr(
            "paperlab.enrich.biomed_pre_enrich.read_pdf_head_text",
            lambda _path, max_pages=2: "Protein Folding with Graph Models\narXiv:2501.55555 [q-bio.BM]",
        )
        monkeypatch.setattr(
            "paperlab.enrich.pubmed_client.resolve_by_title",
            lambda title, api_key="": pubmed_calls.append(title) or None,
        )
        monkeypatch.setattr(
            "paperlab.parsing.pipeline.parse_arxiv_paper",
            lambda arxiv_id, token=None: _sample_paper(source="deepxiv", arxiv_id=arxiv_id),
        )

        parse_and_persist(project_root, paper_row_id, "arxiv_qbio.pdf")

        assert pubmed_calls == ["Protein Folding with Graph Models"]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)
