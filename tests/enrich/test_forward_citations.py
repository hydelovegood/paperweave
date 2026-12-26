from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

from paperlab.enrich.forward_citations import (
    _get_paper,
    _resolve,
    select_papers_for_citations,
    track_forward_citations,
)


def _write_project_files(project_root: Path) -> None:
    prompts_dir = project_root / "configs" / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    (project_root / "configs" / "app.yaml").write_text(
        "\n".join([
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
        ]),
        encoding="utf-8",
    )

    for filename in (
        "summary_system_v1.txt",
        "summary_user_v1.txt",
        "qa_system_v1.txt",
        "qa_user_v1.txt",
    ):
        (prompts_dir / filename).write_text("placeholder", encoding="utf-8")


def _insert_classic_paper(db_path: Path, title="Classic Paper", doi=None, arxiv_id=None) -> int:
    now = "2026-04-10T00:00:00+00:00"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO papers (paper_uid, canonical_title, doi, arxiv_id, parse_status, enrich_status, summary_status, qa_status, graph_status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
            (f"paper-{uuid4()}", title, doi, arxiv_id, now, now),
        )
        paper_id = cursor.lastrowid
        conn.commit()
    return paper_id


def _sample_resolved():
    return {
        "openalex_id": "https://openalex.org/W12345",
        "doi": "10.1234/classic",
        "title": "Classic Paper",
        "year": 2023,
        "is_oa": True,
        "oa_url": "https://example.com/classic.pdf",
    }


def _sample_citations():
    return [
        {
            "openalex_id": "https://openalex.org/W11111",
            "doi": "10.1234/citing1",
            "title": "Citing Paper 1",
            "year": 2024,
            "is_oa": True,
            "oa_url": "https://example.com/citing1.pdf",
        },
        {
            "openalex_id": "https://openalex.org/W22222",
            "doi": "10.1234/citing2",
            "title": "Citing Paper 2",
            "year": 2025,
            "is_oa": False,
            "oa_url": None,
        },
    ]


# --- Paper selection test ---

def _attach_file(db_path: Path, paper_id: int) -> None:
    now = "2026-04-10T00:00:00+00:00"
    uid = str(uuid4())
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO files (sha256, path, filename, size_bytes, mtime_utc, imported_at, status) "
            "VALUES (?, ?, ?, 100, ?, ?, 'indexed')",
            (uid, f"/tmp/{uid}.pdf", f"{uid}.pdf", now, now),
        )
        file_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO paper_files (paper_id, file_id, is_primary) VALUES (?, ?, 1)",
            (paper_id, file_id),
        )
        conn.commit()


def test_select_papers_for_citations_returns_eligible():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        eligible_id = _insert_classic_paper(db_path, "Eligible")
        done_id = _insert_classic_paper(db_path, "Already done")
        _attach_file(db_path, eligible_id)
        _attach_file(db_path, done_id)
        # Stub without paper_files link should be excluded even if parse_status='done'
        _insert_classic_paper(db_path, "Unlinked Stub")

        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE papers SET citation_status = 'done' WHERE canonical_title = 'Already done'")
            conn.commit()

        ids = select_papers_for_citations(db_path)
        assert ids == [eligible_id]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


# --- Integration test with mocked APIs ---

def test_track_forward_citations_persists_edges_and_links(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        paper_id = _insert_classic_paper(db_path, doi="10.1234/classic")

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.resolve_by_doi",
            lambda doi, mailto="": _sample_resolved(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.get_forward_citations",
            lambda *a, **kw: _sample_citations(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_arxiv",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: None,
        )

        citing_ids = track_forward_citations(project_root, paper_id)

        assert len(citing_ids) == 2

        with sqlite3.connect(db_path) as conn:
            edges = conn.execute(
                "SELECT citing_paper_id, cited_paper_id, edge_source FROM citation_edges ORDER BY id"
            ).fetchall()
            links = conn.execute(
                "SELECT paper_id, link_type, is_open_access FROM external_links ORDER BY id"
            ).fetchall()
            paper = conn.execute(
                "SELECT enrich_status, citation_status, openalex_id FROM papers WHERE id = ?",
                (paper_id,),
            ).fetchone()
            stub_statuses = conn.execute(
                "SELECT parse_status, enrich_status, summary_status, qa_status, graph_status, citation_status "
                "FROM papers WHERE id IN (?, ?) ORDER BY id",
                (citing_ids[0], citing_ids[1]),
            ).fetchall()

        assert len(edges) == 2
        assert edges[0][1] == paper_id
        assert edges[0][2] == "openalex"

        # download_oa_only=true, only OA PDF is downloadable, but non-OA landing pages are still stored
        assert len(links) == 2
        assert links[0][1] == "oa_pdf"
        assert links[0][2] == 1
        assert links[1][1] == "landing_page"
        assert links[1][2] == 0

        assert paper == ("done", "done", "https://openalex.org/W12345")
        assert stub_statuses == [
            ("skipped", "skipped", "skipped", "skipped", "skipped", "skipped"),
            ("skipped", "skipped", "skipped", "skipped", "skipped", "skipped"),
        ]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_forward_citations_normalizes_doi_landing_urls(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        paper_id = _insert_classic_paper(db_path, doi="https://doi.org/10.1234/classic")

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.resolve_by_doi",
            lambda doi, mailto="": {
                "openalex_id": "https://openalex.org/W12345",
                "doi": "https://doi.org/10.1234/classic",
                "title": "Classic Paper",
                "year": 2023,
                "is_oa": False,
                "oa_url": None,
            },
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.get_forward_citations",
            lambda *a, **kw: [
                {
                    "doi": "https://doi.org/10.1234/citing1",
                    "title": "Citing Paper 1",
                    "year": 2024,
                    "is_oa": False,
                    "oa_url": None,
                }
            ],
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_arxiv",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: None,
        )

        track_forward_citations(project_root, paper_id)

        with sqlite3.connect(db_path) as conn:
            url = conn.execute(
                "SELECT url FROM external_links ORDER BY id DESC LIMIT 1"
            ).fetchone()[0]

        assert url == "https://doi.org/10.1234/citing1"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_citations_stores_non_oa_links_when_configured(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        # Override config to allow non-OA
        (project_root / "configs" / "app.yaml").write_text(
            "\n".join([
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
                "  download_oa_only: false",
                "export:",
                "  summary_file: data/exports/summary.md",
                "  qa_file: data/exports/QA.md",
            ]),
            encoding="utf-8",
        )

        paper_id = _insert_classic_paper(db_path, doi="10.1234/classic")

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.resolve_by_doi",
            lambda doi, mailto="": _sample_resolved(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.get_forward_citations",
            lambda *a, **kw: _sample_citations(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_arxiv",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: None,
        )

        track_forward_citations(project_root, paper_id)

        with sqlite3.connect(db_path) as conn:
            links = conn.execute(
                "SELECT link_type, is_open_access FROM external_links ORDER BY id"
            ).fetchall()

        assert len(links) == 2
        assert links[0] == ("oa_pdf", 1)
        assert links[1] == ("landing_page", 0)
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_citations_deduplicates_by_doi(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        paper_id = _insert_classic_paper(db_path, doi="10.1234/classic")

        # Same citation returned twice (same DOI)
        dup_citations = [
            {"doi": "10.1234/dup", "title": "Dup", "year": 2024, "is_oa": True, "oa_url": "http://a.pdf"},
            {"doi": "10.1234/dup", "title": "Dup", "year": 2024, "is_oa": True, "oa_url": "http://a.pdf"},
        ]

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.resolve_by_doi",
            lambda doi, mailto="": _sample_resolved(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.get_forward_citations",
            lambda *a, **kw: dup_citations,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: None,
        )

        citing_ids = track_forward_citations(project_root, paper_id)

        assert len(citing_ids) == 2
        assert citing_ids[0] == citing_ids[1], "Same DOI should return same paper ID"

        with sqlite3.connect(db_path) as conn:
            paper_count = conn.execute("SELECT COUNT(*) FROM papers WHERE doi = '10.1234/dup'").fetchone()[0]
        assert paper_count == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_get_paper_returns_fields():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        pid = _insert_classic_paper(db_path, "Test Title", doi="10.1/t", arxiv_id="2501.00001")
        paper = _get_paper(db_path, pid)

        assert paper["title"] == "Test Title"
        assert paper["doi"] == "10.1/t"
        assert paper["arxiv_id"] == "2501.00001"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_forward_citations_uses_s2_paper_id_from_db(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, s2_paper_id, parse_status, enrich_status, summary_status, qa_status, graph_status, created_at, updated_at) "
                "VALUES (?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (f"paper-{uuid4()}", "S2 Seed", "s2-seed-id", now, now),
            )
            paper_id = cursor.lastrowid
            conn.commit()

        seen: list[str] = []
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations._resolve",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.get_forward_citations",
            lambda s2_id, *a, **kw: seen.append(s2_id) or [],
        )

        citing_ids = track_forward_citations(project_root, paper_id)

        assert citing_ids == []
        assert seen == ["s2-seed-id"]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_forward_citations_records_failed_task_run(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.citations_cmd import citations_forward_cmd
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        paper_id = _insert_classic_paper(db_path, doi="10.1234/classic")
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations._fetch_citations",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("api boom")),
        )

        citing_ids = citations_forward_cmd(project_root, paper_ids=[paper_id])
        assert citing_ids == []

        with sqlite3.connect(db_path) as conn:
            row = conn.execute(
                "SELECT citation_status FROM papers WHERE id = ?",
                (paper_id,),
            ).fetchone()
            task = conn.execute(
                "SELECT status FROM task_runs WHERE task_name = 'citations' AND target_id = ? ORDER BY id DESC LIMIT 1",
                (str(paper_id),),
            ).fetchone()

        assert row[0] == "failed"
        assert task[0] == "failed"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_resolve_accumulates_ids_from_multiple_sources(monkeypatch):
    monkeypatch.setattr(
        "paperlab.enrich.forward_citations.openalex.resolve_by_doi",
        lambda doi, mailto="": {"openalex_id": "W1", "doi": "10.1/test"},
    )
    monkeypatch.setattr(
        "paperlab.enrich.forward_citations.openalex.resolve_by_title",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "paperlab.enrich.forward_citations.s2.resolve_by_doi",
        lambda doi, api_key="": {"s2_id": "S2-1"},
    )
    monkeypatch.setattr(
        "paperlab.enrich.forward_citations.s2.resolve_by_arxiv",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "paperlab.enrich.forward_citations.s2.resolve_by_title",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "paperlab.enrich.forward_citations.crossref.resolve_by_doi",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "paperlab.enrich.forward_citations.crossref.resolve_by_title",
        lambda *args, **kwargs: None,
    )

    result = _resolve({"title": "T", "doi": "10.1/test", "arxiv_id": None}, "mail@example.com", "s2-key")

    assert result["openalex_id"] == "W1"
    assert result["s2_id"] == "S2-1"


def test_track_forward_citations_falls_back_to_s2_when_openalex_fetch_fails(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, openalex_id, s2_paper_id, parse_status, enrich_status, summary_status, qa_status, graph_status, citation_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (f"paper-{uuid4()}", "Fallback Seed", "W-openalex", "S2-seed", now, now),
            )
            paper_id = cursor.lastrowid
            conn.commit()

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations._resolve",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.get_forward_citations",
            lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("openalex down")),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.get_forward_citations",
            lambda *args, **kwargs: [{"title": "S2 Citing", "doi": "10.1/s2", "year": 2024, "is_oa": False, "oa_url": None}],
        )

        citing_ids = track_forward_citations(project_root, paper_id)

        assert len(citing_ids) == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_citations_deduplicates_without_doi_by_openalex_id(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        paper_id = _insert_classic_paper(db_path, doi="10.1234/classic")

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.resolve_by_doi",
            lambda doi, mailto="": _sample_resolved(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.get_forward_citations",
            lambda *args, **kwargs: [
                {"openalex_id": "https://openalex.org/W99999", "title": "No DOI Paper", "year": 2024, "is_oa": False, "oa_url": None},
                {"openalex_id": "https://openalex.org/W99999", "title": "No DOI Paper", "year": 2024, "is_oa": False, "oa_url": None},
            ],
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: None,
        )

        citing_ids = track_forward_citations(project_root, paper_id)

        assert len(citing_ids) == 2
        assert citing_ids[0] == citing_ids[1]

        with sqlite3.connect(db_path) as conn:
            paper_count = conn.execute(
                "SELECT COUNT(*) FROM papers WHERE openalex_id = 'https://openalex.org/W99999'"
            ).fetchone()[0]
        assert paper_count == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_forward_citations_batches_connections_and_decouples_unpaywall(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)
    (project_root / ".env").write_text("UNPAYWALL_EMAIL=test@example.com\n", encoding="utf-8")

    try:
        from contextlib import contextmanager

        from paperlab.cli.init_cmd import init_project
        from paperlab.storage import db as db_mod

        db_path = init_project(project_root)
        paper_id = _insert_classic_paper(db_path, doi="10.1234/classic")

        many_citations = [
            {
                "openalex_id": f"https://openalex.org/W{10000 + i}",
                "doi": f"10.1234/citing-{i}",
                "title": f"Citing Paper {i}",
                "year": 2024 + (i % 2),
                "is_oa": i % 2 == 0,
                "oa_url": f"https://example.com/citing-{i}.pdf" if i % 2 == 0 else None,
            }
            for i in range(10)
        ]

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.resolve_by_doi",
            lambda doi, mailto="": _sample_resolved(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.openalex.get_forward_citations",
            lambda *a, **kw: [dict(item) for item in many_citations],
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.pubmed.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.pubmed.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_arxiv",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.s2.resolve_by_title",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_doi",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.crossref.resolve_by_title",
            lambda *a, **kw: None,
        )

        connect_calls = 0
        real_connect = sqlite3.connect

        def counting_connect(*args, **kwargs):
            nonlocal connect_calls
            connect_calls += 1
            return real_connect(*args, **kwargs)

        active_transactions = 0
        real_db_connection = db_mod.db_connection

        @contextmanager
        def tracking_db_connection(path):
            nonlocal active_transactions
            with real_db_connection(path) as conn:
                active_transactions += 1
                try:
                    yield conn
                finally:
                    active_transactions -= 1

        unpaywall_calls: list[tuple[str, int]] = []

        def fake_check_oa(doi, email):
            unpaywall_calls.append((doi, active_transactions))
            assert active_transactions == 0, "unpaywall.check_oa must not run inside an open DB transaction"
            return {"is_oa": True, "oa_url": f"https://oa.example.com/{doi}.pdf"}

        monkeypatch.setattr("paperlab.storage.db.sqlite3.connect", counting_connect)
        monkeypatch.setattr("paperlab.enrich.forward_citations.db_connection", tracking_db_connection)
        monkeypatch.setattr("paperlab.enrich.forward_citations.unpaywall.check_oa", fake_check_oa)

        citing_ids = track_forward_citations(project_root, paper_id)

        assert len(citing_ids) == 10
        assert connect_calls <= 2, f"Expected at most 2 sqlite3.connect calls, got {connect_calls}"
        assert len(unpaywall_calls) == 5
        assert all(tx_depth == 0 for _, tx_depth in unpaywall_calls)

        with real_connect(db_path) as conn:
            edges = conn.execute("SELECT COUNT(*) FROM citation_edges WHERE cited_paper_id = ?", (paper_id,)).fetchone()[0]
            oa_links = conn.execute("SELECT COUNT(*) FROM external_links WHERE link_type = 'oa_pdf'").fetchone()[0]
            status = conn.execute(
                "SELECT enrich_status, citation_status FROM papers WHERE id = ?",
                (paper_id,),
            ).fetchone()
            task = conn.execute(
                "SELECT status FROM task_runs WHERE task_name = 'citations' AND target_id = ? ORDER BY id DESC LIMIT 1",
                (str(paper_id),),
            ).fetchone()

        assert edges == 10
        assert oa_links == 10
        assert status == ("done", "done")
        assert task == ("done",)
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_forward_citations_rolls_back_mid_loop_db_error(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        import pytest

        from paperlab.cli.init_cmd import init_project
        from paperlab.enrich import forward_citations as fc_mod

        db_path = init_project(project_root)
        paper_id = _insert_classic_paper(db_path, doi="10.1234/classic")

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations._resolve",
            lambda *a, **kw: _sample_resolved(),
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations._fetch_citations",
            lambda *a, **kw: [
                {"doi": "10.1234/c1", "title": "C1", "year": 2024, "is_oa": True, "oa_url": "https://a.pdf", "_source": "openalex"},
                {"doi": "10.1234/c2", "title": "C2", "year": 2024, "is_oa": True, "oa_url": "https://b.pdf", "_source": "openalex"},
            ],
        )

        real_create_edge = fc_mod._create_citation_edge
        edge_calls = 0

        def failing_create_edge(conn, citing_id, cited_id, source):
            nonlocal edge_calls
            edge_calls += 1
            if edge_calls == 2:
                raise sqlite3.OperationalError("simulated mid-loop failure")
            return real_create_edge(conn, citing_id, cited_id, source)

        monkeypatch.setattr("paperlab.enrich.forward_citations._create_citation_edge", failing_create_edge)

        with pytest.raises(sqlite3.OperationalError, match="simulated mid-loop failure"):
            track_forward_citations(project_root, paper_id)

        with sqlite3.connect(db_path) as conn:
            total_papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            total_edges = conn.execute("SELECT COUNT(*) FROM citation_edges").fetchone()[0]
            total_links = conn.execute("SELECT COUNT(*) FROM external_links").fetchone()[0]
            paper_row = conn.execute(
                "SELECT citation_status, openalex_id FROM papers WHERE id = ?",
                (paper_id,),
            ).fetchone()
            task_row = conn.execute(
                "SELECT status FROM task_runs WHERE task_name = 'citations' AND target_id = ? ORDER BY id DESC LIMIT 1",
                (str(paper_id),),
            ).fetchone()

        assert total_papers == 1, "Partial citing paper stubs should be rolled back"
        assert total_edges == 0
        assert total_links == 0
        assert paper_row == ("failed", None)
        assert task_row == ("failed",)
    finally:
        shutil.rmtree(project_root, ignore_errors=True)

