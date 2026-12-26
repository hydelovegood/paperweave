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


def test_track_forward_citations_idempotent_on_repeat_run(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, doi, pmid, parse_status, enrich_status, summary_status, qa_status, graph_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (f"paper-{uuid4()}", "Idempotent Paper", "10.1234/idem", "12345678", now, now),
            )
            paper_id = cursor.lastrowid
            conn.commit()

        calls: list[str] = []

        def fake_pubmed_citations(*args, **kwargs):
            calls.append("pubmed.get_forward_citations")
            return [
                {"pmid": "9001", "doi": "10.1234/c1", "title": "Citing 1", "year": 2024},
                {"pmid": "9002", "doi": "10.1234/c2", "title": "Citing 2", "year": 2025},
            ]

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.pubmed.get_forward_citations",
            fake_pubmed_citations,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: calls.append(f"unpaywall:{doi}") or None,
        )

        first_ids = track_forward_citations(project_root, paper_id)
        assert len(first_ids) == 2
        assert len(calls) >= 1

        calls.clear()
        second_ids = track_forward_citations(project_root, paper_id)

        assert second_ids == first_ids
        assert calls == [], "Repeat run should make 0 outbound provider calls"

        with sqlite3.connect(db_path) as conn:
            done_rows = conn.execute(
                "SELECT COUNT(*) FROM task_runs WHERE task_name = 'citations' AND target_id = ? AND status = 'done'",
                (str(paper_id),),
            ).fetchone()[0]
        assert done_rows == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_track_forward_citations_force_bypasses_idempotency(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.citations_cmd import citations_forward_cmd
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, doi, pmid, parse_status, enrich_status, summary_status, qa_status, graph_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (f"paper-{uuid4()}", "Force Paper", "10.1234/force", "87654321", now, now),
            )
            paper_id = cursor.lastrowid
            conn.commit()
        _attach_file(db_path, paper_id)

        fetch_count = 0

        def fake_pubmed_citations(*args, **kwargs):
            nonlocal fetch_count
            fetch_count += 1
            return [{"pmid": f"910{fetch_count}", "doi": f"10.1234/f{fetch_count}", "title": f"Force Citing {fetch_count}", "year": 2025}]

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.pubmed.get_forward_citations",
            fake_pubmed_citations,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: None,
        )

        first = citations_forward_cmd(project_root, paper_ids=[paper_id])
        assert len(first) == 1
        assert fetch_count == 1

        # Without force: skipped
        second = citations_forward_cmd(project_root, paper_ids=[paper_id], force=False)
        assert second == first
        assert fetch_count == 1

        # With force (and without explicit paper_ids): re-fetches even though citation_status == 'done'
        third = citations_forward_cmd(project_root, force=True)
        assert len(third) == 1
        assert fetch_count == 2
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_resolve_short_circuits_on_stored_provider_ids(monkeypatch):
    calls: list[str] = []

    def _boom(name: str):
        def _inner(*args, **kwargs):
            calls.append(name)
            return None
        return _inner

    monkeypatch.setattr("paperlab.enrich.forward_citations.pubmed.resolve_by_doi", _boom("pubmed.doi"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.pubmed.resolve_by_title", _boom("pubmed.title"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.openalex.resolve_by_doi", _boom("openalex.doi"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.openalex.resolve_by_title", _boom("openalex.title"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.s2.resolve_by_arxiv", _boom("s2.arxiv"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.s2.resolve_by_doi", _boom("s2.doi"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.s2.resolve_by_title", _boom("s2.title"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.crossref.resolve_by_doi", _boom("crossref.doi"))
    monkeypatch.setattr("paperlab.enrich.forward_citations.crossref.resolve_by_title", _boom("crossref.title"))

    for extra in ({"pmid": "111"}, {"openalex_id": "W111"}, {"s2_paper_id": "S2-111"}):
        paper = {"title": "T", "doi": "10.1/x", "arxiv_id": "2501.00001", **extra}
        assert _resolve(paper, "mail@example.com", "s2-key", "ncbi-key") is None
        assert calls == [], f"Expected 0 resolution calls when {extra} is stored"

    # When only DOI is stored (no citation-capable ID), Crossref steps must be skipped
    _resolve({"title": "T", "doi": "10.1/x", "arxiv_id": None}, "mail@example.com", "s2-key", "ncbi-key")
    assert "crossref.doi" not in calls
    assert "crossref.title" not in calls


def test_unpaywall_deduplicates_skips_existing_links_and_runs_concurrently(monkeypatch):
    import threading
    import time

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        monkeypatch.setenv("UNPAYWALL_EMAIL", "bench@example.com")

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, doi, pmid, parse_status, enrich_status, summary_status, qa_status, graph_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (f"paper-{uuid4()}", "PubMed Seed", "10.1234/seed", "55555", now, now),
            )
            seed_id = cursor.lastrowid

            # Pre-seed one citing paper that already has an external_links row
            c_existing = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, year, doi, pmid, parse_status, enrich_status, summary_status, qa_status, graph_status, citation_status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'pending', 'pending', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (f"paper-{uuid4()}", "Existing Citing", 2024, "10.1234/already-linked", "70000", now, now),
            )
            existing_citing_id = c_existing.lastrowid
            conn.execute(
                "INSERT INTO external_links (paper_id, link_type, url, source, is_open_access, is_downloaded, checked_at) "
                "VALUES (?, 'oa_pdf', 'https://example.com/preexisting.pdf', 'citation_tracking', 1, 0, ?)",
                (existing_citing_id, now),
            )
            conn.commit()

        # 30 PubMed citing papers: 1 pre-linked, 29 others sharing 10 unique DOIs (including case/prefix duplicates)
        pubmed_citations = [
            {"pmid": "70000", "doi": "10.1234/already-linked", "title": "Existing Citing", "year": 2024},
        ]
        for i in range(29):
            doi_idx = i % 10
            doi_val = f"https://doi.org/10.1234/PUBMED-{doi_idx}" if i % 2 == 0 else f"10.1234/pubmed-{doi_idx}"
            pubmed_citations.append(
                {"pmid": f"701{i:02d}", "doi": doi_val, "title": f"Citing {i}", "year": 2025}
            )

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.pubmed.get_forward_citations",
            lambda *a, **kw: pubmed_citations,
        )

        lock = threading.Lock()
        in_flight = 0
        max_in_flight = 0
        checked_dois: list[str] = []

        def fake_check_oa(doi: str, email: str):
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                checked_dois.append(doi.lower())
            time.sleep(0.02)
            with lock:
                in_flight -= 1
            idx = int(doi.rsplit("-", 1)[-1])
            if idx % 2 == 0:
                return {"is_oa": True, "oa_url": f"https://oa.example.com/{idx}.pdf", "landing_url": None}
            return {"is_oa": False, "oa_url": None, "landing_url": f"https://doi.org/{doi}"}

        monkeypatch.setattr("paperlab.enrich.forward_citations.unpaywall.check_oa", fake_check_oa)

        citing_ids = track_forward_citations(project_root, seed_id, unpaywall_workers=4)

        assert len(citing_ids) == 30
        assert "10.1234/already-linked" not in checked_dois
        assert len(checked_dois) == 10, f"Expected 10 unique unchecked DOIs, got {len(checked_dois)}"
        assert len(set(checked_dois)) == 10
        assert max_in_flight > 1, "Expected concurrent Unpaywall lookups"
        assert max_in_flight <= 4, "Expected Unpaywall concurrency to stay within worker bound"

        with sqlite3.connect(db_path) as conn:
            links = conn.execute(
                "SELECT link_type, is_open_access FROM external_links"
            ).fetchall()
        # 1 preexisting oa_pdf + 5 oa_pdf (even idx) + 5 landing_page (odd idx) = 11 links (unique papers)
        assert len(links) == 11
        assert sum(1 for lt, oa in links if lt == "oa_pdf" and oa == 1) == 6
        assert sum(1 for lt, oa in links if lt == "landing_page" and oa == 0) == 5
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_citations_forward_cmd_concurrent_and_cli_options(monkeypatch):
    import threading
    import time

    from click.testing import CliRunner

    from paperlab.cli.citations_cmd import citations_forward_cmd
    from paperlab.cli.main import cli

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        paper_ids: list[int] = []
        with sqlite3.connect(db_path) as conn:
            for i in range(5):
                cursor = conn.execute(
                    "INSERT INTO papers (paper_uid, canonical_title, doi, pmid, parse_status, enrich_status, summary_status, qa_status, graph_status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                    (f"paper-{uuid4()}", f"Batch Seed {i}", f"10.1234/batch-{i}", f"8000{i}", now, now),
                )
                paper_ids.append(cursor.lastrowid)
            conn.commit()

        lock = threading.Lock()
        in_flight = 0
        max_in_flight = 0

        def fake_pubmed_citations(pmid, *args, **kwargs):
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            time.sleep(0.03)
            with lock:
                in_flight -= 1
            return [
                {"pmid": f"{pmid}-c1", "doi": f"10.1234/{pmid}-c1", "title": f"Citing {pmid}-1", "year": 2025},
                {"pmid": f"{pmid}-c2", "doi": f"10.1234/{pmid}-c2", "title": f"Citing {pmid}-2", "year": 2025},
            ]

        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.pubmed.get_forward_citations",
            fake_pubmed_citations,
        )
        monkeypatch.setattr(
            "paperlab.enrich.forward_citations.unpaywall.check_oa",
            lambda doi, email: None,
        )

        citing_ids = citations_forward_cmd(project_root, paper_ids=paper_ids, concurrency=4)

        assert len(citing_ids) == 10
        assert max_in_flight > 1, "Expected papers to be tracked concurrently"
        assert max_in_flight <= 4

        with sqlite3.connect(db_path) as conn:
            done_papers = conn.execute(
                "SELECT COUNT(*) FROM papers WHERE id IN ({}) AND citation_status = 'done'".format(
                    ",".join("?" for _ in paper_ids)
                ),
                paper_ids,
            ).fetchone()[0]
            done_runs = conn.execute(
                "SELECT COUNT(*) FROM task_runs WHERE task_name = 'citations' AND status = 'done'"
            ).fetchone()[0]
        assert done_papers == 5
        assert done_runs == 5

        # Verify CLI forwards --force and --concurrency
        captured: dict = {}

        def fake_cmd(root, **kwargs):
            captured["root"] = root
            captured.update(kwargs)
            return []

        monkeypatch.setattr("paperlab.cli.citations_cmd.citations_forward_cmd", fake_cmd)
        runner = CliRunner()
        result = runner.invoke(cli, ["citations", "forward", str(project_root), "--force", "--concurrency", "4"])
        assert result.exit_code == 0
        assert captured["force"] is True
        assert captured["concurrency"] == 4
    finally:
        shutil.rmtree(project_root, ignore_errors=True)
