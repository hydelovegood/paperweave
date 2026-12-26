from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

from click.testing import CliRunner

from paperlab.cli.export_cmd import export_citations_cmd, export_qa_cmd, export_summary_cmd
from paperlab.cli.main import cli
from paperlab.export.citations_export import export_citations
from paperlab.export.qa_export import export_qa
from paperlab.export.summary_export import export_summary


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


def _insert_paper_with_summary(db_path: Path, title: str, summary_md: str) -> int:
    now = "2026-04-10T00:00:00+00:00"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
            "VALUES (?, ?, 'done', 'done', 'pending', 'pending', 'pending', ?, ?)",
            (f"paper-{uuid4()}", title, now, now),
        )
        paper_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO summaries (paper_id, version, lang, model_name, summary_json, summary_md, evidence_json, created_at) "
            "VALUES (?, 'v1', 'zh', 'glm-5.1', ?, ?, '[]', ?)",
            (paper_id, '{}', summary_md, now),
        )
        conn.commit()
    return paper_id


def _insert_paper_with_qa(db_path: Path, title: str, items: list[dict]) -> int:
    now = "2026-04-10T00:00:00+00:00"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
            "VALUES (?, ?, 'done', 'pending', 'done', 'pending', 'pending', ?, ?)",
            (f"paper-{uuid4()}", title, now, now),
        )
        paper_id = cursor.lastrowid
        for item in items:
            conn.execute(
                "INSERT INTO qa_items (paper_id, qa_type, category, depth_level, question, answer_text, answer_mode, evidence_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, '', ?)",
                (
                    paper_id,
                    item["type"],
                    item.get("category"),
                    item.get("depth_level", 2),
                    item["question"],
                    item["answer"],
                    item.get("answer_mode"),
                    now,
                ),
            )
        conn.commit()
    return paper_id


# --- Summary export tests ---

def test_export_summary_writes_completed_summaries():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_summary(db_path, "Paper A", "# Paper A\n\nSummary A")
        _insert_paper_with_summary(db_path, "Paper B", "# Paper B\n\nSummary B")

        output_path = project_root / "data" / "exports" / "summary.md"
        count = export_summary(db_path, output_path)

        assert count == 2
        content = output_path.read_text(encoding="utf-8")
        assert "# Paper A" in content
        assert "# Paper B" in content
        assert "---" in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_summary_omits_non_done_papers():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_summary(db_path, "Done Paper", "# Done Paper")

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
                "VALUES ('p-pending', 'Pending Paper', 'done', 'pending', 'pending', 'pending', 'pending', ?, ?)",
                (now, now),
            )
            conn.commit()

        output_path = project_root / "data" / "exports" / "summary.md"
        count = export_summary(db_path, output_path)

        assert count == 1
        content = output_path.read_text(encoding="utf-8")
        assert "Done Paper" in content
        assert "Pending Paper" not in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_summary_outputs_deterministic_order():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_summary(db_path, "Paper B", "# B")
        _insert_paper_with_summary(db_path, "Paper A", "# A")

        output_path = project_root / "data" / "exports" / "summary.md"
        export_summary(db_path, output_path)

        content = output_path.read_text(encoding="utf-8")
        assert content.index("# B") < content.index("# A")
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_summary_empty_writes_blank():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        output_path = project_root / "data" / "exports" / "summary.md"
        count = export_summary(db_path, output_path)

        assert count == 0
        assert output_path.read_text(encoding="utf-8") == ""
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_summary_uses_only_latest_summary_per_paper():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
                "VALUES ('p-latest', 'Latest Paper', 'done', 'done', 'pending', 'pending', 'pending', ?, ?)",
                (now, now),
            )
            paper_id = cursor.lastrowid
            conn.execute(
                "INSERT INTO summaries (paper_id, version, lang, model_name, summary_json, summary_md, evidence_json, created_at) "
                "VALUES (?, 'v1', 'zh', 'glm-5.1', '{}', '# Old Summary', '[]', ?)",
                (paper_id, now),
            )
            conn.execute(
                "INSERT INTO summaries (paper_id, version, lang, model_name, summary_json, summary_md, evidence_json, created_at) "
                "VALUES (?, 'v1', 'zh', 'glm-5.1', '{}', '# New Summary', '[]', ?)",
                (paper_id, '2026-04-10T01:00:00+00:00'),
            )
            conn.commit()

        output_path = project_root / "data" / "exports" / "summary.md"
        count = export_summary(db_path, output_path)

        assert count == 1
        content = output_path.read_text(encoding="utf-8")
        assert "# New Summary" in content
        assert "# Old Summary" not in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def _insert_citing_stub(
    db_path: Path,
    cited_paper_id: int,
    *,
    title: str,
    year: int | None = None,
    journal: str | None = None,
    venue: str | None = None,
    edge_source: str = "openalex",
    links: list[tuple[str, str, int]] | None = None,
) -> int:
    now = "2026-04-10T00:00:00+00:00"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO papers (paper_uid, canonical_title, year, journal, venue, parse_status, summary_status, qa_status, enrich_status, graph_status, citation_status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 'skipped', 'skipped', 'skipped', 'skipped', 'skipped', 'skipped', ?, ?)",
            (f"paper-{uuid4()}", title, year, journal, venue, now, now),
        )
        citing_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, edge_type, confidence, created_at) "
            "VALUES (?, ?, ?, 'cites', 1.0, ?)",
            (citing_id, cited_paper_id, edge_source, now),
        )
        for link_type, url, is_oa in links or []:
            conn.execute(
                "INSERT INTO external_links (paper_id, link_type, url, source, is_open_access, is_downloaded, checked_at) "
                "VALUES (?, ?, ?, 'citation_tracking', ?, 0, ?)",
                (citing_id, link_type, url, is_oa, now),
            )
        conn.commit()
    return citing_id


def test_export_summary_embeds_forward_citations_deterministically():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        cited_id = _insert_paper_with_summary(db_path, "Classic Paper", "# Classic Paper\n\nSummary body.")
        uncited_id = _insert_paper_with_summary(db_path, "Uncited Paper", "# Uncited Paper\n\nNo citations here.")
        assert uncited_id > cited_id

        _insert_citing_stub(
            db_path,
            cited_id,
            title="Older Citing Work",
            year=2024,
            journal="ICML",
            links=[("landing_page", "https://doi.org/10.1234/older", 0)],
        )
        _insert_citing_stub(
            db_path,
            cited_id,
            title="Newer Citing Work A",
            year=2025,
            venue="NeurIPS",
            links=[("oa_pdf", "https://example.com/newer-a.pdf", 1)],
        )
        _insert_citing_stub(
            db_path,
            cited_id,
            title="Newer Citing Work B",
            year=2025,
            journal="Nature",
            links=[],
        )
        _insert_citing_stub(
            db_path,
            cited_id,
            title="Undated Citing Work",
            year=None,
            links=[("landing_page", "https://example.com/undated", 0)],
        )

        output_path = project_root / "data" / "exports" / "summary.md"
        count = export_summary(db_path, output_path)

        assert count == 2
        content = output_path.read_text(encoding="utf-8")

        classic_section, uncited_section = content.split("\n---\n", 1)
        assert "## Forward Citations" in classic_section
        assert "## Forward Citations" not in uncited_section

        assert "- **Newer Citing Work A** (2025), *NeurIPS* — [OA PDF](https://example.com/newer-a.pdf)" in classic_section
        assert "- **Newer Citing Work B** (2025), *Nature*" in classic_section
        assert "- **Older Citing Work** (2024), *ICML* — [DOI](https://doi.org/10.1234/older)" in classic_section
        assert "- **Undated Citing Work** — [Link](https://example.com/undated)" in classic_section

        # Deterministic sort: year DESC, citing_paper_id ASC, NULL years last
        assert classic_section.index("Newer Citing Work A") < classic_section.index("Newer Citing Work B")
        assert classic_section.index("Newer Citing Work B") < classic_section.index("Older Citing Work")
        assert classic_section.index("Older Citing Work") < classic_section.index("Undated Citing Work")

        # Repeated exports produce identical output
        first_export = content
        export_summary(db_path, output_path)
        assert output_path.read_text(encoding="utf-8") == first_export
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_summary_deduplicates_edges_and_prefers_oa_link():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        cited_id = _insert_paper_with_summary(db_path, "Seed Paper", "# Seed Paper\n\nBody.")
        citing_id = _insert_citing_stub(
            db_path,
            cited_id,
            title="Multi-source Citing Paper",
            year=2025,
            journal="Science",
            edge_source="openalex",
            links=[
                ("landing_page", "https://doi.org/10.1234/multi", 0),
                ("oa_pdf", "https://example.com/multi.pdf", 1),
            ],
        )

        # Add a second edge from another source for the same citing/cited pair
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, edge_type, confidence, created_at) "
                "VALUES (?, ?, 'semanticscholar', 'cites', 1.0, '2026-04-10T00:00:00+00:00')",
                (citing_id, cited_id),
            )
            conn.commit()

        output_path = project_root / "data" / "exports" / "summary.md"
        export_summary(db_path, output_path)
        content = output_path.read_text(encoding="utf-8")

        assert content.count("Multi-source Citing Paper") == 1
        assert "[OA PDF](https://example.com/multi.pdf)" in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_summary_uses_single_connection(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    connect_calls = {"count": 0}
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        connect_calls["count"] += 1
        return real_connect(*args, **kwargs)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        cited_id = _insert_paper_with_summary(db_path, "Seed Paper", "# Seed Paper")
        _insert_citing_stub(
            db_path,
            cited_id,
            title="Citing Paper",
            year=2025,
            links=[("oa_pdf", "https://example.com/c.pdf", 1)],
        )

        monkeypatch.setattr("paperlab.storage.db.sqlite3.connect", counting_connect)
        output_path = project_root / "data" / "exports" / "summary.md"
        export_summary(db_path, output_path)

        assert connect_calls["count"] == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


# --- QA export tests ---

def test_export_qa_groups_items_by_paper_and_type():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_qa(db_path, "Test Paper", [
            {"type": "reviewer", "question": "Q1", "answer": "A1", "category": "方法论", "depth_level": 3, "answer_mode": "explicit"},
            {"type": "reviewer", "question": "Q2", "answer": "A2", "category": "实验", "depth_level": 2, "answer_mode": "inferred"},
            {"type": "interview", "question": "Q3", "answer": "A3"},
        ])

        output_path = project_root / "data" / "exports" / "QA.md"
        count = export_qa(db_path, output_path)

        assert count == 1
        content = output_path.read_text(encoding="utf-8")
        assert "# Test Paper" in content
        assert "审稿人视角" in content
        assert "面试深入" in content
        assert "Q1" in content
        assert "A1" in content
        assert "方法论" in content
        assert "显式" in content
        assert "推理" in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_qa_omits_papers_without_items():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
                "VALUES ('p-done', 'Done No QA', 'done', 'pending', 'done', 'pending', 'pending', ?, ?)",
                (now, now),
            )
            conn.commit()

        output_path = project_root / "data" / "exports" / "QA.md"
        count = export_qa(db_path, output_path)

        assert count == 0
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_does_not_modify_db():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_summary(db_path, "Paper", "# Paper\n\nContent")

        with sqlite3.connect(db_path) as conn:
            before_rows = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            before_sums = conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]

        output_path = project_root / "data" / "exports" / "summary.md"
        export_summary(db_path, output_path)

        with sqlite3.connect(db_path) as conn:
            after_rows = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            after_sums = conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]

        assert before_rows == after_rows
        assert before_sums == after_sums
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_qa_uses_single_connection(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    connect_calls = {"count": 0}
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        connect_calls["count"] += 1
        return real_connect(*args, **kwargs)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_qa(db_path, "Test Paper A", [
            {"type": "reviewer", "question": "Q1", "answer": "A1"},
        ])
        _insert_paper_with_qa(db_path, "Test Paper B", [
            {"type": "reviewer", "question": "Q2", "answer": "A2"},
        ])

        monkeypatch.setattr("paperlab.storage.db.sqlite3.connect", counting_connect)
        output_path = project_root / "data" / "exports" / "QA.md"
        export_qa(db_path, output_path)

        assert connect_calls["count"] == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_commands_work_when_prompt_files_are_missing():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_summary(db_path, "Paper A", "# Paper A")
        _insert_paper_with_qa(db_path, "Paper B", [
            {"type": "reviewer", "question": "Q1", "answer": "A1"},
        ])

        (project_root / "configs" / "prompts" / "summary_system_v1.txt").unlink()

        assert export_summary_cmd(project_root) == 1
        assert export_qa_cmd(project_root) == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_qa_labels_biomedical_types():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_qa(db_path, "Bio Paper", [
            {"type": "methodological", "question": "Q1", "answer": "A1"},
            {"type": "clinical", "question": "Q2", "answer": "A2"},
            {"type": "interview", "question": "Q3", "answer": "A3"},
        ])

        output_path = project_root / "data" / "exports" / "QA.md"
        export_qa(db_path, output_path)
        content = output_path.read_text(encoding="utf-8")

        assert "方法学审查" in content
        assert "临床适用性" in content
        assert "面试深入" in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


# --- Citations export tests ---

def test_export_citations_renders_grouped_sorted_citations_with_links():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cited_1 = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, year, doi, record_origin, parse_status, created_at, updated_at) "
                "VALUES ('cited-1', 'Foundational Study', 2022, '10.1000/foundational', 'library', 'done', ?, ?)",
                (now, now),
            ).lastrowid
            citing_old = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, year, venue, doi, record_origin, parse_status, created_at, updated_at) "
                "VALUES ('citing-old', 'Earlier Follow-up', 2024, 'ICML', '10.1000/old', 'citation_stub', 'skipped', ?, ?)",
                (now, now),
            ).lastrowid
            citing_new = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, year, journal, doi, record_origin, parse_status, created_at, updated_at) "
                "VALUES ('citing-new', 'Latest Follow-up', 2025, 'Nature Medicine', '10.1000/new', 'citation_stub', 'skipped', ?, ?)",
                (now, now),
            ).lastrowid
            conn.execute(
                "INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, edge_type, confidence, created_at) "
                "VALUES (?, ?, 'openalex', 'cites', 1.0, ?)",
                (citing_old, cited_1, now),
            )
            conn.execute(
                "INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, edge_type, confidence, created_at) "
                "VALUES (?, ?, 'pubmed', 'cites', 1.0, ?)",
                (citing_new, cited_1, now),
            )
            conn.execute(
                "INSERT INTO external_links (paper_id, link_type, url, source, is_open_access, is_downloaded, checked_at) "
                "VALUES (?, 'oa_pdf', 'https://example.org/latest.pdf', 'citation_tracking', 1, 0, ?)",
                (citing_new, now),
            )
            conn.execute(
                "INSERT INTO external_links (paper_id, link_type, url, source, is_open_access, is_downloaded, checked_at) "
                "VALUES (?, 'landing_page', 'https://doi.org/10.1000/old', 'citation_tracking', 0, 0, ?)",
                (citing_old, now),
            )
            conn.commit()

        output_path = project_root / "data" / "exports" / "citations.md"
        count = export_citations(db_path, output_path)

        assert count == 1
        content = output_path.read_text(encoding="utf-8")
        assert "# Foundational Study" in content
        assert "Latest Follow-up" in content
        assert "Earlier Follow-up" in content
        # Sorted by year descending (2025 before 2024)
        assert content.index("Latest Follow-up") < content.index("Earlier Follow-up")
        assert "Nature Medicine" in content
        assert "ICML" in content
        assert "pubmed" in content
        assert "openalex" in content
        assert "| OA |" in content
        assert "| Non-OA |" in content
        assert "https://example.org/latest.pdf" in content
        assert "https://doi.org/10.1000/old" in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_citations_empty_writes_blank_and_returns_zero():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        output_path = project_root / "data" / "exports" / "citations.md"
        count = export_citations(db_path, output_path)

        assert count == 0
        assert output_path.exists()
        assert output_path.read_text(encoding="utf-8") == ""
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_citations_uses_single_connection_and_is_read_only(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    connect_calls = {"count": 0}
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        connect_calls["count"] += 1
        return real_connect(*args, **kwargs)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cited_id = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, record_origin, parse_status, created_at, updated_at) "
                "VALUES ('c-cited', 'Seed Paper', 'library', 'done', ?, ?)",
                (now, now),
            ).lastrowid
            citing_id = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, year, record_origin, parse_status, created_at, updated_at) "
                "VALUES ('c-citing', 'Citing Work', 2025, 'citation_stub', 'skipped', ?, ?)",
                (now, now),
            ).lastrowid
            conn.execute(
                "INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, edge_type, confidence, created_at) "
                "VALUES (?, ?, 'openalex', 'cites', 1.0, ?)",
                (citing_id, cited_id, now),
            )
            conn.commit()
            before_papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            before_edges = conn.execute("SELECT COUNT(*) FROM citation_edges").fetchone()[0]

        monkeypatch.setattr("paperlab.storage.db.sqlite3.connect", counting_connect)
        output_path = project_root / "data" / "exports" / "citations.md"
        count = export_citations(db_path, output_path)

        assert count == 1
        assert connect_calls["count"] == 1

        with real_connect(db_path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == before_papers
            assert conn.execute("SELECT COUNT(*) FROM citation_edges").fetchone()[0] == before_edges
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_citations_cmd_works_without_citations_file_in_config_and_via_cli():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    # _write_project_files intentionally omits export.citations_file
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            cited_id = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, record_origin, parse_status, created_at, updated_at) "
                "VALUES ('legacy-cited', 'Legacy Seed', 'library', 'done', ?, ?)",
                (now, now),
            ).lastrowid
            citing_id = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, year, record_origin, parse_status, created_at, updated_at) "
                "VALUES ('legacy-citing', 'Legacy Citing', 2025, 'citation_stub', 'skipped', ?, ?)",
                (now, now),
            ).lastrowid
            conn.execute(
                "INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, edge_type, confidence, created_at) "
                "VALUES (?, ?, 'openalex', 'cites', 1.0, ?)",
                (citing_id, cited_id, now),
            )
            conn.commit()

        # Also verify prompts are not required
        (project_root / "configs" / "prompts" / "summary_system_v1.txt").unlink()

        assert export_citations_cmd(project_root) == 1
        default_output = project_root / "data" / "exports" / "citations.md"
        assert default_output.exists()
        assert "Legacy Citing" in default_output.read_text(encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(cli, ["export", "citations", str(project_root)])
        assert result.exit_code == 0
    finally:
        shutil.rmtree(project_root, ignore_errors=True)
