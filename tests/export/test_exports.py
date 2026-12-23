from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

from click.testing import CliRunner

from paperlab.cli.export_cmd import export_qa_cmd, export_summary_cmd
from paperlab.cli.main import cli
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


def _insert_paper_with_summary(
    db_path: Path,
    title: str,
    summary_md: str,
    *,
    year: int | None = None,
    venue: str | None = None,
    journal: str | None = None,
    doi: str | None = None,
    arxiv_id: str | None = None,
    pmid: str | None = None,
    qa_status: str = "pending",
) -> int:
    now = "2026-04-10T00:00:00+00:00"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO papers (paper_uid, canonical_title, year, venue, journal, doi, arxiv_id, pmid, "
            "parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'done', 'done', ?, 'pending', 'pending', ?, ?)",
            (f"paper-{uuid4()}", title, year, venue, journal, doi, arxiv_id, pmid, qa_status, now, now),
        )
        paper_id = cursor.lastrowid
        conn.execute(
            "INSERT INTO summaries (paper_id, version, lang, model_name, summary_json, summary_md, evidence_json, created_at) "
            "VALUES (?, 'v1', 'zh', 'glm-5.1', ?, ?, '[]', ?)",
            (paper_id, "{}", summary_md, now),
        )
        conn.commit()
    return paper_id


def _insert_paper_with_qa(
    db_path: Path,
    title: str,
    items: list[dict],
    *,
    year: int | None = None,
    venue: str | None = None,
    journal: str | None = None,
    doi: str | None = None,
    arxiv_id: str | None = None,
    pmid: str | None = None,
    summary_status: str = "pending",
) -> int:
    now = "2026-04-10T00:00:00+00:00"
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO papers (paper_uid, canonical_title, year, venue, journal, doi, arxiv_id, pmid, "
            "parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'done', ?, 'done', 'pending', 'pending', ?, ?)",
            (f"paper-{uuid4()}", title, year, venue, journal, doi, arxiv_id, pmid, summary_status, now, now),
        )
        paper_id = cursor.lastrowid
        for item in items:
            conn.execute(
                "INSERT INTO qa_items (paper_id, qa_type, category, depth_level, question, answer_text, answer_mode, evidence_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    paper_id,
                    item["type"],
                    item.get("category"),
                    item.get("depth_level", 2),
                    item["question"],
                    item["answer"],
                    item.get("answer_mode"),
                    item.get("evidence_json", ""),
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
        body_before_omitted, omitted_section = content.split("## Omitted Papers", maxsplit=1)
        assert "Done Paper" in body_before_omitted
        assert "Pending Paper" not in body_before_omitted
        assert "Pending Paper" in omitted_section
        assert "`pending`" in omitted_section
        assert "paperlab summarize" in omitted_section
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


def test_export_summary_empty_writes_notice():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        output_path = project_root / "data" / "exports" / "summary.md"
        count = export_summary(db_path, output_path)

        assert count == 0
        content = output_path.read_text(encoding="utf-8")
        assert content.strip() != ""
        assert "0 paper(s)" in content
        assert "paperlab summarize" in content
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

        _toc, classic_section, uncited_section = content.split("\n---\n", 2)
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


def test_export_qa_empty_writes_notice():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        output_path = project_root / "data" / "exports" / "QA.md"
        count = export_qa(db_path, output_path)

        assert count == 0
        content = output_path.read_text(encoding="utf-8")
        assert content.strip() != ""
        assert "0 paper(s)" in content
        assert "paperlab qa" in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_summary_and_qa_include_toc_metadata_and_crosslinks():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        p1 = _insert_paper_with_summary(
            db_path,
            "Alpha Paper",
            "# Alpha Paper\n\nSummary body for Alpha.",
            year=2024,
            venue="NeurIPS",
            journal="JMLR",
            doi="10.1234/alpha",
            arxiv_id="2401.00001",
            pmid="12345678",
            qa_status="done",
        )
        p2 = _insert_paper_with_summary(
            db_path,
            "Beta Paper",
            "# Beta Paper\n\nSummary body for Beta.",
            year=2023,
            venue="ICML",
        )
        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO qa_items (paper_id, qa_type, category, depth_level, question, answer_text, answer_mode, evidence_json, created_at) "
                "VALUES (?, 'reviewer', '方法论', 3, 'Q1?', 'A1.', 'explicit', ?, ?)",
                (p1, json.dumps(["Verbatim quote for Alpha"]), now),
            )
            conn.commit()

        assert export_summary_cmd(project_root) == 2
        assert export_qa_cmd(project_root) == 1

        summary_content = (project_root / "data" / "exports" / "summary.md").read_text(encoding="utf-8")
        assert "## Table of Contents" in summary_content
        assert "Exported 2 paper(s)." in summary_content
        assert f"[Alpha Paper](#paper-{p1}) (2024)" in summary_content
        assert f"[Beta Paper](#paper-{p2}) (2023)" in summary_content
        assert f'<a id="paper-{p1}"></a>' in summary_content
        assert "**Year**: 2024" in summary_content
        assert "**Venue**: NeurIPS" in summary_content
        assert "**Journal**: JMLR" in summary_content
        assert "**DOI**: `10.1234/alpha`" in summary_content
        assert "**arXiv**: `2401.00001`" in summary_content
        assert "**PMID**: `12345678`" in summary_content
        assert f"[View Q&A](QA.md#paper-{p1})" in summary_content
        assert f"QA.md#paper-{p2}" not in summary_content

        qa_content = (project_root / "data" / "exports" / "QA.md").read_text(encoding="utf-8")
        assert "## Table of Contents" in qa_content
        assert "Exported 1 paper(s) (1 omitted)." in qa_content
        assert f"[Alpha Paper](#paper-{p1}) (2024)" in qa_content
        assert f'<a id="paper-{p1}"></a>' in qa_content
        assert f"[View Summary](summary.md#paper-{p1})" in qa_content
        assert "**DOI**: `10.1234/alpha`" in qa_content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_qa_renders_evidence_json_formats():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_qa(
            db_path,
            "Evidence Paper",
            [
                {
                    "type": "reviewer",
                    "question": "Q list",
                    "answer": "A list",
                    "evidence_json": json.dumps(["Quote one.", "Quote two.\nSecond line."]),
                },
                {
                    "type": "methodological",
                    "question": "Q biomed string",
                    "answer": "A biomed string",
                    "evidence_json": json.dumps("Biomed single string evidence."),
                },
                {
                    "type": "clinical",
                    "question": "Q plain string",
                    "answer": "A plain string",
                    "evidence_json": "Legacy unquoted plain evidence.",
                },
                {
                    "type": "interview",
                    "question": "Q empty",
                    "answer": "A empty",
                    "evidence_json": "[]",
                },
                {
                    "type": "interview",
                    "question": "Q null",
                    "answer": "A null",
                    "evidence_json": None,
                },
            ],
        )

        output_path = project_root / "data" / "exports" / "QA.md"
        count = export_qa(db_path, output_path)
        assert count == 1

        content = output_path.read_text(encoding="utf-8")
        assert "> Quote one." in content
        assert "> Quote two.\n> Second line." in content
        assert "> Biomed single string evidence." in content
        assert "> Legacy unquoted plain evidence." in content
        assert content.count("**Evidence:**") == 3
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_omitted_footer_lists_pending_failed_stale_and_empty_qa():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        _insert_paper_with_summary(db_path, "Ready Paper", "# Ready Paper\n\nBody")
        now = "2026-04-10T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
                "VALUES ('p-fail', 'Failed Paper', 'done', 'failed', 'failed', 'pending', 'pending', ?, ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
                "VALUES ('p-stale', 'Stale Paper', 'done', 'stale', 'stale', 'pending', 'pending', ?, ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, qa_status, enrich_status, graph_status, created_at, updated_at) "
                "VALUES ('p-no-qa', 'Done Empty QA Paper', 'done', 'pending', 'done', 'pending', 'pending', ?, ?)",
                (now, now),
            )
            conn.commit()

        summary_out = project_root / "data" / "exports" / "summary.md"
        assert export_summary(db_path, summary_out) == 1
        summary_text = summary_out.read_text(encoding="utf-8")
        assert "## Omitted Papers" in summary_text
        assert "Failed Paper" in summary_text
        assert "`failed`" in summary_text
        assert "Stale Paper" in summary_text
        assert "`stale`" in summary_text
        assert "paperlab summarize" in summary_text

        qa_out = project_root / "data" / "exports" / "QA.md"
        assert export_qa(db_path, qa_out) == 0
        qa_text = qa_out.read_text(encoding="utf-8")
        assert "0 paper(s)" in qa_text
        assert "## Omitted Papers" in qa_text
        assert "Done Empty QA Paper" in qa_text
        assert "`done (no QA items)`" in qa_text
        assert "Failed Paper" in qa_text
        assert "Stale Paper" in qa_text
        assert "paperlab qa" in qa_text
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_cli_supports_paper_ids_and_sort():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        p1 = _insert_paper_with_summary(db_path, "Zebra Paper", "# Zebra Paper\n\nZ", year=2022)
        p2 = _insert_paper_with_summary(db_path, "Alpha Paper", "# Alpha Paper\n\nA", year=2025)
        p3 = _insert_paper_with_summary(db_path, "Middle Paper", "# Middle Paper\n\nM", year=None)

        q1 = _insert_paper_with_qa(
            db_path, "Zebra QA", [{"type": "reviewer", "question": "QZ", "answer": "AZ"}], year=2021
        )
        q2 = _insert_paper_with_qa(
            db_path, "Alpha QA", [{"type": "reviewer", "question": "QA", "answer": "AA"}], year=2024
        )

        runner = CliRunner()

        # Sort summary by year (newest first, None last)
        res = runner.invoke(
            cli,
            ["export", "summary", str(project_root), "--paper-ids", str(p1), "--paper-ids", str(p2), "--paper-ids", str(p3), "--sort", "year"],
        )
        assert res.exit_code == 0, res.output
        summary_text = (project_root / "data" / "exports" / "summary.md").read_text(encoding="utf-8")
        assert summary_text.index("# Alpha Paper") < summary_text.index("# Zebra Paper") < summary_text.index("# Middle Paper")

        # Filter summary to single paper ID and sort by title
        res = runner.invoke(
            cli,
            ["export", "summary", str(project_root), "--paper-ids", str(p2), "--sort", "title"],
        )
        assert res.exit_code == 0, res.output
        summary_filtered = (project_root / "data" / "exports" / "summary.md").read_text(encoding="utf-8")
        assert "Exported 1 paper(s)." in summary_filtered
        assert "Alpha Paper" in summary_filtered
        assert "Zebra Paper" not in summary_filtered

        # Sort QA by title and filter to q1, q2
        res = runner.invoke(
            cli,
            ["export", "qa", str(project_root), "--paper-ids", str(q1), "--paper-ids", str(q2), "--sort", "title"],
        )
        assert res.exit_code == 0, res.output
        qa_text = (project_root / "data" / "exports" / "QA.md").read_text(encoding="utf-8")
        assert "Exported 2 paper(s)." in qa_text
        assert qa_text.index("# Alpha QA") < qa_text.index("# Zebra QA")

        # Filter QA to single paper ID
        res = runner.invoke(
            cli,
            ["export", "qa", str(project_root), "--paper-ids", str(q1)],
        )
        assert res.exit_code == 0, res.output
        qa_filtered = (project_root / "data" / "exports" / "QA.md").read_text(encoding="utf-8")
        assert "Exported 1 paper(s)." in qa_filtered
        assert "Zebra QA" in qa_filtered
        assert "Alpha QA" not in qa_filtered
    finally:
        shutil.rmtree(project_root, ignore_errors=True)

