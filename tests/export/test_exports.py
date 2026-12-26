from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

from paperlab.cli.export_cmd import export_qa_cmd, export_summary_cmd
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


def test_export_qa_zh_has_consistent_chinese_labels_and_fallback_title():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        paper_id = _insert_paper_with_qa(db_path, "", [
            {"type": "reviewer", "question": "为什么选择该方法？", "answer": "因为效果更好。", "category": "方法论", "depth_level": 3, "answer_mode": "explicit"},
            {"type": "author_defense", "question": "如何回应局限性？", "answer": "未来工作会改进。", "category": "局限性", "depth_level": 2, "answer_mode": "inferred"},
        ])

        output_path = project_root / "data" / "exports" / "QA.md"
        export_qa(db_path, output_path, lang="zh")
        content = output_path.read_text(encoding="utf-8")

        assert f"# 论文 {paper_id}" in content
        assert "## 审稿人视角" in content
        assert "## 作者答辩" in content
        assert "### 问题：为什么选择该方法？ [方法论, 深度: 3, 显式]" in content
        assert "### 问题：如何回应局限性？ [局限性, 深度: 2, 推理]" in content
        assert f"Paper {paper_id}" not in content
        assert "### Q:" not in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_export_qa_en_has_consistent_english_labels_and_cmd_passes_lang():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)
    config_path = project_root / "configs" / "app.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("lang: zh", "lang: en"),
        encoding="utf-8",
    )

    try:
        from paperlab.cli.init_cmd import init_project
        db_path = init_project(project_root)

        paper_id = _insert_paper_with_qa(db_path, "", [
            {"type": "reviewer", "question": "Why this method?", "answer": "It scales better.", "category": "Methodology", "depth_level": 3, "answer_mode": "explicit"},
            {"type": "interview", "question": "Explain the core mechanism.", "answer": "It uses attention.", "category": "Mechanism", "depth_level": 2, "answer_mode": "inferred"},
            {"type": "author_defense", "question": "How do you address limitations?", "answer": "Planned for future work.", "category": "Limitations", "depth_level": 2, "answer_mode": "inferred"},
            {"type": "methodological", "question": "How is bias controlled?", "answer": "Stratified randomization.", "category": "Bias", "depth_level": 3, "answer_mode": "explicit"},
            {"type": "clinical", "question": "Who benefits?", "answer": "High-risk patients.", "category": "Clinical", "depth_level": 2, "answer_mode": "explicit"},
        ])

        assert export_qa_cmd(project_root) == 1
        output_path = project_root / "data" / "exports" / "QA.md"
        content = output_path.read_text(encoding="utf-8")

        assert f"# Paper {paper_id}" in content
        assert "## Reviewer Perspective" in content
        assert "## Interview Deep Dive" in content
        assert "## Author Defense" in content
        assert "## Methodological Review" in content
        assert "## Clinical Applicability" in content
        assert "### Q: Why this method? [Methodology, Depth: 3, Explicit]" in content
        assert "### Q: Explain the core mechanism. [Mechanism, Depth: 2, Inferred]" in content
        for zh_str in ("审稿人视角", "面试深入", "作者答辩", "方法学审查", "临床适用性", "深度", "显式", "推理", "论文 ", "问题："):
            assert zh_str not in content
    finally:
        shutil.rmtree(project_root, ignore_errors=True)

