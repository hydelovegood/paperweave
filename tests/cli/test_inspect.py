from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

from click.testing import CliRunner

from paperlab.cli.init_cmd import init_project
from paperlab.cli.main import cli


def _make_project() -> tuple[Path, Path]:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    db_path = init_project(project_root)
    return project_root, db_path


def _seed_library(db_path: Path, project_root: Path) -> None:
    now = "2026-04-10T00:00:00+00:00"
    long_title = "A Very Long Research Paper Title About Multi-Agent Reinforcement Learning Beyond Fifty Characters"
    long_error = "RuntimeError: LLM gateway returned HTTP 502 Bad Gateway after 3 retries while generating structured output for section 4"

    with sqlite3.connect(db_path) as conn:
        # Paper 1: done across parse/summary/qa, has title, artifacts, and citations
        conn.execute(
            """
            INSERT INTO files (sha256, path, filename, size_bytes, mtime_utc, imported_at, status)
            VALUES ('sha1', ?, 'marl_paper.pdf', 1024, ?, ?, 'registered')
            """,
            (str(project_root / "pdfs" / "marl_paper.pdf"), now, now),
        )
        conn.execute(
            """
            INSERT INTO papers (
                paper_uid, canonical_title, year, venue, doi, arxiv_id, parse_quality,
                parse_status, enrich_status, summary_status, qa_status, graph_status, citation_status,
                created_at, updated_at
            )
            VALUES (
                'uid-1', ?, 2025, 'NeurIPS', '10.1000/marl', '2501.00001', 0.92,
                'done', 'done', 'done', 'done', 'pending', 'done',
                ?, ?
            )
            """,
            (long_title, now, now),
        )
        conn.execute("INSERT INTO paper_files (paper_id, file_id, is_primary) VALUES (1, 1, 1)")
        conn.execute(
            "INSERT INTO sections (paper_id, section_order, section_name, text_content) VALUES (1, 1, 'Intro', 'abc')"
        )
        conn.execute(
            "INSERT INTO sections (paper_id, section_order, section_name, text_content) VALUES (1, 2, 'Method', 'def')"
        )
        conn.execute(
            """
            INSERT INTO summaries (paper_id, version, lang, model_name, summary_json, summary_md, created_at)
            VALUES (1, 'v1', 'zh', 'glm-5.1', '{}', '# Summary', ?)
            """,
            (now,),
        )
        conn.execute(
            """
            INSERT INTO qa_items (paper_id, version, qa_type, question, answer_text, created_at)
            VALUES (1, 'v1', 'reviewer', 'Q1?', 'A1.', ?)
            """,
            (now,),
        )
        conn.execute(
            """
            INSERT INTO task_runs (task_name, target_type, target_id, model_name, status, input_hash, started_at, ended_at, log_path, error_message)
            VALUES ('summary', 'paper', '1', 'glm-5.1', 'done', 'h1', ?, ?, 'data/logs/summary_1.log', NULL)
            """,
            (now, now),
        )

        # Paper 2: no canonical_title yet (should fall back to filename), failed summary
        conn.execute(
            """
            INSERT INTO files (sha256, path, filename, size_bytes, mtime_utc, imported_at, status)
            VALUES ('sha2', ?, 'diffusion_notes.pdf', 2048, ?, ?, 'registered')
            """,
            (str(project_root / "pdfs" / "diffusion_notes.pdf"), now, now),
        )
        conn.execute(
            """
            INSERT INTO papers (
                paper_uid, canonical_title, year,
                parse_status, enrich_status, summary_status, qa_status, graph_status, citation_status,
                created_at, updated_at
            )
            VALUES (
                'uid-2', NULL, 2024,
                'done', 'pending', 'failed', 'stale', 'pending', 'pending',
                ?, ?
            )
            """,
            (now, now),
        )
        conn.execute("INSERT INTO paper_files (paper_id, file_id, is_primary) VALUES (2, 2, 1)")
        conn.execute(
            """
            INSERT INTO task_runs (task_name, target_type, target_id, model_name, status, input_hash, started_at, ended_at, log_path, error_message)
            VALUES ('summary', 'paper', '2', 'glm-5.1', 'failed', 'h2', ?, ?, 'data/logs/summary_2.log', ?)
            """,
            (now, now, long_error),
        )

        # Paper 3: citing stub paper (no file), parse failed
        conn.execute(
            """
            INSERT INTO papers (
                paper_uid, canonical_title, year,
                parse_status, enrich_status, summary_status, qa_status, graph_status, citation_status,
                created_at, updated_at
            )
            VALUES (
                'uid-3', 'Graph Attention Followup', 2026,
                'failed', 'pending', 'pending', 'pending', 'pending', 'pending',
                ?, ?
            )
            """,
            (now, now),
        )
        conn.execute(
            """
            INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, created_at)
            VALUES (3, 1, 'openalex', ?)
            """,
            (now,),
        )
        conn.execute(
            """
            INSERT INTO task_runs (task_name, target_type, target_id, model_name, status, input_hash, started_at, ended_at, log_path, error_message)
            VALUES ('parse', 'paper', '3', NULL, 'failed', NULL, ?, ?, NULL, 'FileNotFoundError: No primary file for paper 3')
            """,
            (now, now),
        )
        conn.commit()


def test_list_displays_all_papers_with_fallback_and_truncation() -> None:
    project_root, db_path = _make_project()
    try:
        _seed_library(db_path, project_root)
        runner = CliRunner()

        result = runner.invoke(cli, ["list", str(project_root)])
        assert result.exit_code == 0, result.output
        assert "ID" in result.output
        assert "diffusion_notes.pdf" in result.output
        assert "Graph Attention Followup" in result.output
        # Long title truncated in tabular output
        assert "..." in result.output
        assert "Beyond Fifty Characters" not in result.output
        assert "S:fail" in result.output
        assert "P:fail" in result.output
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_list_filters_by_status_stage_query_and_json() -> None:
    project_root, db_path = _make_project()
    try:
        _seed_library(db_path, project_root)
        runner = CliRunner()

        # Filter by status=failed (matches papers 2 and 3)
        res_failed = runner.invoke(cli, ["list", str(project_root), "--status", "failed", "--json"])
        assert res_failed.exit_code == 0, res_failed.output
        failed_data = json.loads(res_failed.output)
        assert [p["id"] for p in failed_data] == [2, 3]

        # Filter by stage=summary and status=failed (matches paper 2 only)
        res_stage = runner.invoke(
            cli,
            ["list", str(project_root), "--stage", "summary", "--status", "failed", "--json"],
        )
        assert res_stage.exit_code == 0, res_stage.output
        stage_data = json.loads(res_stage.output)
        assert [p["id"] for p in stage_data] == [2]

        # Filter by stage alias citations + status=done (matches paper 1)
        res_alias = runner.invoke(
            cli,
            ["list", str(project_root), "--stage", "citations", "--status", "done", "--json"],
        )
        assert res_alias.exit_code == 0, res_alias.output
        assert [p["id"] for p in json.loads(res_alias.output)] == [1]

        # Query matches title (case-insensitive) and preserves full title in --json
        res_title = runner.invoke(cli, ["list", str(project_root), "--query", "multi-agent", "--json"])
        assert res_title.exit_code == 0, res_title.output
        title_data = json.loads(res_title.output)
        assert [p["id"] for p in title_data] == [1]
        assert "Beyond Fifty Characters" in title_data[0]["title"]

        # Query matches filename when canonical_title is NULL
        res_file = runner.invoke(cli, ["list", str(project_root), "--query", "DIFFUSION", "--json"])
        assert res_file.exit_code == 0, res_file.output
        assert [p["id"] for p in json.loads(res_file.output)] == [2]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_show_displays_full_metadata_artifacts_and_task_runs() -> None:
    project_root, db_path = _make_project()
    try:
        _seed_library(db_path, project_root)
        runner = CliRunner()

        # Paper 1 text output
        res1 = runner.invoke(cli, ["show", str(project_root), "1"])
        assert res1.exit_code == 0, res1.output
        assert "Beyond Fifty Characters" in res1.output
        assert "marl_paper.pdf" in res1.output
        assert "sections:  2" in res1.output
        assert "summaries: 1" in res1.output
        assert "qa_items:  1" in res1.output
        assert "citations: 1" in res1.output
        assert "data/logs/summary_1.log" in res1.output

        # Paper 2 shows full untruncated error message and log path
        res2 = runner.invoke(cli, ["show", str(project_root), "2"])
        assert res2.exit_code == 0, res2.output
        assert "HTTP 502 Bad Gateway after 3 retries while generating structured output for section 4" in res2.output
        assert "data/logs/summary_2.log" in res2.output

        # JSON output
        res2_json = runner.invoke(cli, ["show", str(project_root), "2", "--json"])
        assert res2_json.exit_code == 0, res2_json.output
        payload = json.loads(res2_json.output)
        assert payload["id"] == 2
        assert payload["statuses"]["summary"] == "failed"
        assert payload["statuses"]["qa"] == "stale"
        assert len(payload["task_runs"]) == 1
        assert "HTTP 502 Bad Gateway" in payload["task_runs"][0]["error_message"]
        assert payload["task_runs"][0]["log_path"] == "data/logs/summary_2.log"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_status_displays_stage_counts_and_failed_papers() -> None:
    project_root, db_path = _make_project()
    try:
        _seed_library(db_path, project_root)
        runner = CliRunner()

        res = runner.invoke(cli, ["status", str(project_root)])
        assert res.exit_code == 0, res.output
        assert "Total papers: 3" in res.output
        assert "Failed papers (2):" in res.output
        assert "#2 [summary] diffusion_notes.pdf" in res.output
        assert "#3 [parse] Graph Attention Followup" in res.output
        assert "No primary file for paper 3" in res.output

        res_json = runner.invoke(cli, ["status", str(project_root), "--json"])
        assert res_json.exit_code == 0, res_json.output
        data = json.loads(res_json.output)
        assert data["total_papers"] == 3
        assert data["stages"]["parse"] == {"pending": 0, "done": 2, "failed": 1, "stale": 0}
        assert data["stages"]["summary"] == {"pending": 1, "done": 1, "failed": 1, "stale": 0}
        assert data["stages"]["qa"] == {"pending": 1, "done": 1, "failed": 0, "stale": 1}
        assert len(data["failed_papers"]) == 2
        assert "for section 4" in data["failed_papers"][0]["latest_error"]["error_message"]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_inspect_commands_handle_errors_without_tracebacks() -> None:
    tmp_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    tmp_root.mkdir(parents=True, exist_ok=True)
    runner = CliRunner()

    try:
        # 1. Uninitialized project root (no configs/app.yaml)
        for args in (
            ["list", str(tmp_root)],
            ["show", str(tmp_root), "1"],
            ["status", str(tmp_root)],
        ):
            res = runner.invoke(cli, args)
            assert res.exit_code != 0
            assert "Error:" in res.output
            assert "Traceback" not in res.output

        # 2. Initialized project, missing paper ID
        project_root, _ = _make_project()
        try:
            res_missing = runner.invoke(cli, ["show", str(project_root), "999"])
            assert res_missing.exit_code != 0
            assert "Paper 999 not found" in res_missing.output
            assert "Traceback" not in res_missing.output

            # 3. Missing database file (should NOT create empty db file)
            db_file = project_root / "db" / "papers.db"
            db_file.unlink()
            res_no_db = runner.invoke(cli, ["status", str(project_root)])
            assert res_no_db.exit_code != 0
            assert "Database not found" in res_no_db.output
            assert not db_file.exists()
        finally:
            shutil.rmtree(project_root, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_inspect_commands_auto_upgrade_legacy_database() -> None:
    project_root, db_path = _make_project()
    try:
        # Recreate db_path as a legacy database without task_runs.error_message
        db_path.unlink()
        now = "2026-04-01T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sha256 TEXT NOT NULL UNIQUE,
                    path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    size_bytes INTEGER,
                    mtime_utc TEXT,
                    imported_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'new'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_uid TEXT NOT NULL UNIQUE,
                    canonical_title TEXT,
                    year INTEGER,
                    venue TEXT,
                    journal TEXT,
                    abstract TEXT,
                    doi TEXT,
                    arxiv_id TEXT,
                    openalex_id TEXT,
                    s2_paper_id TEXT,
                    pmid TEXT,
                    pmcid TEXT,
                    publication_type TEXT,
                    language TEXT DEFAULT 'en',
                    parse_quality REAL,
                    parse_status TEXT DEFAULT 'pending',
                    enrich_status TEXT DEFAULT 'pending',
                    summary_status TEXT DEFAULT 'pending',
                    qa_status TEXT DEFAULT 'pending',
                    graph_status TEXT DEFAULT 'pending',
                    citation_status TEXT DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE paper_files (
                    paper_id INTEGER NOT NULL,
                    file_id INTEGER NOT NULL,
                    is_primary INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (paper_id, file_id)
                )
                """
            )
            conn.execute("CREATE TABLE sections (id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER NOT NULL)")
            conn.execute("CREATE TABLE summaries (id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER NOT NULL)")
            conn.execute("CREATE TABLE qa_items (id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER NOT NULL)")
            conn.execute(
                "CREATE TABLE citation_edges (id INTEGER PRIMARY KEY AUTOINCREMENT, citing_paper_id INTEGER NOT NULL, cited_paper_id INTEGER NOT NULL)"
            )
            conn.execute(
                """
                CREATE TABLE task_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_name TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT,
                    model_name TEXT,
                    status TEXT NOT NULL,
                    input_hash TEXT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    log_path TEXT
                )
                """
            )
            conn.execute(
                """
                INSERT INTO papers (paper_uid, canonical_title, parse_status, summary_status, created_at, updated_at)
                VALUES ('legacy-1', 'Legacy Paper', 'done', 'failed', ?, ?)
                """,
                (now, now),
            )
            conn.execute(
                """
                INSERT INTO task_runs (task_name, target_type, target_id, model_name, status, input_hash, started_at, ended_at, log_path)
                VALUES ('summary', 'paper', '1', 'glm-5.1', 'failed', 'h0', ?, ?, 'data/logs/legacy.log')
                """,
                (now, now),
            )
            conn.commit()

        # Clear in-process cache so db_connection runs the one-time upgrade for this path
        from paperlab.storage import db as db_mod

        db_mod._indexed_paths.discard(db_path.resolve())

        runner = CliRunner()
        res_list = runner.invoke(cli, ["list", str(project_root)])
        assert res_list.exit_code == 0, res_list.output
        assert "Legacy Paper" in res_list.output

        res_show = runner.invoke(cli, ["show", str(project_root), "1"])
        assert res_show.exit_code == 0, res_show.output
        assert "data/logs/legacy.log" in res_show.output

        res_status = runner.invoke(cli, ["status", str(project_root)])
        assert res_status.exit_code == 0, res_status.output
        assert "Failed papers (1):" in res_status.output
    finally:
        shutil.rmtree(project_root, ignore_errors=True)
