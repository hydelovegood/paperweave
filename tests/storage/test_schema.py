from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

CORE_TABLES = {
    "files",
    "papers",
    "paper_files",
    "sections",
    "summaries",
    "qa_items",
    "citation_edges",
    "external_links",
    "task_runs",
}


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


def test_init_project_creates_database_and_core_tables() -> None:
    tmp_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    tmp_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(tmp_root)

    try:
        from paperlab.cli.init_cmd import init_project

        init_project(str(tmp_root))
        db_path = tmp_root / "db" / "papers.db"
        assert db_path.exists()

        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()

        existing_tables = {row[0] for row in rows}
        assert CORE_TABLES.issubset(existing_tables)

        paper_columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(papers)").fetchall()
        }
        assert "citation_status" in paper_columns
        assert "parse_quality" in paper_columns
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_init_project_bootstraps_missing_project_files() -> None:
    tmp_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(str(tmp_root))

        assert db_path.exists()
        assert (tmp_root / "configs" / "app.yaml").exists()
        assert (tmp_root / "configs" / "prompts" / "summary_system_v1.txt").exists()
        assert (tmp_root / "configs" / "prompts" / "summary_user_v1.txt").exists()
        assert (tmp_root / "configs" / "prompts" / "qa_system_v1.txt").exists()
        assert (tmp_root / "configs" / "prompts" / "qa_user_v1.txt").exists()
        assert (tmp_root / ".env.example").exists()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_init_project_bootstraps_production_ready_prompts() -> None:
    tmp_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        from paperlab.cli.init_cmd import init_project

        init_project(str(tmp_root))

        summary_system = (tmp_root / "configs" / "prompts" / "summary_system_v1.txt").read_text(encoding="utf-8")
        qa_system = (tmp_root / "configs" / "prompts" / "qa_system_v1.txt").read_text(encoding="utf-8")
        biomed_summary_system = (tmp_root / "configs" / "prompts" / "summary_biomed_v1.txt").read_text(encoding="utf-8")
        biomed_qa_system = (tmp_root / "configs" / "prompts" / "qa_biomed_v1.txt").read_text(encoding="utf-8")

        assert '"problem"' in summary_system
        assert '"author_defense"' in qa_system
        assert '"study_question"' in biomed_summary_system
        assert '"methodological"' in biomed_qa_system
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_task_runs_has_error_message_column_and_upgrades_legacy_db() -> None:
    tmp_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    tmp_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_root / "db" / "papers.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Simulate a pre-existing database created before task_runs.error_message existed.
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_uid TEXT NOT NULL UNIQUE,
                    canonical_title TEXT,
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
                INSERT INTO task_runs (task_name, target_type, target_id, model_name, status, input_hash, started_at, ended_at, log_path)
                VALUES ('summary', 'paper', '1', 'glm-5.1', 'done', 'abc', '2026-04-01T00:00:00+00:00', '2026-04-01T00:01:00+00:00', 'data/logs/old.log')
                """
            )
            conn.commit()

        from paperlab.storage.db import db_connection

        with db_connection(db_path) as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(task_runs)").fetchall()}
            assert "error_message" in cols
            existing = conn.execute(
                "SELECT task_name, status, log_path, error_message FROM task_runs"
            ).fetchall()
            assert existing == [("summary", "done", "data/logs/old.log", None)]
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_db_connection_initializes_indexes_once_under_concurrency(monkeypatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from paperlab.cli.init_cmd import init_project
    from paperlab.storage import db as db_mod

    tmp_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    tmp_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(tmp_root)

    try:
        db_path = init_project(str(tmp_root)).resolve()
        with db_mod._indexed_paths_lock:
            db_mod._indexed_paths.discard(db_path)

        ensure_calls = 0
        orig_ensure = db_mod._ensure_indexes

        def counting_ensure(conn: sqlite3.Connection) -> bool:
            nonlocal ensure_calls
            ensure_calls += 1
            return orig_ensure(conn)

        monkeypatch.setattr(db_mod, "_ensure_indexes", counting_ensure)

        barrier = threading.Barrier(8)

        def worker(_idx: int) -> None:
            barrier.wait()
            with db_mod.db_connection(db_path) as conn:
                conn.execute("SELECT 1").fetchone()

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))

        assert ensure_calls == 1
        assert db_path in db_mod._indexed_paths
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
