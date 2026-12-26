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
        assert "record_origin" in paper_columns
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


def test_existing_db_migration_adds_record_origin_and_backfills_stubs() -> None:
    tmp_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    tmp_root.mkdir(parents=True, exist_ok=True)
    db_path = tmp_root / "legacy.db"

    try:
        from paperlab.storage.db import db_connection

        now = "2026-04-10T00:00:00+00:00"
        # Create a legacy database schema without record_origin
        with sqlite3.connect(db_path) as conn:
            conn.executescript(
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
                );
                CREATE TABLE papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_uid TEXT NOT NULL UNIQUE,
                    canonical_title TEXT,
                    normalized_title TEXT,
                    year INTEGER,
                    venue TEXT,
                    abstract TEXT,
                    doi TEXT,
                    arxiv_id TEXT,
                    openalex_id TEXT,
                    s2_paper_id TEXT,
                    language TEXT DEFAULT 'en',
                    parse_status TEXT DEFAULT 'pending',
                    enrich_status TEXT DEFAULT 'pending',
                    summary_status TEXT DEFAULT 'pending',
                    qa_status TEXT DEFAULT 'pending',
                    graph_status TEXT DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE paper_files (
                    paper_id INTEGER NOT NULL,
                    file_id INTEGER NOT NULL,
                    is_primary INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (paper_id, file_id),
                    FOREIGN KEY (paper_id) REFERENCES papers(id),
                    FOREIGN KEY (file_id) REFERENCES files(id)
                );
                CREATE TABLE sections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id INTEGER NOT NULL,
                    section_order INTEGER,
                    section_name TEXT,
                    section_type TEXT,
                    text_content TEXT,
                    token_count INTEGER
                );
                CREATE TABLE summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id INTEGER NOT NULL,
                    version TEXT NOT NULL,
                    lang TEXT NOT NULL DEFAULT 'zh',
                    model_name TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    summary_md TEXT NOT NULL,
                    evidence_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE qa_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id INTEGER NOT NULL,
                    qa_type TEXT NOT NULL,
                    category TEXT,
                    depth_level INTEGER DEFAULT 2,
                    question TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    answer_mode TEXT,
                    evidence_json TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE citation_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    citing_paper_id INTEGER NOT NULL,
                    cited_paper_id INTEGER NOT NULL,
                    edge_source TEXT NOT NULL,
                    edge_type TEXT NOT NULL DEFAULT 'cites',
                    confidence REAL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    UNIQUE (citing_paper_id, cited_paper_id, edge_source)
                );
                CREATE TABLE external_links (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id INTEGER NOT NULL,
                    link_type TEXT NOT NULL,
                    url TEXT NOT NULL,
                    source TEXT NOT NULL,
                    is_open_access INTEGER DEFAULT 0,
                    is_downloaded INTEGER DEFAULT 0,
                    local_path TEXT,
                    checked_at TEXT,
                    UNIQUE (paper_id, url)
                );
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
                );
                """
            )
            file_id = conn.execute(
                "INSERT INTO files (sha256, path, filename, imported_at) VALUES ('abc', '/tmp/a.pdf', 'a.pdf', ?)",
                (now,),
            ).lastrowid
            lib_paper_id = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, created_at, updated_at) VALUES ('p-lib', 'Library Paper', ?, ?)",
                (now, now),
            ).lastrowid
            conn.execute(
                "INSERT INTO paper_files (paper_id, file_id, is_primary) VALUES (?, ?, 1)",
                (lib_paper_id, file_id),
            )
            stub_paper_id = conn.execute(
                "INSERT INTO papers (paper_uid, canonical_title, created_at, updated_at) VALUES ('p-stub', 'Stub Paper', ?, ?)",
                (now, now),
            ).lastrowid
            conn.execute(
                "INSERT INTO citation_edges (citing_paper_id, cited_paper_id, edge_source, created_at) VALUES (?, ?, 'openalex', ?)",
                (stub_paper_id, lib_paper_id, now),
            )
            conn.execute(
                "INSERT INTO external_links (paper_id, link_type, url, source, is_open_access, checked_at) "
                "VALUES (?, 'oa_pdf', 'https://example.org/stub.pdf', 'citation_tracking', 1, ?)",
                (stub_paper_id, now),
            )
            conn.commit()

        # Opening via db_connection should automatically migrate on startup
        with db_connection(db_path) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(papers)").fetchall()}
            assert "record_origin" in columns
            origins = dict(conn.execute("SELECT id, record_origin FROM papers").fetchall())
            edge_count = conn.execute("SELECT COUNT(*) FROM citation_edges").fetchone()[0]
            link_count = conn.execute("SELECT COUNT(*) FROM external_links").fetchone()[0]

        assert origins[lib_paper_id] == "library"
        assert origins[stub_paper_id] == "citation_stub"
        assert edge_count == 1
        assert link_count == 1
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

        def counting_ensure(conn: sqlite3.Connection) -> None:
            nonlocal ensure_calls
            ensure_calls += 1
            orig_ensure(conn)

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
