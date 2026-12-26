from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
from pathlib import Path
from uuid import uuid4

from click.testing import CliRunner

from paperlab.cli.display import resolve_paper_labels, truncate_label
from paperlab.cli.main import cli
from paperlab.parsing.canonical import CanonicalPaper, CanonicalSection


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
                "  base_url: https://open.bigmodel.cn/api/coding/paas/v4",
                "  summary_model: glm-5.1",
                "  qa_model: glm-5.1",
                "  lang: zh",
                "  max_retries: 2",
                "  research_context: multi-agent reinforcement learning",
                "citations:",
                "  default_year_start: 2024",
                "  default_year_end: 2026",
                "  default_max_results: 30",
                "  download_oa_only: false",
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


def _build_project_root() -> Path:
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)
    return project_root


def _fake_paper(title: str = "Parsed Paper") -> CanonicalPaper:
    return CanonicalPaper(
        source="pymupdf",
        paper_id="paper-test",
        title=title,
        authors=[],
        abstract="Abstract",
        year=2026,
        venue="Test Venue",
        doi=None,
        arxiv_id=None,
        sections=[CanonicalSection(name="Introduction", text="Intro text", order=1)],
        references_raw=[],
        full_text="Intro text",
        parse_quality=0.8,
    )


def _sample_summary() -> dict:
    return {
        "problem": "Problem",
        "main_contributions": ["Contribution"],
        "core_innovations": ["Innovation"],
        "method_summary": "Method",
        "experiment_summary": "Experiment",
        "limitations": ["Limitation"],
        "key_takeaways": ["Takeaway"],
        "relation_to_user_research": "Relation",
        "evidence": [{"claim": "Claim", "quote": "Quote"}],
    }


def _sample_qa() -> list[dict]:
    return [
        {
            "type": "reviewer",
            "question": "Question?",
            "answer": "Answer.",
            "category": "method",
            "depth_level": 2,
            "answer_mode": "explicit",
            "evidence": "Evidence",
        }
    ]


def test_truncate_label_normalizes_whitespace_and_truncates() -> None:
    assert truncate_label("  Short\n  Title  ", max_len=20) == "Short Title"
    truncated = truncate_label("A Very Long Academic Paper Title That Exceeds Limit", max_len=24)
    assert len(truncated) <= 24
    assert truncated.endswith("...")


def test_resolve_paper_labels_fallback_chain() -> None:
    project_root = _build_project_root()
    try:
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(project_root)
        now = "2026-04-28T00:00:00+00:00"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO files (id, sha256, path, filename, imported_at) VALUES (1, 's1', '/tmp/a.pdf', 'first.pdf', ?)",
                (now,),
            )
            conn.execute(
                "INSERT INTO files (id, sha256, path, filename, imported_at) VALUES (2, 's2', '/tmp/b.pdf', 'second.pdf', ?)",
                (now,),
            )
            conn.execute(
                "INSERT INTO papers (id, paper_uid, canonical_title, created_at, updated_at) VALUES (1, 'u1', 'Attention Is All You Need', ?, ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO papers (id, paper_uid, canonical_title, created_at, updated_at) VALUES (2, 'u2', NULL, ?, ?)",
                (now, now),
            )
            conn.execute(
                "INSERT INTO papers (id, paper_uid, canonical_title, created_at, updated_at) VALUES (3, 'u3', '   ', ?, ?)",
                (now, now),
            )
            conn.execute("INSERT INTO paper_files (paper_id, file_id, is_primary) VALUES (1, 1, 1)")
            conn.execute("INSERT INTO paper_files (paper_id, file_id, is_primary) VALUES (2, 2, 1)")
            conn.commit()

        labels = resolve_paper_labels(db_path, [1, 2, 3, 999])
        assert labels == {
            1: "Attention Is All You Need",
            2: "second.pdf",
            3: "paper #3",
            999: "paper #999",
        }
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_logging_routes_to_stderr_and_silences_http_loggers_by_default(monkeypatch) -> None:
    project_root = _build_project_root()
    try:
        from paperlab.cli.init_cmd import init_project

        init_project(project_root)

        def noisy_doctor(root, check_llm=False):
            logging.getLogger("httpx").info("HTTP Request: POST https://api.example.com")
            logging.getLogger("httpcore").info("httpcore connection pool")
            logging.getLogger("openai").info("openai client info")
            logging.getLogger("urllib3").info("urllib3 connection info")
            logging.getLogger("paperlab.test").warning("custom warning message")
            return {
                "config": True,
                "prompts": True,
                "database": True,
                "dependencies": {"openai": True, "requests": True, "fitz": True, "deepxiv_sdk": True},
                "llm_check": None,
            }

        monkeypatch.setattr("paperlab.cli.doctor_cmd.run_doctor", noisy_doctor)

        runner = CliRunner()
        result = runner.invoke(cli, ["doctor", str(project_root)])

        assert result.exit_code == 0
        assert "[OK]" in result.stdout
        assert "custom warning message" not in result.stdout
        assert "HTTP Request" not in result.stdout
        assert "openai client info" not in result.stdout
        assert "custom warning message" in result.stderr
        assert "HTTP Request" not in result.stderr
        assert "httpcore connection pool" not in result.stderr
        assert "openai client info" not in result.stderr
        assert "urllib3 connection info" not in result.stderr
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_verbose_flag_enables_http_and_debug_logs_on_stderr(monkeypatch) -> None:
    project_root = _build_project_root()
    try:
        from paperlab.cli.init_cmd import init_project

        init_project(project_root)

        def noisy_doctor(root, check_llm=False):
            logging.getLogger("httpx").info("HTTP Request: POST https://api.example.com")
            logging.getLogger("openai").debug("openai debug trace")
            return {
                "config": True,
                "prompts": True,
                "database": True,
                "dependencies": {"openai": True, "requests": True, "fitz": True, "deepxiv_sdk": True},
                "llm_check": None,
            }

        monkeypatch.setattr("paperlab.cli.doctor_cmd.run_doctor", noisy_doctor)

        runner = CliRunner()
        result = runner.invoke(cli, ["--verbose", "doctor", str(project_root)])

        assert result.exit_code == 0
        assert "HTTP Request" not in result.stdout
        assert "openai debug trace" not in result.stdout
        assert "HTTP Request: POST https://api.example.com" in result.stderr
        assert "openai debug trace" in result.stderr
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_run_cli_prints_stage_banners_and_upfront_counts(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    (imports / "paper.pdf").write_bytes(b"pdf")

    try:
        from paperlab.cli.init_cmd import init_project

        init_project(project_root)

        def fake_parse(project_root_arg, paper_id, input_path, deepxiv_token=None):
            paper = _fake_paper("Graph Attention Networks")
            parsed_dir = Path(project_root_arg) / "data" / "parsed"
            parsed_dir.mkdir(parents=True, exist_ok=True)
            (parsed_dir / f"{paper_id}.json").write_text(
                json.dumps(paper.to_dict(), ensure_ascii=False),
                encoding="utf-8",
            )
            with sqlite3.connect(Path(project_root_arg) / "db" / "papers.db") as conn:
                conn.execute(
                    "UPDATE papers SET canonical_title = ?, parse_status = 'done' WHERE id = ?",
                    (paper.title, paper_id),
                )
                conn.commit()
            return paper

        monkeypatch.setattr("paperlab.cli.parse_cmd.parse_and_persist", fake_parse)
        monkeypatch.setattr(
            "paperlab.llm.summary.call_llm",
            lambda *args, **kwargs: json.dumps(_sample_summary()),
        )
        monkeypatch.setattr(
            "paperlab.llm.qa.call_llm",
            lambda *args, **kwargs: json.dumps(_sample_qa()),
        )

        runner = CliRunner()
        result = runner.invoke(cli, ["run", str(project_root), str(imports)])

        assert result.exit_code == 0
        assert "Run complete" in result.stdout
        assert "[1/6] Ingest" not in result.stdout

        for banner in (
            "[1/6] Ingest",
            "[2/6] Parse",
            "[3/6] Summarize",
            "[4/6] QA",
            "[5/6] Export summaries",
            "[6/6] Export QA",
        ):
            assert banner in result.stderr

        assert "Parsing 1 paper(s)..." in result.stderr
        assert "Summarizing 1 paper(s)..." in result.stderr
        assert "Generating QA for 1 paper(s)..." in result.stderr
        assert "[1/1]" in result.stderr
        assert "Graph Attention Networks" in result.stderr
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_summarize_qa_citations_emit_progress_for_success_and_warning(monkeypatch, capsys) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    (imports / "alpha.pdf").write_bytes(b"alpha")
    (imports / "beta.pdf").write_bytes(b"beta")

    try:
        from paperlab.cli.citations_cmd import citations_forward_cmd
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.init_cmd import init_project
        from paperlab.cli.parse_cmd import parse_path
        from paperlab.cli.qa_cmd import qa_path
        from paperlab.cli.summarize_cmd import summarize_path

        db_path = init_project(project_root)
        ingest_path(project_root, imports)

        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE papers SET canonical_title = 'Alpha Study' WHERE id = 1")
            conn.commit()

        # 1. parse_path: paper 1 succeeds, paper 2 fails
        def fake_parse(root, paper_id, input_path, deepxiv_token=None):
            if paper_id == 2:
                raise RuntimeError("corrupt pdf")
            return _fake_paper("Alpha Study")

        monkeypatch.setattr("paperlab.cli.parse_cmd.parse_and_persist", fake_parse)
        parse_res = parse_path(project_root, paper_ids=[1, 2])
        assert parse_res.completed == [1]
        assert parse_res.failed == [2]
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Parsing 2 paper(s)..." in captured.err
        assert "[1/2] OK" in captured.err
        assert "Alpha Study" in captured.err
        assert "[2/2] WARN" in captured.err
        assert "#2 beta.pdf" in captured.err
        assert "corrupt pdf" in captured.err

        # 2. summarize_path: paper 1 succeeds, paper 2 fails
        def fake_summarize(root, pid):
            if pid == 2:
                raise ValueError("bad json")

        monkeypatch.setattr("paperlab.cli.summarize_cmd.summarize_paper", fake_summarize)
        summarized = summarize_path(project_root, paper_ids=[1, 2])
        assert summarized == [1]
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Summarizing 2 paper(s)..." in captured.err
        assert "[1/2] OK" in captured.err
        assert "Alpha Study" in captured.err
        assert "[2/2] WARN" in captured.err
        assert "#2 beta.pdf" in captured.err
        assert "bad json" in captured.err

        # 3. qa_path: paper 1 succeeds, paper 2 fails
        def fake_qa(root, pid):
            if pid == 2:
                raise ValueError("qa timeout")

        monkeypatch.setattr("paperlab.cli.qa_cmd.generate_qa", fake_qa)
        qa_done = qa_path(project_root, paper_ids=[1, 2])
        assert qa_done == [1]
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Generating QA for 2 paper(s)..." in captured.err
        assert "[1/2] OK" in captured.err
        assert "Alpha Study" in captured.err
        assert "[2/2] WARN" in captured.err
        assert "#2 beta.pdf" in captured.err
        assert "qa timeout" in captured.err

        # 4. citations_forward_cmd: paper 1 succeeds, paper 2 fails
        def fake_citations(root, pid, **kwargs):
            if pid == 2:
                raise RuntimeError("api rate limit")
            return [101, 102]

        monkeypatch.setattr("paperlab.cli.citations_cmd.track_forward_citations", fake_citations)
        citing = citations_forward_cmd(project_root, paper_ids=[1, 2])
        assert citing == [101, 102]
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Tracking forward citations for 2 paper(s)..." in captured.err
        assert "[1/2] OK" in captured.err
        assert "Alpha Study" in captured.err
        assert "2 citing paper(s)" in captured.err
        assert "[2/2] WARN" in captured.err
        assert "#2 beta.pdf" in captured.err
        assert "api rate limit" in captured.err
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_concurrent_summarize_and_qa_emit_in_completion_order(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    (imports / "slow.pdf").write_bytes(b"slow")
    (imports / "fast.pdf").write_bytes(b"fast")

    try:
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.init_cmd import init_project
        from paperlab.cli.qa_cmd import qa_path
        from paperlab.cli.summarize_cmd import summarize_path

        db_path = init_project(project_root)
        ingest_path(project_root, imports)
        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE papers SET canonical_title = 'Slow Paper' WHERE id = 1")
            conn.execute("UPDATE papers SET canonical_title = 'Fast Paper' WHERE id = 2")
            conn.commit()

        # Test summarize_path with concurrency=2: paper 2 finishes before paper 1 is unblocked.
        fast_reported = threading.Event()
        emitted_summarize: list[str] = []

        def fake_echo_summarize(msg: str) -> None:
            emitted_summarize.append(msg)
            if "Fast Paper" in msg:
                fast_reported.set()

        def fake_summarize(root, pid):
            if pid == 1:
                assert fast_reported.wait(timeout=3.0), "Expected paper 2 progress before paper 1 finished"

        monkeypatch.setattr("paperlab.cli.display.echo_stderr", fake_echo_summarize)
        monkeypatch.setattr("paperlab.cli.summarize_cmd.echo_stage_count", lambda action, count: emitted_summarize.append(f"{action} {count} paper(s)..."))
        monkeypatch.setattr("paperlab.cli.summarize_cmd.summarize_paper", fake_summarize)

        completed_sum = summarize_path(project_root, paper_ids=[1, 2], concurrency=2)
        assert completed_sum == [2, 1]
        progress_lines = [line for line in emitted_summarize if "[1/2]" in line or "[2/2]" in line]
        assert len(progress_lines) == 2
        assert "[1/2]" in progress_lines[0] and "Fast Paper" in progress_lines[0]
        assert "[2/2]" in progress_lines[1] and "Slow Paper" in progress_lines[1]

        # Test qa_path with concurrency=2: paper 2 finishes before paper 1 is unblocked.
        fast_qa_reported = threading.Event()
        emitted_qa: list[str] = []

        def fake_echo_qa(msg: str) -> None:
            emitted_qa.append(msg)
            if "Fast Paper" in msg:
                fast_qa_reported.set()

        def fake_qa(root, pid):
            if pid == 1:
                assert fast_qa_reported.wait(timeout=3.0), "Expected QA paper 2 progress before paper 1 finished"

        monkeypatch.setattr("paperlab.cli.display.echo_stderr", fake_echo_qa)
        monkeypatch.setattr("paperlab.cli.qa_cmd.echo_stage_count", lambda action, count: emitted_qa.append(f"{action} {count} paper(s)..."))
        monkeypatch.setattr("paperlab.cli.qa_cmd.generate_qa", fake_qa)

        completed_qa = qa_path(project_root, paper_ids=[1, 2], concurrency=2)
        assert completed_qa == [2, 1]
        qa_progress_lines = [line for line in emitted_qa if "[1/2]" in line or "[2/2]" in line]
        assert len(qa_progress_lines) == 2
        assert "[1/2]" in qa_progress_lines[0] and "Fast Paper" in qa_progress_lines[0]
        assert "[2/2]" in qa_progress_lines[1] and "Slow Paper" in qa_progress_lines[1]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)
