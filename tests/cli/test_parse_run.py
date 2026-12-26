from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from click.testing import CliRunner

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


def test_parse_and_run_help_are_registered() -> None:
    runner = CliRunner()

    parse_result = runner.invoke(cli, ["parse", "--help"])
    run_result = runner.invoke(cli, ["run", "--help"])

    assert parse_result.exit_code == 0
    assert run_result.exit_code == 0


def test_parse_path_processes_changed_papers_and_skips_done(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    pending_pdf = imports / "pending.pdf"
    done_pdf = imports / "done.pdf"
    pending_pdf.write_bytes(b"pending")
    done_pdf.write_bytes(b"done")

    try:
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(project_root)
        ingest_path(project_root, imports)

        with sqlite3.connect(db_path) as conn:
            done_id = conn.execute(
                "SELECT p.id FROM papers p JOIN paper_files pf ON pf.paper_id = p.id JOIN files f ON f.id = pf.file_id WHERE f.filename = ?",
                ("done.pdf",),
            ).fetchone()[0]
            conn.execute("UPDATE papers SET parse_status = 'done' WHERE id = ?", (done_id,))
            conn.commit()

        calls: list[tuple[int, Path]] = []

        def fake_parse(project_root_arg, paper_id, input_path, deepxiv_token=None):
            calls.append((paper_id, Path(input_path)))
            return _fake_paper()

        monkeypatch.setattr("paperlab.cli.parse_cmd.parse_and_persist", fake_parse)

        from paperlab.cli.parse_cmd import parse_path

        result = parse_path(project_root)

        assert result.completed == [calls[0][0]]
        assert result.failed == []
        assert [path.name for _, path in calls] == ["pending.pdf"]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_path_fail_fast_stops_after_first_failure(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    (imports / "a.pdf").write_bytes(b"a")
    (imports / "b.pdf").write_bytes(b"b")

    try:
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.init_cmd import init_project

        init_project(project_root)
        ingest_path(project_root, imports)

        calls = 0

        def fail_parse(*args, **kwargs):
            nonlocal calls
            calls += 1
            raise RuntimeError("parse failed")

        monkeypatch.setattr("paperlab.cli.parse_cmd.parse_and_persist", fail_parse)

        from paperlab.cli.parse_cmd import parse_path

        with pytest.raises(RuntimeError, match="parse failed"):
            parse_path(project_root, fail_fast=True)

        assert calls == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_run_path_ingests_parses_summarizes_qa_and_exports(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    (imports / "paper.pdf").write_bytes(b"pdf")

    try:
        from paperlab.cli.init_cmd import init_project

        init_project(project_root)

        def fake_parse(project_root_arg, paper_id, input_path, deepxiv_token=None):
            paper = _fake_paper("Run Paper")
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

        from paperlab.cli.run_cmd import run_path

        result = run_path(project_root, imports)

        assert result.ingest.registered == 1
        assert result.parse.completed == [1]
        assert result.summarized == [1]
        assert result.qa == [1]
        assert result.summary_exports == 1
        assert result.qa_exports == 1
        assert (project_root / "data" / "exports" / "summary.md").exists()
        assert (project_root / "data" / "exports" / "QA.md").exists()
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_run_path_force_reprocesses_done_papers(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    paper_path = imports / "paper.pdf"
    paper_path.write_bytes(b"pdf")

    try:
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(project_root)
        ingest_path(project_root, paper_path)

        parsed_dir = project_root / "data" / "parsed"
        parsed_dir.mkdir(parents=True, exist_ok=True)
        parsed_dir.joinpath("1.json").write_text(
            json.dumps(_fake_paper("Done Paper").to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE papers SET canonical_title = 'Done Paper', parse_status = 'done', summary_status = 'done', qa_status = 'done'"
            )
            conn.execute(
                """
                INSERT INTO summaries (paper_id, version, lang, model_name, summary_json, summary_md, created_at)
                VALUES (1, 'v1', 'zh', 'glm-5.1', '{}', '# Old', '2026-04-28T00:00:00+00:00')
                """
            )
            conn.execute(
                """
                INSERT INTO qa_items (paper_id, version, qa_type, question, answer_text, created_at)
                VALUES (1, 'v1', 'reviewer', 'Old?', 'Old.', '2026-04-28T00:00:00+00:00')
                """
            )
            conn.commit()

        parse_calls = 0

        def fake_parse(project_root_arg, paper_id, input_path, deepxiv_token=None):
            nonlocal parse_calls
            parse_calls += 1
            with sqlite3.connect(Path(project_root_arg) / "db" / "papers.db") as conn:
                conn.execute(
                    "UPDATE papers SET parse_status = 'done' WHERE id = ?",
                    (paper_id,),
                )
                conn.commit()
            return _fake_paper("Done Paper")

        monkeypatch.setattr("paperlab.cli.parse_cmd.parse_and_persist", fake_parse)
        monkeypatch.setattr(
            "paperlab.llm.summary.call_llm",
            lambda *args, **kwargs: json.dumps(_sample_summary()),
        )
        monkeypatch.setattr(
            "paperlab.llm.qa.call_llm",
            lambda *args, **kwargs: json.dumps(_sample_qa()),
        )

        from paperlab.cli.run_cmd import run_path

        result = run_path(project_root, imports, all_=True, force=True)

        assert parse_calls == 1
        assert result.parse.completed == [1]
        assert result.summarized == [1]
        assert result.qa == [1]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_and_run_cli_concurrency_options() -> None:
    runner = CliRunner()

    parse_help = runner.invoke(cli, ["parse", "--help"])
    run_help = runner.invoke(cli, ["run", "--help"])

    assert parse_help.exit_code == 0
    assert "--concurrency" in parse_help.output
    assert "default: 1" in parse_help.output
    assert run_help.exit_code == 0
    assert "--concurrency" in run_help.output
    assert "parse, summary, and QA" in run_help.output

    bad_zero = runner.invoke(cli, ["parse", "/tmp/nonexistent", "--concurrency", "0"])
    bad_neg = runner.invoke(cli, ["parse", "/tmp/nonexistent", "--concurrency", "-2"])
    bad_run = runner.invoke(cli, ["run", "/tmp/nonexistent", "/tmp/pdfs", "--concurrency", "0"])
    assert bad_zero.exit_code != 0
    assert bad_neg.exit_code != 0
    assert bad_run.exit_code != 0

    from paperlab.cli.parse_cmd import parse_path

    with pytest.raises(ValueError, match="concurrency"):
        parse_path("/tmp/nonexistent", concurrency=0)


def test_run_path_forwards_concurrency_to_parse_path(monkeypatch) -> None:
    captured: dict[str, int] = {}

    from paperlab.cli.parse_cmd import ParseResult
    from paperlab.ingest.registry import IngestResult

    monkeypatch.setattr(
        "paperlab.cli.run_cmd.ingest_path",
        lambda *args, **kwargs: IngestResult(discovered=0, registered=0, updated=0, skipped_duplicates=0),
    )

    def fake_parse_path(*args, **kwargs):
        captured["parse"] = kwargs["concurrency"]
        return ParseResult(completed=[], failed=[])

    def fake_summary_and_qa(*args, **kwargs):
        captured["summary_and_qa"] = kwargs["concurrency"]
        return [], []

    monkeypatch.setattr("paperlab.cli.run_cmd.parse_path", fake_parse_path)
    monkeypatch.setattr("paperlab.cli.run_cmd._run_summary_and_qa_concurrent", fake_summary_and_qa)
    monkeypatch.setattr("paperlab.cli.run_cmd.export_summary_cmd", lambda *args, **kwargs: 0)
    monkeypatch.setattr("paperlab.cli.run_cmd.export_qa_cmd", lambda *args, **kwargs: 0)

    from paperlab.cli.run_cmd import run_path

    run_path("/tmp/proj", "/tmp/pdfs", concurrency=4)

    assert captured == {"parse": 4, "summary_and_qa": 4}


def test_parse_path_parallel_matches_sequential_output_and_ordering(monkeypatch) -> None:
    import threading
    import time

    from paperlab.cli.ingest_cmd import ingest_path
    from paperlab.cli.init_cmd import init_project
    from paperlab.cli.parse_cmd import parse_path

    def run_with_concurrency(concurrency: int) -> tuple[list[int], dict[int, dict], list[tuple], int]:
        project_root = _build_project_root()
        imports = project_root / "imports"
        imports.mkdir(parents=True)
        for idx in range(10):
            (imports / f"paper_{idx:02d}.pdf").write_bytes(f"pdf-{idx}".encode())

        try:
            db_path = init_project(project_root)
            ingest_path(project_root, imports)

            lock = threading.Lock()
            active = 0
            max_active = 0

            def fake_head(path, max_pages=2):
                stem = Path(path).stem
                num = int(stem.split("_")[1])
                return f"Parallel Test Paper {num}\narXiv:2501.000{num:02d} [cs.LG]"

            def fake_deepxiv(arxiv_id: str, token: str | None = None):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.02)
                    return CanonicalPaper(
                        source="deepxiv",
                        paper_id=f"paper-{arxiv_id}",
                        title=f"Title {arxiv_id}",
                        authors=[{"name": "Author"}],
                        abstract=f"Abstract {arxiv_id}",
                        year=2025,
                        venue="arXiv",
                        doi=None,
                        arxiv_id=arxiv_id,
                        sections=[CanonicalSection(name="Intro", text=f"Text {arxiv_id}", order=1)],
                        references_raw=[],
                        full_text=f"Text {arxiv_id}",
                        parse_quality=1.0,
                    )
                finally:
                    with lock:
                        active -= 1

            monkeypatch.setattr("paperlab.enrich.biomed_pre_enrich.read_pdf_head_text", fake_head)
            monkeypatch.setattr("paperlab.parsing.pipeline.read_pdf_head_text", fake_head)
            monkeypatch.setattr("paperlab.parsing.pipeline.parse_arxiv_paper", fake_deepxiv)

            result = parse_path(project_root, all_=True, concurrency=concurrency)
            assert result.failed == []

            parsed_dir = project_root / "data" / "parsed"
            parsed_jsons = {
                pid: json.loads((parsed_dir / f"{pid}.json").read_text(encoding="utf-8"))
                for pid in result.completed
            }
            with sqlite3.connect(db_path) as conn:
                rows = conn.execute(
                    "SELECT id, canonical_title, arxiv_id, parse_status FROM papers ORDER BY id"
                ).fetchall()
            return result.completed, parsed_jsons, rows, max_active
        finally:
            shutil.rmtree(project_root, ignore_errors=True)

    seq_ids, seq_jsons, seq_rows, seq_max_active = run_with_concurrency(1)
    par_ids, par_jsons, par_rows, par_max_active = run_with_concurrency(4)

    assert seq_max_active == 1
    assert par_max_active > 1
    assert par_ids == seq_ids
    assert par_jsons == seq_jsons
    assert par_rows == seq_rows


def test_parse_path_parallel_partial_failure_non_fail_fast(monkeypatch) -> None:
    import time

    from paperlab.cli.ingest_cmd import ingest_path
    from paperlab.cli.init_cmd import init_project
    from paperlab.cli.parse_cmd import parse_path

    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    for idx in range(6):
        (imports / f"p_{idx}.pdf").write_bytes(f"p-{idx}".encode())

    try:
        db_path = init_project(project_root)
        ingest_path(project_root, imports)

        def fake_parse(project_root_arg, paper_id, input_path, deepxiv_token=None):
            time.sleep(0.01)
            if paper_id in {2, 5}:
                raise RuntimeError(f"corrupt pdf {paper_id}")
            with sqlite3.connect(Path(project_root_arg) / "db" / "papers.db") as conn:
                conn.execute("UPDATE papers SET parse_status = 'done' WHERE id = ?", (paper_id,))
                conn.commit()
            return _fake_paper(f"Paper {paper_id}")

        monkeypatch.setattr("paperlab.cli.parse_cmd.parse_and_persist", fake_parse)

        result = parse_path(project_root, all_=True, concurrency=4, fail_fast=False)

        assert result.completed == [1, 3, 4, 6]
        assert result.failed == [2, 5]

        with sqlite3.connect(db_path) as conn:
            statuses = dict(conn.execute("SELECT id, parse_status FROM papers ORDER BY id").fetchall())
        assert statuses == {1: "done", 2: "failed", 3: "done", 4: "done", 5: "failed", 6: "done"}
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_path_parallel_fail_fast_stops_scheduling_and_raises(monkeypatch) -> None:
    import threading
    import time

    from paperlab.cli.ingest_cmd import ingest_path
    from paperlab.cli.init_cmd import init_project
    from paperlab.cli.parse_cmd import parse_path

    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    for idx in range(8):
        (imports / f"f_{idx}.pdf").write_bytes(f"f-{idx}".encode())

    try:
        db_path = init_project(project_root)
        ingest_path(project_root, imports)

        started: list[int] = []
        lock = threading.Lock()

        def fake_parse(project_root_arg, paper_id, input_path, deepxiv_token=None):
            with lock:
                started.append(paper_id)
            if paper_id == 1:
                raise RuntimeError("boom on paper 1")
            time.sleep(0.05)
            return _fake_paper(f"Paper {paper_id}")

        monkeypatch.setattr("paperlab.cli.parse_cmd.parse_and_persist", fake_parse)

        with pytest.raises(RuntimeError, match="boom on paper 1"):
            parse_path(project_root, all_=True, concurrency=2, fail_fast=True)

        # With concurrency=2 and immediate failure on paper 1, only the initial window should start
        assert len(started) <= 2

        with sqlite3.connect(db_path) as conn:
            status_1 = conn.execute("SELECT parse_status FROM papers WHERE id = 1").fetchone()[0]
        assert status_1 == "failed"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_parse_path_consolidates_sqlite_connections_and_avoids_duplicate_done_update(monkeypatch) -> None:
    from paperlab.cli.ingest_cmd import ingest_path
    from paperlab.cli.init_cmd import init_project
    from paperlab.cli.parse_cmd import parse_path
    from paperlab.storage import db as db_mod

    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    num_papers = 10
    for idx in range(num_papers):
        (imports / f"cs_{idx:02d}.pdf").write_bytes(f"cs-{idx}".encode())

    try:
        init_project(project_root)
        ingest_path(project_root, imports)

        monkeypatch.setattr(
            "paperlab.enrich.biomed_pre_enrich.read_pdf_head_text",
            lambda path, max_pages=2: f"CS Paper {Path(path).stem}\narXiv:2501.100{Path(path).stem[-2:]} [cs.AI]",
        )
        monkeypatch.setattr(
            "paperlab.parsing.pipeline.parse_arxiv_paper",
            lambda arxiv_id, token=None: _fake_paper(f"Paper {arxiv_id}"),
        )

        orig_connect = sqlite3.connect
        connect_count = 0
        done_updates = 0

        class _TracingConnection(sqlite3.Connection):
            def execute(self, sql, *args, **kwargs):
                nonlocal done_updates
                if "parse_status = 'done'" in sql:
                    done_updates += 1
                return super().execute(sql, *args, **kwargs)

        def counting_connect(*args, **kwargs):
            nonlocal connect_count
            connect_count += 1
            kwargs.setdefault("factory", _TracingConnection)
            return orig_connect(*args, **kwargs)

        monkeypatch.setattr(db_mod.sqlite3, "connect", counting_connect)

        result = parse_path(project_root, all_=True, concurrency=4)

        assert len(result.completed) == num_papers
        assert result.failed == []
        # 1 batch setup connection + 1 persist connection per paper = 11 total (<= 2 per paper)
        assert connect_count <= num_papers * 2
        assert done_updates == num_papers
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_run_path_force_without_all_only_reprocesses_changed_or_stale(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    done_pdf = imports / "done.pdf"
    stale_pdf = imports / "stale.pdf"
    done_pdf.write_bytes(b"done-pdf")
    stale_pdf.write_bytes(b"stale-pdf")

    try:
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(project_root)
        ingest_path(project_root, imports)

        parsed_dir = project_root / "data" / "parsed"
        parsed_dir.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(db_path) as conn:
            done_id = conn.execute(
                "SELECT p.id FROM papers p JOIN paper_files pf ON pf.paper_id = p.id JOIN files f ON f.id = pf.file_id WHERE f.filename = ?",
                ("done.pdf",),
            ).fetchone()[0]
            stale_id = conn.execute(
                "SELECT p.id FROM papers p JOIN paper_files pf ON pf.paper_id = p.id JOIN files f ON f.id = pf.file_id WHERE f.filename = ?",
                ("stale.pdf",),
            ).fetchone()[0]

            parsed_dir.joinpath(f"{done_id}.json").write_text(
                json.dumps(_fake_paper("Done Paper").to_dict(), ensure_ascii=False),
                encoding="utf-8",
            )
            conn.execute(
                "UPDATE papers SET canonical_title = 'Done Paper', parse_status = 'done', summary_status = 'done', qa_status = 'done' WHERE id = ?",
                (done_id,),
            )
            conn.execute(
                "UPDATE papers SET parse_status = 'stale', summary_status = 'stale', qa_status = 'stale' WHERE id = ?",
                (stale_id,),
            )
            conn.commit()

        parsed_ids: list[int] = []

        def fake_parse(project_root_arg, paper_id, input_path, deepxiv_token=None):
            parsed_ids.append(paper_id)
            paper = _fake_paper(f"Paper {paper_id}")
            (Path(project_root_arg) / "data" / "parsed" / f"{paper_id}.json").write_text(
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

        from paperlab.cli.run_cmd import run_path

        result = run_path(project_root, imports, force=True)

        assert parsed_ids == [stale_id]
        assert result.parse.completed == [stale_id]
        assert result.summarized == [stale_id]
        assert result.qa == [stale_id]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


@pytest.mark.parametrize(
    ("command_prefix", "target_attr", "return_value"),
    [
        (["parse"], "paperlab.cli.parse_cmd.parse_path", None),
        (["summarize"], "paperlab.cli.summarize_cmd.summarize_path", []),
        (["qa"], "paperlab.cli.qa_cmd.qa_path", []),
        (["citations", "forward"], "paperlab.cli.citations_cmd.citations_forward_cmd", []),
    ],
)
def test_cli_paper_ids_accepts_comma_separated_and_repeated(
    monkeypatch, command_prefix, target_attr, return_value
) -> None:
    from paperlab.cli.parse_cmd import ParseResult

    captured: list[list[int] | None] = []

    def fake_handler(*args, **kwargs):
        captured.append(kwargs.get("paper_ids"))
        return ParseResult() if return_value is None else return_value

    monkeypatch.setattr(target_attr, fake_handler)
    runner = CliRunner()

    comma_res = runner.invoke(cli, [*command_prefix, "/tmp/proj", "--paper-ids", "1,2,3"])
    assert comma_res.exit_code == 0, comma_res.output

    repeated_res = runner.invoke(
        cli, [*command_prefix, "/tmp/proj", "--paper-ids", "1", "--paper-ids", "2"]
    )
    assert repeated_res.exit_code == 0, repeated_res.output

    mixed_res = runner.invoke(
        cli, [*command_prefix, "/tmp/proj", "--paper-ids", "1, 2", "--paper-ids", "3"]
    )
    assert mixed_res.exit_code == 0, mixed_res.output

    assert captured == [[1, 2, 3], [1, 2], [1, 2, 3]]


@pytest.mark.parametrize("bad_value", ["abc", "1,abc,3", "1,,2", ","])
def test_cli_paper_ids_rejects_invalid_values(bad_value: str) -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["summarize", "/tmp/proj", "--paper-ids", bad_value])
    assert result.exit_code == 2
    assert "Invalid value for '--paper-ids'" in result.output


def test_cli_summarize_and_qa_fail_fast_propagate_first_worker_exception(monkeypatch) -> None:
    project_root = _build_project_root()
    imports = project_root / "imports"
    imports.mkdir(parents=True)
    (imports / "a.pdf").write_bytes(b"a")
    (imports / "b.pdf").write_bytes(b"b")

    try:
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(project_root)
        ingest_path(project_root, imports)

        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE papers SET parse_status = 'done'")
            conn.commit()

        summary_calls: list[int] = []

        def fail_summary(root, pid):
            summary_calls.append(pid)
            raise ValueError(f"summary boom {pid}")

        qa_calls: list[int] = []

        def fail_qa(root, pid):
            qa_calls.append(pid)
            raise ValueError(f"qa boom {pid}")

        monkeypatch.setattr("paperlab.cli.summarize_cmd.summarize_paper", fail_summary)
        monkeypatch.setattr("paperlab.cli.qa_cmd.generate_qa", fail_qa)

        runner = CliRunner()

        sum_result = runner.invoke(cli, ["summarize", str(project_root), "--fail-fast"])
        assert sum_result.exit_code != 0
        assert isinstance(sum_result.exception, ValueError)
        assert "summary boom" in str(sum_result.exception)
        assert len(summary_calls) == 1

        qa_result = runner.invoke(cli, ["qa", str(project_root), "--fail-fast"])
        assert qa_result.exit_code != 0
        assert isinstance(qa_result.exception, ValueError)
        assert "qa boom" in str(qa_result.exception)
        assert len(qa_calls) == 1
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def _setup_parsed_papers(project_root: Path, count: int) -> tuple[Path, Path]:
    from paperlab.cli.ingest_cmd import ingest_path
    from paperlab.cli.init_cmd import init_project

    imports = project_root / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    for idx in range(1, count + 1):
        (imports / f"paper_{idx}.pdf").write_bytes(f"pdf-{idx}".encode())

    db_path = init_project(project_root)
    ingest_path(project_root, imports)

    parsed_dir = project_root / "data" / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        paper_ids = [row[0] for row in conn.execute("SELECT id FROM papers ORDER BY id").fetchall()]
        for pid in paper_ids:
            paper = _fake_paper(f"Paper {pid}")
            (parsed_dir / f"{pid}.json").write_text(
                json.dumps(paper.to_dict(), ensure_ascii=False),
                encoding="utf-8",
            )
            conn.execute(
                "UPDATE papers SET canonical_title = ?, parse_status = 'done' WHERE id = ?",
                (paper.title, pid),
            )
        conn.commit()
    return db_path, imports


def test_run_path_single_paper_runs_summary_and_qa_concurrently_with_identical_outputs(monkeypatch) -> None:
    import threading

    from paperlab.cli.run_cmd import run_path

    seq_root = _build_project_root()
    conc_root = _build_project_root()

    try:
        seq_db, seq_imports = _setup_parsed_papers(seq_root, 1)
        conc_db, conc_imports = _setup_parsed_papers(conc_root, 1)

        monkeypatch.setattr(
            "paperlab.llm.summary.call_llm",
            lambda *args, **kwargs: json.dumps(_sample_summary()),
        )
        monkeypatch.setattr(
            "paperlab.llm.qa.call_llm",
            lambda *args, **kwargs: json.dumps(_sample_qa()),
        )
        seq_result = run_path(seq_root, seq_imports, concurrency=1)

        barrier = threading.Barrier(2, timeout=2.0)

        def concurrent_summary_llm(*args, **kwargs):
            barrier.wait()
            return json.dumps(_sample_summary())

        def concurrent_qa_llm(*args, **kwargs):
            barrier.wait()
            return json.dumps(_sample_qa())

        monkeypatch.setattr("paperlab.llm.summary.call_llm", concurrent_summary_llm)
        monkeypatch.setattr("paperlab.llm.qa.call_llm", concurrent_qa_llm)
        conc_result = run_path(conc_root, conc_imports, concurrency=4)

        assert conc_result.summarized == seq_result.summarized == [1]
        assert conc_result.qa == seq_result.qa == [1]
        assert conc_result.summary_exports == seq_result.summary_exports == 1
        assert conc_result.qa_exports == seq_result.qa_exports == 1

        assert (conc_root / "data" / "exports" / "summary.md").read_text(encoding="utf-8") == (
            seq_root / "data" / "exports" / "summary.md"
        ).read_text(encoding="utf-8")
        assert (conc_root / "data" / "exports" / "QA.md").read_text(encoding="utf-8") == (
            seq_root / "data" / "exports" / "QA.md"
        ).read_text(encoding="utf-8")

        with sqlite3.connect(seq_db) as seq_conn, sqlite3.connect(conc_db) as conc_conn:
            assert (
                conc_conn.execute("SELECT summary_status, qa_status FROM papers WHERE id = 1").fetchone()
                == seq_conn.execute("SELECT summary_status, qa_status FROM papers WHERE id = 1").fetchone()
                == ("done", "done")
            )
            assert (
                conc_conn.execute("SELECT paper_id, version, lang, model_name, summary_json FROM summaries").fetchall()
                == seq_conn.execute("SELECT paper_id, version, lang, model_name, summary_json FROM summaries").fetchall()
            )
            assert (
                conc_conn.execute(
                    "SELECT paper_id, version, qa_type, category, depth_level, question, answer_text FROM qa_items"
                ).fetchall()
                == seq_conn.execute(
                    "SELECT paper_id, version, qa_type, category, depth_level, question, answer_text FROM qa_items"
                ).fetchall()
            )
    finally:
        shutil.rmtree(seq_root, ignore_errors=True)
        shutil.rmtree(conc_root, ignore_errors=True)


def test_run_path_shared_pool_straggler_batch_is_faster_than_serialized_two_stage(monkeypatch) -> None:
    import time

    from paperlab.cli.qa_cmd import qa_path
    from paperlab.cli.run_cmd import run_path
    from paperlab.cli.summarize_cmd import summarize_path

    baseline_root = _build_project_root()
    shared_root = _build_project_root()

    try:
        _, _ = _setup_parsed_papers(baseline_root, 4)
        _, shared_imports = _setup_parsed_papers(shared_root, 4)

        def delayed_summary_llm(*args, **kwargs):
            user_prompt = kwargs.get("user_prompt", "")
            # Paper 4 is the slow straggler (1.50s); papers 1-3 are fast (0.01s)
            if "Paper 4" in user_prompt:
                time.sleep(1.50)
            else:
                time.sleep(0.01)
            return json.dumps(_sample_summary())

        def delayed_qa_llm(*args, **kwargs):
            user_prompt = kwargs.get("user_prompt", "")
            if "Paper 4" in user_prompt:
                time.sleep(1.50)
            else:
                time.sleep(0.01)
            return json.dumps(_sample_qa())

        # Include paper title in user prompts so the fake LLM knows which paper it is handling
        for root in (baseline_root, shared_root):
            (root / "configs" / "prompts" / "summary_user_v1.txt").write_text("{paper_title}", encoding="utf-8")
            (root / "configs" / "prompts" / "qa_user_v1.txt").write_text("{paper_title}", encoding="utf-8")

        monkeypatch.setattr("paperlab.llm.summary.call_llm", delayed_summary_llm)
        monkeypatch.setattr("paperlab.llm.qa.call_llm", delayed_qa_llm)

        from paperlab.cli.export_cmd import export_qa_cmd, export_summary_cmd
        from paperlab.cli.ingest_cmd import ingest_path
        from paperlab.cli.parse_cmd import parse_path

        baseline_imports = baseline_root / "imports"

        t0 = time.perf_counter()
        ingest_path(baseline_root, baseline_imports)
        parse_path(baseline_root, changed=True, all_=False)
        base_sum = summarize_path(baseline_root, concurrency=4)
        base_qa = qa_path(baseline_root, concurrency=4)
        export_summary_cmd(baseline_root)
        export_qa_cmd(baseline_root)
        two_stage_elapsed = time.perf_counter() - t0

        t1 = time.perf_counter()
        shared_result = run_path(shared_root, shared_imports, concurrency=4)
        shared_elapsed = time.perf_counter() - t1

        assert base_sum == [1, 2, 3, 4]
        assert base_qa == [1, 2, 3, 4]
        assert shared_result.summarized == [1, 2, 3, 4]
        assert shared_result.qa == [1, 2, 3, 4]
        assert shared_result.summary_exports == 4
        assert shared_result.qa_exports == 4
        assert two_stage_elapsed / shared_elapsed >= 1.5
    finally:
        shutil.rmtree(baseline_root, ignore_errors=True)
        shutil.rmtree(shared_root, ignore_errors=True)


@pytest.mark.parametrize("mode", ["summarize", "qa", "run"])
def test_fail_fast_cancels_queued_papers(monkeypatch, mode: str) -> None:
    import threading
    import time

    from paperlab.cli.qa_cmd import qa_path
    from paperlab.cli.run_cmd import run_path
    from paperlab.cli.summarize_cmd import summarize_path

    project_root = _build_project_root()

    try:
        _, imports = _setup_parsed_papers(project_root, 6)
        (project_root / "configs" / "prompts" / "summary_user_v1.txt").write_text("{paper_title}", encoding="utf-8")
        (project_root / "configs" / "prompts" / "qa_user_v1.txt").write_text("{paper_title}", encoding="utf-8")

        lock = threading.Lock()
        started_calls: list[str] = []

        def fake_llm(*args, **kwargs):
            prompt = kwargs.get("user_prompt", "")
            with lock:
                started_calls.append(prompt)
            if "Paper 1" in prompt:
                raise ValueError("simulated LLM outage")
            time.sleep(0.12)
            return json.dumps(_sample_summary() if mode == "summarize" else _sample_qa())

        if mode == "summarize":
            monkeypatch.setattr("paperlab.llm.summary.call_llm", fake_llm)
            with pytest.raises(ValueError, match="simulated LLM outage"):
                summarize_path(project_root, fail_fast=True, concurrency=2)
            assert len(started_calls) < 6
        elif mode == "qa":
            monkeypatch.setattr("paperlab.llm.qa.call_llm", fake_llm)
            with pytest.raises(ValueError, match="simulated LLM outage"):
                qa_path(project_root, fail_fast=True, concurrency=2)
            assert len(started_calls) < 6
        else:
            def fake_summary(*args, **kwargs):
                prompt = kwargs.get("user_prompt", "")
                with lock:
                    started_calls.append(f"summary:{prompt}")
                if "Paper 1" in prompt:
                    raise ValueError("simulated LLM outage")
                time.sleep(0.12)
                return json.dumps(_sample_summary())

            def fake_qa(*args, **kwargs):
                prompt = kwargs.get("user_prompt", "")
                with lock:
                    started_calls.append(f"qa:{prompt}")
                time.sleep(0.12)
                return json.dumps(_sample_qa())

            monkeypatch.setattr("paperlab.llm.summary.call_llm", fake_summary)
            monkeypatch.setattr("paperlab.llm.qa.call_llm", fake_qa)
            with pytest.raises(ValueError, match="simulated LLM outage"):
                run_path(project_root, imports, fail_fast=True, concurrency=2)
            assert len(started_calls) < 6
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_run_path_concurrent_fail_fast_false_completes_remaining_and_marks_failed(monkeypatch) -> None:
    from paperlab.cli.run_cmd import run_path

    project_root = _build_project_root()

    try:
        db_path, imports = _setup_parsed_papers(project_root, 3)
        (project_root / "configs" / "prompts" / "summary_user_v1.txt").write_text("{paper_title}", encoding="utf-8")
        (project_root / "configs" / "prompts" / "qa_user_v1.txt").write_text("{paper_title}", encoding="utf-8")

        def flaky_summary(*args, **kwargs):
            if "Paper 2" in kwargs.get("user_prompt", ""):
                raise ValueError("bad summary json")
            return json.dumps(_sample_summary())

        def flaky_qa(*args, **kwargs):
            if "Paper 3" in kwargs.get("user_prompt", ""):
                raise ValueError("bad qa json")
            return json.dumps(_sample_qa())

        monkeypatch.setattr("paperlab.llm.summary.call_llm", flaky_summary)
        monkeypatch.setattr("paperlab.llm.qa.call_llm", flaky_qa)

        result = run_path(project_root, imports, fail_fast=False, concurrency=2)

        assert result.summarized == [1, 3]
        assert result.qa == [1, 2]
        assert result.summary_exports == 2
        assert result.qa_exports == 2

        with sqlite3.connect(db_path) as conn:
            statuses = conn.execute(
                "SELECT id, summary_status, qa_status FROM papers ORDER BY id"
            ).fetchall()
        assert statuses == [
            (1, "done", "done"),
            (2, "failed", "done"),
            (3, "done", "failed"),
        ]
    finally:
        shutil.rmtree(project_root, ignore_errors=True)
