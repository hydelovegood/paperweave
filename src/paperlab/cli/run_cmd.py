from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from paperlab.cli.display import echo_stage, echo_stderr
from paperlab.cli.export_cmd import export_qa_cmd, export_summary_cmd
from paperlab.cli.ingest_cmd import ingest_path
from paperlab.cli.parse_cmd import ParseResult, parse_path
from paperlab.cli.qa_cmd import qa_path
from paperlab.cli.summarize_cmd import summarize_path
from paperlab.ingest.registry import IngestResult


@dataclass(frozen=True, slots=True)
class RunResult:
    ingest: IngestResult
    parse: ParseResult
    summarized: list[int]
    qa: list[int]
    summary_exports: int
    qa_exports: int


def run_path(
    project_root: Path | str,
    target: Path | str,
    *,
    recursive: bool = False,
    all_: bool = False,
    force: bool = False,
    fail_fast: bool = False,
    concurrency: int = 1,
    force_pubmed_arxiv: bool = False,
) -> RunResult:
    echo_stage(1, 6, "Ingest")
    ingest_result = ingest_path(project_root, target, recursive=recursive)
    echo_stderr(
        f"  Discovered {ingest_result.discovered} file(s) "
        f"({ingest_result.registered} registered, {ingest_result.updated} updated, "
        f"{ingest_result.skipped_duplicates} duplicate(s))."
    )

    echo_stage(2, 6, "Parse")
    parse_result = parse_path(
        project_root,
        changed=not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
        force_pubmed_arxiv=force_pubmed_arxiv,
    )

    echo_stage(3, 6, "Summarize")
    summarized = summarize_path(
        project_root,
        changed=not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
    )

    echo_stage(4, 6, "QA")
    qa_completed = qa_path(
        project_root,
        changed=not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
    )

    echo_stage(5, 6, "Export summaries")
    summary_exports = export_summary_cmd(project_root)

    echo_stage(6, 6, "Export QA")
    qa_exports = export_qa_cmd(project_root)

    return RunResult(
        ingest=ingest_result,
        parse=parse_result,
        summarized=summarized,
        qa=qa_completed,
        summary_exports=summary_exports,
        qa_exports=qa_exports,
    )
