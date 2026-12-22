from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import click

from paperlab.cli import (
    citations_cmd,
    doctor_cmd,
    export_cmd,
    ingest_cmd,
    init_cmd,
    parse_cmd,
    qa_cmd,
    run_cmd,
    summarize_cmd,
)
from paperlab.config import ProjectConfigError
from paperlab.storage.db import DatabaseNotInitializedError

log = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stdout,
)


@contextmanager
def _cli_project_guard(project_root: str) -> Iterator[None]:
    try:
        yield
    except (ProjectConfigError, DatabaseNotInitializedError) as exc:
        raise click.ClickException(
            f"{exc}\nHint: Run `paperweave init {project_root}` first."
        ) from exc


@click.group()
def cli():
    """PaperWeave (溯源文库): local-first paper library CLI"""


@cli.command()
@click.argument("root")
def init(root):
    """Initialize project"""
    init_cmd.init_project(root)
    log.info("Project initialized at %s", root)


@cli.command()
@click.argument("project_root")
@click.argument("target")
@click.option("--recursive", is_flag=True, help="Recursively scan folders")
def ingest(project_root, target, recursive):
    """Ingest PDFs"""
    with _cli_project_guard(project_root):
        result = ingest_cmd.ingest_path(project_root, target, recursive=recursive)
    log.info("Ingest complete")
    log.info("- discovered: %s", result.discovered)
    log.info("- registered: %s", result.registered)
    log.info("- updated: %s", result.updated)
    log.info("- skipped_duplicates: %s", result.skipped_duplicates)


@cli.command()
@click.argument("project_root")
@click.option("--paper-ids", multiple=True, type=int, help="Specific paper IDs")
@click.option("--changed", is_flag=True, help="Only changed or stale papers")
@click.option("--all", "all_", is_flag=True, help="All registered papers")
@click.option("--force", is_flag=True, help="Force rerun for specified paper IDs")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
def parse(project_root, paper_ids, changed, all_, force, fail_fast):
    """Parse registered PDFs"""
    ids = list(paper_ids) if paper_ids else None
    with _cli_project_guard(project_root):
        result = parse_cmd.parse_path(
            project_root,
            paper_ids=ids,
            changed=changed or not all_,
            all_=all_,
            force=force,
            fail_fast=fail_fast,
        )
    log.info("Parse complete")
    log.info("- parsed: %s", len(result.completed))
    log.info("- failed: %s", len(result.failed))
    if result.failed:
        raise click.ClickException(f"Parse failed for {len(result.failed)} paper(s).")


@cli.command()
@click.argument("project_root")
@click.argument("target")
@click.option("--recursive", is_flag=True, help="Recursively scan folders")
@click.option("--all", "all_", is_flag=True, help="Process all registered papers")
@click.option("--force", is_flag=True, help="Force rerun changed stages")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
@click.option("--concurrency", type=int, default=1, show_default=True, help="Parallel LLM calls for summary/QA")
def run(project_root, target, recursive, all_, force, fail_fast, concurrency):
    """Run ingest, parse, summary, QA, and exports"""
    with _cli_project_guard(project_root):
        result = run_cmd.run_path(
            project_root,
            target,
            recursive=recursive,
            all_=all_,
            force=force,
            fail_fast=fail_fast,
            concurrency=concurrency,
        )
    log.info("Run complete")
    log.info("- discovered: %s", result.ingest.discovered)
    log.info("- registered: %s", result.ingest.registered)
    log.info("- updated: %s", result.ingest.updated)
    log.info("- parsed: %s", len(result.parse.completed))
    log.info("- parse_failed: %s", len(result.parse.failed))
    log.info("- summarized: %s", len(result.summarized.completed))
    log.info("- summary_failed: %s", len(result.summarized.failed))
    log.info("- qa: %s", len(result.qa.completed))
    log.info("- qa_failed: %s", len(result.qa.failed))
    log.info("- summary_exports: %s", result.summary_exports)
    log.info("- qa_exports: %s", result.qa_exports)
    if result.parse.failed or result.summarized.failed or result.qa.failed:
        raise click.ClickException(
            "Run completed with failures "
            f"(parse_failed={len(result.parse.failed)}, "
            f"summary_failed={len(result.summarized.failed)}, "
            f"qa_failed={len(result.qa.failed)})."
        )


@cli.command()
@click.argument("project_root")
@click.option("--paper-ids", multiple=True, type=int, help="Specific paper IDs")
@click.option("--changed", is_flag=True, help="Only changed or stale papers")
@click.option("--all", "all_", is_flag=True, help="All parsed papers")
@click.option("--force", is_flag=True, help="Force rerun for specified paper IDs")
@click.option("--concurrency", type=int, default=1, show_default=True, help="Parallel LLM calls")
def summarize(project_root, paper_ids, changed, all_, force, concurrency):
    """Generate structured summaries"""
    ids = list(paper_ids) if paper_ids else None
    with _cli_project_guard(project_root):
        result = summarize_cmd.summarize_path(
            project_root,
            paper_ids=ids,
            changed=changed or not all_,
            all_=all_,
            force=force,
            concurrency=concurrency,
        )
    log.info("Summary complete")
    log.info("- summarized: %s", len(result.completed))
    log.info("- summary_failed: %s", len(result.failed))
    if result.failed:
        raise click.ClickException(f"Summary failed for {len(result.failed)} paper(s).")


@cli.command()
@click.argument("project_root")
@click.option("--paper-ids", multiple=True, type=int, help="Specific paper IDs")
@click.option("--changed", is_flag=True, help="Only changed or stale papers")
@click.option("--all", "all_", is_flag=True, help="All parsed papers")
@click.option("--force", is_flag=True, help="Force rerun for specified paper IDs")
@click.option("--concurrency", type=int, default=1, show_default=True, help="Parallel LLM calls")
def qa(project_root, paper_ids, changed, all_, force, concurrency):
    """Generate deep Q&A"""
    ids = list(paper_ids) if paper_ids else None
    with _cli_project_guard(project_root):
        result = qa_cmd.qa_path(
            project_root,
            paper_ids=ids,
            changed=changed or not all_,
            all_=all_,
            force=force,
            concurrency=concurrency,
        )
    log.info("QA complete")
    log.info("- qa: %s", len(result.completed))
    log.info("- qa_failed: %s", len(result.failed))
    if result.failed:
        raise click.ClickException(f"QA failed for {len(result.failed)} paper(s).")


@cli.group()
def citations():
    """Citation tracking"""


@citations.command("forward")
@click.argument("project_root")
@click.option("--paper-ids", multiple=True, type=int, help="Specific paper IDs")
@click.option("--year-start", type=int)
@click.option("--year-end", type=int)
@click.option("--max-results", type=int)
def citations_forward(project_root, paper_ids, year_start, year_end, max_results):
    """Track forward citations"""
    ids = list(paper_ids) if paper_ids else None
    with _cli_project_guard(project_root):
        result = citations_cmd.citations_forward_cmd(
            project_root,
            paper_ids=ids,
            year_start=year_start,
            year_end=year_end,
            max_results=max_results,
        )
    log.info("Citation tracking complete")
    log.info("- tracked: %s", len(result.completed))
    log.info("- citations_failed: %s", len(result.failed))
    log.info("- citing_papers: %s", len(result.citing_ids))
    if result.failed:
        raise click.ClickException(f"Citation tracking failed for {len(result.failed)} paper(s).")


@cli.group("export")
def export_group():
    """Export to Markdown"""


@export_group.command("summary")
@click.argument("project_root")
def export_summary(project_root):
    """Export summaries"""
    with _cli_project_guard(project_root):
        export_cmd.export_summary_cmd(project_root)


@export_group.command("qa")
@click.argument("project_root")
def export_qa(project_root):
    """Export Q&A"""
    with _cli_project_guard(project_root):
        export_cmd.export_qa_cmd(project_root)


@cli.command()
@click.argument("project_root")
@click.option("--check-llm", is_flag=True, help="Run a live minimal LLM connectivity check")
def doctor(project_root, check_llm):
    """Validate project and environment health"""
    report = doctor_cmd.run_doctor(project_root, check_llm=check_llm)
    for key, value in report.items():
        log.info("%s: %s", key, value)
    if not doctor_cmd.is_doctor_healthy(report, check_llm=check_llm):
        raise click.ClickException("Doctor checks failed.")


def main():
    cli()
