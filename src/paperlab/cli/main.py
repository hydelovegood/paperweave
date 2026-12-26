from __future__ import annotations

import logging
import sys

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

log = logging.getLogger(__name__)

_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "httpx2",
    "httpcore2",
    "openai",
    "urllib3",
)


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        stream=sys.stderr,
        force=True,
    )
    third_party_level = logging.DEBUG if verbose else logging.WARNING
    for logger_name in _NOISY_LOGGERS:
        logging.getLogger(logger_name).setLevel(third_party_level)


def _parse_paper_ids(
    ctx: click.Context,
    param: click.Parameter,
    value: tuple[str, ...] | None,
) -> tuple[int, ...]:
    if not value:
        return ()
    parsed: list[int] = []
    for raw in value:
        for item in raw.split(","):
            token = item.strip()
            if not token:
                raise click.BadParameter(
                    f"Invalid paper ID in {raw!r}; expected comma-separated integers (e.g. 1,2,3).",
                    ctx=ctx,
                    param=param,
                )
            try:
                parsed.append(int(token))
            except ValueError as exc:
                raise click.BadParameter(
                    f"{token!r} is not a valid integer.",
                    ctx=ctx,
                    param=param,
                ) from exc
    return tuple(parsed)


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose debug logging on stderr")
def cli(verbose):
    """PaperWeave (溯源文库): local-first paper library CLI"""
    configure_logging(verbose=verbose)


@cli.command()
@click.argument("root")
def init(root):
    """Initialize project"""
    init_cmd.init_project(root)
    click.echo(f"Project initialized at {root}")


@cli.command()
@click.argument("project_root")
@click.argument("target")
@click.option("--recursive", is_flag=True, help="Recursively scan folders")
def ingest(project_root, target, recursive):
    """Ingest PDFs"""
    result = ingest_cmd.ingest_path(project_root, target, recursive=recursive)
    click.echo("Ingest complete")
    click.echo(f"- discovered: {result.discovered}")
    click.echo(f"- registered: {result.registered}")
    click.echo(f"- updated: {result.updated}")
    click.echo(f"- skipped_duplicates: {result.skipped_duplicates}")


@cli.command()
@click.argument("project_root")
@click.option(
    "--paper-ids",
    multiple=True,
    callback=_parse_paper_ids,
    help="Specific paper IDs (comma-separated or repeatable, e.g. 1,2,3)",
)
@click.option("--changed", is_flag=True, help="Only changed or stale papers (default)")
@click.option("--all", "all_", is_flag=True, help="All registered papers")
@click.option("--force", is_flag=True, help="Force rerun for specified paper IDs")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
@click.option(
    "--concurrency",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Parallel workers for paper parsing",
)
@click.option(
    "--pubmed-arxiv",
    is_flag=True,
    help="Run PubMed pre-enrichment even for non-biomedical arXiv preprints",
)
def parse(project_root, paper_ids, changed, all_, force, fail_fast, concurrency, pubmed_arxiv):
    """Parse registered PDFs"""
    ids = list(paper_ids) if paper_ids else None
    result = parse_cmd.parse_path(
        project_root,
        paper_ids=ids,
        changed=changed or not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
        force_pubmed_arxiv=pubmed_arxiv,
    )
    click.echo("Parse complete")
    click.echo(f"- parsed: {len(result.completed)}")
    click.echo(f"- failed: {len(result.failed)}")


@cli.command()
@click.argument("project_root")
@click.argument("target")
@click.option("--recursive", is_flag=True, help="Recursively scan folders")
@click.option("--all", "all_", is_flag=True, help="Process all registered papers")
@click.option("--force", is_flag=True, help="Force rerun stages within selected scope (combine with --all for all papers)")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
@click.option(
    "--concurrency",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Parallel workers for parse, summary, and QA stages",
)
@click.option(
    "--pubmed-arxiv",
    is_flag=True,
    help="Run PubMed pre-enrichment even for non-biomedical arXiv preprints",
)
def run(project_root, target, recursive, all_, force, fail_fast, concurrency, pubmed_arxiv):
    """Run ingest, parse, summary, QA, and exports"""
    result = run_cmd.run_path(
        project_root,
        target,
        recursive=recursive,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
        force_pubmed_arxiv=pubmed_arxiv,
    )
    click.echo("Run complete")
    click.echo(f"- discovered: {result.ingest.discovered}")
    click.echo(f"- registered: {result.ingest.registered}")
    click.echo(f"- updated: {result.ingest.updated}")
    click.echo(f"- parsed: {len(result.parse.completed)}")
    click.echo(f"- parse_failed: {len(result.parse.failed)}")
    click.echo(f"- summarized: {len(result.summarized)}")
    click.echo(f"- qa: {len(result.qa)}")
    click.echo(f"- summary_exports: {result.summary_exports}")
    click.echo(f"- qa_exports: {result.qa_exports}")


@cli.command()
@click.argument("project_root")
@click.option(
    "--paper-ids",
    multiple=True,
    callback=_parse_paper_ids,
    help="Specific paper IDs (comma-separated or repeatable, e.g. 1,2,3)",
)
@click.option("--changed", is_flag=True, help="Only changed or stale papers (default)")
@click.option("--all", "all_", is_flag=True, help="All parsed papers")
@click.option("--force", is_flag=True, help="Force rerun for specified paper IDs")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
@click.option("--concurrency", type=int, default=1, show_default=True, help="Parallel LLM calls")
def summarize(project_root, paper_ids, changed, all_, force, fail_fast, concurrency):
    """Generate structured summaries"""
    ids = list(paper_ids) if paper_ids else None
    completed = summarize_cmd.summarize_path(
        project_root,
        paper_ids=ids,
        changed=changed or not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
    )
    click.echo(f"Summary complete: {len(completed)} paper(s) processed")


@cli.command()
@click.argument("project_root")
@click.option(
    "--paper-ids",
    multiple=True,
    callback=_parse_paper_ids,
    help="Specific paper IDs (comma-separated or repeatable, e.g. 1,2,3)",
)
@click.option("--changed", is_flag=True, help="Only changed or stale papers (default)")
@click.option("--all", "all_", is_flag=True, help="All parsed papers")
@click.option("--force", is_flag=True, help="Force rerun for specified paper IDs")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
@click.option("--concurrency", type=int, default=1, show_default=True, help="Parallel LLM calls")
def qa(project_root, paper_ids, changed, all_, force, fail_fast, concurrency):
    """Generate deep Q&A"""
    ids = list(paper_ids) if paper_ids else None
    completed = qa_cmd.qa_path(
        project_root,
        paper_ids=ids,
        changed=changed or not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
    )
    click.echo(f"QA complete: {len(completed)} paper(s) processed")


@cli.group()
def citations():
    """Citation tracking"""


@citations.command("forward")
@click.argument("project_root")
@click.option(
    "--paper-ids",
    multiple=True,
    callback=_parse_paper_ids,
    help="Specific paper IDs (comma-separated or repeatable, e.g. 1,2,3)",
)
@click.option("--year-start", type=int)
@click.option("--year-end", type=int)
@click.option("--max-results", type=int)
def citations_forward(project_root, paper_ids, year_start, year_end, max_results):
    """Track forward citations"""
    ids = list(paper_ids) if paper_ids else None
    citing = citations_cmd.citations_forward_cmd(
        project_root,
        paper_ids=ids,
        year_start=year_start,
        year_end=year_end,
        max_results=max_results,
    )
    click.echo(f"Citation tracking complete: {len(citing)} citing paper(s) found")


@cli.group("export")
def export_group():
    """Export to Markdown"""


@export_group.command("summary")
@click.argument("project_root")
def export_summary(project_root):
    """Export summaries"""
    count = export_cmd.export_summary_cmd(project_root)
    click.echo(f"Export complete: {count} summary(ies) exported")


@export_group.command("qa")
@click.argument("project_root")
def export_qa(project_root):
    """Export Q&A"""
    count = export_cmd.export_qa_cmd(project_root)
    click.echo(f"Export complete: {count} paper(s) QA exported")


@cli.command()
@click.argument("project_root")
@click.option("--check-llm", is_flag=True, help="Run a live minimal LLM connectivity check")
def doctor(project_root, check_llm):
    """Validate project and environment health"""
    report = doctor_cmd.run_doctor(project_root, check_llm=check_llm)
    for line in doctor_cmd.format_doctor_report(report, project_root):
        click.echo(line)


def main():
    cli()
