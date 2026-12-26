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

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stdout,
)


class PaperWeaveCommand(click.Command):
    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        try:
            return super().parse_args(ctx, args)
        except click.UsageError as exc:
            if "Got unexpected extra argument" in exc.message:
                raise click.UsageError(
                    f"{exc.message}. Pass the project directory with --project-root <path> (default: '.').",
                    ctx=exc.ctx,
                ) from exc
            raise


class PaperWeaveGroup(click.Group):
    command_class = PaperWeaveCommand
    group_class = type


def _resolve_project_root(ctx: click.Context, _param: click.Parameter, value: str | None) -> str:
    if value is not None:
        return value
    parent_root = ctx.obj.get("project_root") if isinstance(ctx.obj, dict) else None
    return parent_root if parent_root is not None else "."


def _project_root_option(func):
    return click.option(
        "--project-root",
        default=None,
        show_default=".",
        type=click.Path(path_type=str),
        callback=_resolve_project_root,
        help="Project root directory",
    )(func)


def _parse_paper_ids(
    _ctx: click.Context,
    _param: click.Parameter,
    value: tuple[str, ...],
) -> list[int] | None:
    if not value:
        return None
    ids: list[int] = []
    for raw_item in value:
        parts = raw_item.split(",")
        for part in parts:
            token = part.strip()
            if not token:
                raise click.BadParameter(
                    f"Empty paper ID in {raw_item!r}. Expected positive integers, "
                    "e.g. --paper-ids 1,2,3 or --paper-ids 1 --paper-ids 2."
                )
            try:
                parsed = int(token)
            except ValueError as exc:
                raise click.BadParameter(
                    f"Invalid paper ID {token!r}. Expected positive integers, "
                    "e.g. --paper-ids 1,2,3 or --paper-ids 1 --paper-ids 2."
                ) from exc
            if parsed <= 0:
                raise click.BadParameter(
                    f"Invalid paper ID {token!r}. Paper IDs must be positive integers, "
                    "e.g. --paper-ids 1,2,3 or --paper-ids 1 --paper-ids 2."
                )
            ids.append(parsed)
    return list(dict.fromkeys(ids))


def _paper_ids_option(func):
    return click.option(
        "--paper-ids",
        multiple=True,
        type=str,
        callback=_parse_paper_ids,
        help="Specific paper IDs (comma-separated, e.g. 1,2,3, or repeatable)",
    )(func)


@click.group(cls=PaperWeaveGroup)
@click.option(
    "--project-root",
    default=None,
    show_default=".",
    type=click.Path(path_type=str),
    help="Project root directory",
)
@click.pass_context
def cli(ctx: click.Context, project_root: str | None):
    """PaperWeave (溯源文库): local-first paper library CLI"""
    ctx.ensure_object(dict)
    if project_root is not None:
        ctx.obj["project_root"] = project_root


@cli.command()
@_project_root_option
def init(project_root):
    """Initialize project"""
    init_cmd.init_project(project_root)
    log.info("Project initialized at %s", project_root)


@cli.command()
@click.argument("target")
@_project_root_option
@click.option("--recursive", is_flag=True, help="Recursively scan folders")
def ingest(target, project_root, recursive):
    """Ingest PDFs"""
    result = ingest_cmd.ingest_path(project_root, target, recursive=recursive)
    log.info("Ingest complete")
    log.info("- discovered: %s", result.discovered)
    log.info("- registered: %s", result.registered)
    log.info("- updated: %s", result.updated)
    log.info("- skipped_duplicates: %s", result.skipped_duplicates)


@cli.command()
@_project_root_option
@_paper_ids_option
@click.option("--changed", is_flag=True, hidden=True, help="[Deprecated] Incremental mode is already the default")
@click.option("--all", "all_", is_flag=True, help="All registered papers")
@click.option("--force", is_flag=True, help="Force rerun for the selected scope")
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
    del changed
    result = parse_cmd.parse_path(
        project_root,
        paper_ids=paper_ids,
        changed=not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
        force_pubmed_arxiv=pubmed_arxiv,
    )
    log.info("Parse complete")
    log.info("- parsed: %s", len(result.completed))
    log.info("- failed: %s", len(result.failed))


@cli.command()
@click.argument("target")
@_project_root_option
@click.option("--recursive", is_flag=True, help="Recursively scan folders")
@click.option("--all", "all_", is_flag=True, help="Process all registered papers")
@click.option(
    "--force",
    is_flag=True,
    help="Force rerun selected scope (changed papers by default; combine with --all for all papers)",
)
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
def run(target, project_root, recursive, all_, force, fail_fast, concurrency, pubmed_arxiv):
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
    log.info("Run complete")
    log.info("- discovered: %s", result.ingest.discovered)
    log.info("- registered: %s", result.ingest.registered)
    log.info("- updated: %s", result.ingest.updated)
    log.info("- parsed: %s", len(result.parse.completed))
    log.info("- parse_failed: %s", len(result.parse.failed))
    log.info("- summarized: %s", len(result.summarized))
    log.info("- qa: %s", len(result.qa))
    log.info("- summary_exports: %s", result.summary_exports)
    log.info("- qa_exports: %s", result.qa_exports)


@cli.command()
@_project_root_option
@_paper_ids_option
@click.option("--changed", is_flag=True, hidden=True, help="[Deprecated] Incremental mode is already the default")
@click.option("--all", "all_", is_flag=True, help="All parsed papers")
@click.option("--force", is_flag=True, help="Force rerun for the selected scope")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
@click.option("--concurrency", type=int, default=1, show_default=True, help="Parallel LLM calls")
def summarize(project_root, paper_ids, changed, all_, force, fail_fast, concurrency):
    """Generate structured summaries"""
    del changed
    completed = summarize_cmd.summarize_path(
        project_root,
        paper_ids=paper_ids,
        changed=not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
    )
    log.info("Summary complete: %d paper(s) processed", len(completed))


@cli.command()
@_project_root_option
@_paper_ids_option
@click.option("--changed", is_flag=True, hidden=True, help="[Deprecated] Incremental mode is already the default")
@click.option("--all", "all_", is_flag=True, help="All parsed papers")
@click.option("--force", is_flag=True, help="Force rerun for the selected scope")
@click.option("--fail-fast", is_flag=True, help="Stop on first failed paper")
@click.option("--concurrency", type=int, default=1, show_default=True, help="Parallel LLM calls")
def qa(project_root, paper_ids, changed, all_, force, fail_fast, concurrency):
    """Generate deep Q&A"""
    del changed
    completed = qa_cmd.qa_path(
        project_root,
        paper_ids=paper_ids,
        changed=not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
    )
    log.info("QA complete: %d paper(s) processed", len(completed))


@cli.group()
def citations():
    """Citation tracking"""


@citations.command("forward")
@_project_root_option
@_paper_ids_option
@click.option("--year-start", type=int)
@click.option("--year-end", type=int)
@click.option("--max-results", type=int)
def citations_forward(project_root, paper_ids, year_start, year_end, max_results):
    """Track forward citations"""
    citing = citations_cmd.citations_forward_cmd(
        project_root,
        paper_ids=paper_ids,
        year_start=year_start,
        year_end=year_end,
        max_results=max_results,
    )
    log.info("Citation tracking complete: %d citing paper(s) found", len(citing))


@cli.group("export")
def export_group():
    """Export to Markdown"""


@export_group.command("summary")
@_project_root_option
def export_summary(project_root):
    """Export summaries"""
    export_cmd.export_summary_cmd(project_root)


@export_group.command("qa")
@_project_root_option
def export_qa(project_root):
    """Export Q&A"""
    export_cmd.export_qa_cmd(project_root)


@cli.command()
@_project_root_option
@click.option("--check-llm", is_flag=True, help="Run a live minimal LLM connectivity check")
def doctor(project_root, check_llm):
    """Validate project and environment health"""
    report = doctor_cmd.run_doctor(project_root, check_llm=check_llm)
    for key, value in report.items():
        log.info("%s: %s", key, value)


def main():
    cli()
