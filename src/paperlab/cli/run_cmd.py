from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from paperlab.cli.export_cmd import export_qa_cmd, export_summary_cmd
from paperlab.cli.ingest_cmd import ingest_path
from paperlab.cli.parse_cmd import ParseResult, parse_path
from paperlab.cli.qa_cmd import _try_qa, prepare_qa_targets, qa_path
from paperlab.cli.summarize_cmd import _try_summarize, prepare_summary_targets, summarize_path
from paperlab.config import load_settings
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
    ingest_result = ingest_path(project_root, target, recursive=recursive)
    parse_result = parse_path(
        project_root,
        changed=not all_,
        all_=all_,
        force=force,
        fail_fast=fail_fast,
        concurrency=concurrency,
        force_pubmed_arxiv=force_pubmed_arxiv,
    )
    if concurrency > 1:
        summarized, qa_completed = _run_summary_and_qa_concurrent(
            project_root,
            changed=not all_,
            all_=all_,
            force=force,
            fail_fast=fail_fast,
            concurrency=concurrency,
        )
    else:
        summarized = summarize_path(
            project_root,
            changed=not all_,
            all_=all_,
            force=force,
            fail_fast=fail_fast,
            concurrency=concurrency,
        )
        qa_completed = qa_path(
            project_root,
            changed=not all_,
            all_=all_,
            force=force,
            fail_fast=fail_fast,
            concurrency=concurrency,
        )
    summary_exports = export_summary_cmd(project_root)
    qa_exports = export_qa_cmd(project_root)

    return RunResult(
        ingest=ingest_result,
        parse=parse_result,
        summarized=summarized,
        qa=qa_completed,
        summary_exports=summary_exports,
        qa_exports=qa_exports,
    )


def _run_summary_and_qa_concurrent(
    project_root: Path | str,
    *,
    changed: bool,
    all_: bool,
    force: bool,
    fail_fast: bool,
    concurrency: int,
) -> tuple[list[int], list[int]]:
    root = Path(project_root).expanduser().resolve()
    settings = load_settings(root)
    db_path = (root / settings.database.path).resolve()

    summary_ids = prepare_summary_targets(
        db_path,
        changed=changed,
        all_=all_,
        force=force,
    )
    qa_ids = prepare_qa_targets(
        db_path,
        changed=changed,
        all_=all_,
        force=force,
    )
    if not summary_ids and not qa_ids:
        return [], []

    pool = ThreadPoolExecutor(max_workers=concurrency)
    cancel_pending = False
    summarized_indices: set[int] = set()
    qa_indices: set[int] = set()
    try:
        future_to_task: dict[Future[int | None], tuple[str, int]] = {}
        for idx, pid in enumerate(summary_ids):
            future_to_task[pool.submit(_try_summarize, root, pid, fail_fast)] = ("summary", idx)
        for idx, pid in enumerate(qa_ids):
            future_to_task[pool.submit(_try_qa, root, pid, fail_fast)] = ("qa", idx)

        for future in as_completed(future_to_task):
            kind, idx = future_to_task[future]
            done = future.result()
            if done is not None:
                if kind == "summary":
                    summarized_indices.add(idx)
                else:
                    qa_indices.add(idx)
    except BaseException:
        cancel_pending = True
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=cancel_pending)

    summarized = [pid for idx, pid in enumerate(summary_ids) if idx in summarized_indices]
    qa_completed = [pid for idx, pid in enumerate(qa_ids) if idx in qa_indices]
    return summarized, qa_completed
