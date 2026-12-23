from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from paperlab.export.common import (
    OmittedPaper,
    PaperExportMeta,
    load_papers_metadata,
    paper_anchor,
    parse_evidence,
    render_empty_state,
    render_evidence_blockquotes,
    render_metadata_block,
    render_omitted_footer,
    render_toc,
    resolve_relative_link,
    sort_papers,
    validate_sort_by,
)
from paperlab.storage.db import db_connection

QA_TYPE_LABELS = {
    "reviewer": "审稿人视角",
    "interview": "面试深入",
    "author_defense": "作者答辩",
    "methodological": "方法学审查",
    "clinical": "临床适用性",
}


def export_qa(
    db_path: Path | str,
    output_path: Path | str,
    *,
    paper_ids: Sequence[int] | None = None,
    sort_by: str = "id",
    companion_path: Path | str | None = None,
) -> int:
    order = validate_sort_by(sort_by)
    db = Path(db_path).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with db_connection(db) as conn:
        papers = load_papers_metadata(conn, paper_ids=paper_ids)
        scope_ids = [paper.paper_id for paper in papers]

        summary_paper_ids: set[int] = set()
        qa_items_by_paper: dict[int, list[tuple]] = {}
        if scope_ids:
            placeholders = ", ".join("?" for _ in scope_ids)
            summary_rows = conn.execute(
                f"SELECT DISTINCT paper_id FROM summaries WHERE paper_id IN ({placeholders})",
                scope_ids,
            ).fetchall()
            summary_paper_ids = {row[0] for row in summary_rows}

            done_ids = [paper.paper_id for paper in papers if paper.qa_status == "done"]
            if done_ids:
                done_placeholders = ", ".join("?" for _ in done_ids)
                item_rows = conn.execute(
                    f"""
                    SELECT
                        paper_id,
                        qa_type,
                        question,
                        answer_text,
                        category,
                        depth_level,
                        answer_mode,
                        evidence_json
                    FROM qa_items
                    WHERE paper_id IN ({done_placeholders})
                    ORDER BY paper_id, id
                    """,
                    done_ids,
                ).fetchall()
                for row in item_rows:
                    qa_items_by_paper.setdefault(row[0], []).append(row[1:])

    exported: list[PaperExportMeta] = []
    omitted: list[OmittedPaper] = []
    for paper in papers:
        if paper.qa_status == "done" and qa_items_by_paper.get(paper.paper_id):
            exported.append(paper)
        elif paper.qa_status != "skipped":
            status = (
                "done (no QA items)"
                if paper.qa_status == "done"
                else paper.qa_status
            )
            omitted.append(
                OmittedPaper(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    status=status,
                )
            )

    if not exported:
        content = render_empty_state(
            "Paper Q&A",
            export_kind="Q&A",
            recovery_command="paperlab qa",
            omitted=omitted,
        )
        out.write_text(content, encoding="utf-8")
        return 0

    exported = sort_papers(exported, sort_by=order)
    companion_rel = resolve_relative_link(out, companion_path, "summary.md")

    parts: list[str] = [
        render_toc("Paper Q&A", exported, omitted_count=len(omitted)),
    ]

    for paper in exported:
        items = qa_items_by_paper[paper.paper_id]
        has_companion = paper.summary_status == "done" and paper.paper_id in summary_paper_ids
        companion_link = (
            ("View Summary", f"{companion_rel}#{paper_anchor(paper.paper_id)}")
            if has_companion
            else None
        )

        parts.append(f'<a id="{paper_anchor(paper.paper_id)}"></a>')
        parts.append(f"# {paper.title}")
        parts.append("")
        parts.append(render_metadata_block(paper, companion_link=companion_link))
        parts.append("")

        current_type = ""
        for qa_type, question, answer, category, depth, mode, evidence_json in items:
            if qa_type != current_type:
                current_type = qa_type
                label = QA_TYPE_LABELS.get(qa_type, qa_type)
                parts.append(f"## {label}")
                parts.append("")

            meta = []
            if category:
                meta.append(category)
            if depth is not None:
                meta.append(f"深度: {depth}")
            if mode:
                mode_label = "显式" if mode == "explicit" else "推理"
                meta.append(mode_label)
            meta_str = f" [{', '.join(meta)}]" if meta else ""

            parts.append(f"### Q: {question}{meta_str}")
            parts.append("")
            parts.append(answer)
            parts.append("")

            quotes = parse_evidence(evidence_json)
            if quotes:
                parts.extend(render_evidence_blockquotes(quotes))

        parts.append("---")
        parts.append("")

    if omitted:
        parts.append(render_omitted_footer(omitted, recovery_command="paperlab qa"))

    out.write_text("\n".join(parts), encoding="utf-8")
    return len(exported)

