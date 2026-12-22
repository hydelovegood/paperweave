from __future__ import annotations

from pathlib import Path

from paperlab.config.settings import normalize_lang
from paperlab.storage.db import db_connection

QA_TYPE_LABELS_BY_LANG: dict[str, dict[str, str]] = {
    "zh": {
        "reviewer": "审稿人视角",
        "interview": "面试深入",
        "author_defense": "作者答辩",
        "methodological": "方法学审查",
        "clinical": "临床适用性",
    },
    "en": {
        "reviewer": "Reviewer Perspective",
        "interview": "Interview Deep Dive",
        "author_defense": "Author Defense",
        "methodological": "Methodological Review",
        "clinical": "Clinical Applicability",
    },
}

QA_TYPE_LABELS = QA_TYPE_LABELS_BY_LANG["zh"]

QA_EXPORT_STRINGS: dict[str, dict[str, str]] = {
    "zh": {
        "paper_fallback": "论文 {paper_id}",
        "depth_label": "深度",
        "mode_explicit": "显式",
        "mode_inferred": "推理",
        "question_prefix": "问题：",
    },
    "en": {
        "paper_fallback": "Paper {paper_id}",
        "depth_label": "Depth",
        "mode_explicit": "Explicit",
        "mode_inferred": "Inferred",
        "question_prefix": "Q: ",
    },
}


def export_qa(db_path: Path | str, output_path: Path | str, lang: str = "zh") -> int:
    normalized_lang = normalize_lang(lang)
    type_labels = QA_TYPE_LABELS_BY_LANG[normalized_lang]
    strings = QA_EXPORT_STRINGS[normalized_lang]

    db = Path(db_path).expanduser().resolve()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    with db_connection(db) as conn:
        papers = conn.execute(
            """
            SELECT id, canonical_title
            FROM papers
            WHERE qa_status = 'done'
            ORDER BY id
            """
        ).fetchall()

        if not papers:
            out.write_text("", encoding="utf-8")
            return 0

        parts: list[str] = []
        paper_count = 0

        for paper_id, title in papers:
            items = conn.execute(
                """
                SELECT qa_type, question, answer_text, category, depth_level, answer_mode
                FROM qa_items
                WHERE paper_id = ?
                ORDER BY id
                """,
                (paper_id,),
            ).fetchall()

            if not items:
                continue

            paper_count += 1
            fallback_title = strings["paper_fallback"].format(paper_id=paper_id)
            parts.append(f"# {title or fallback_title}")
            parts.append("")

            current_type = ""
            for qa_type, question, answer, category, depth, mode in items:
                if qa_type != current_type:
                    current_type = qa_type
                    label = type_labels.get(qa_type, qa_type)
                    parts.append(f"## {label}")
                    parts.append("")

                meta = []
                if category:
                    meta.append(category)
                if depth is not None:
                    meta.append(f"{strings['depth_label']}: {depth}")
                if mode:
                    mode_label = (
                        strings["mode_explicit"] if mode == "explicit" else strings["mode_inferred"]
                    )
                    meta.append(mode_label)
                meta_str = f" [{', '.join(meta)}]" if meta else ""

                parts.append(f"### {strings['question_prefix']}{question}{meta_str}")
                parts.append("")
                parts.append(answer)
                parts.append("")

            parts.append("---")
            parts.append("")

    out.write_text("\n".join(parts), encoding="utf-8")
    return paper_count
