from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from paperlab.config import load_settings, normalize_lang, read_prompt_file, validate_prompt_path
from paperlab.llm.client import call_llm, extract_json_object
from paperlab.llm.task_common import append_language_directive, infer_prompt_version, write_llm_log
from paperlab.storage.db import db_connection
from paperlab.storage.status import compute_summary_input_hash
from paperlab.storage.task_runs import is_task_completed, record_task_run

REQUIRED_SUMMARY_FIELDS = (
    "problem",
    "main_contributions",
    "core_innovations",
    "method_summary",
    "experiment_summary",
    "limitations",
    "key_takeaways",
    "relation_to_user_research",
    "evidence",
)

REQUIRED_BIOMED_SUMMARY_FIELDS = (
    "study_question",
    "study_design",
    "participants",
    "intervention",
    "comparator",
    "primary_outcome",
    "main_findings",
    "limitations_bias",
    "clinical_relevance",
    "evidence_anchors",
)


def summarize_paper(project_root: Path | str, paper_id: int) -> dict:
    root = Path(project_root).expanduser().resolve()
    settings = load_settings(root)

    db_path = (root / settings.database.path).resolve()
    parsed_path = root / settings.paths.parsed_dir / f"{paper_id}.json"

    if not parsed_path.exists():
        raise FileNotFoundError(f"Parsed paper not found: {parsed_path}")

    paper = json.loads(parsed_path.read_text(encoding="utf-8"))

    from paperlab.parsing.classifier import classify_paper
    paper_type = classify_paper(paper)

    if paper_type == "biomedical":
        try:
            system_prompt_path = validate_prompt_path(root, "summary_biomed_v1.txt")
        except FileNotFoundError:
            system_prompt_path = validate_prompt_path(root, settings.prompts.summary_system)
            user_prompt_path = validate_prompt_path(root, settings.prompts.summary_user)
        else:
            user_prompt_path = validate_prompt_path(root, "summary_biomed_user_v1.txt")
    else:
        system_prompt_path = validate_prompt_path(root, settings.prompts.summary_system)
        user_prompt_path = validate_prompt_path(root, settings.prompts.summary_user)

    system_prompt = read_prompt_file(root, system_prompt_path)
    system_prompt = _apply_research_context(system_prompt, settings.llm.research_context)
    system_prompt = append_language_directive(system_prompt, settings.llm.lang)

    user_template = read_prompt_file(root, user_prompt_path)
    sections_text = "\n\n".join(
        f"## {s['name']}\n{s['text']}" for s in paper.get("sections", [])
    )
    user_prompt = user_template.replace("{paper_title}", paper.get("title", ""))
    user_prompt = user_prompt.replace("{paper_abstract}", paper.get("abstract", ""))
    user_prompt = user_prompt.replace("{paper_sections}", sections_text)

    version = infer_prompt_version(system_prompt_path, user_prompt_path)

    input_hash = compute_summary_input_hash(
        parsed_path, system_prompt, user_prompt, settings.llm.summary_model, settings.llm.lang,
    )
    if _can_reuse_existing_summary(db_path, paper_id, input_hash):
        return _load_existing_summary(db_path, paper_id)

    started_at = datetime.now(timezone.utc).isoformat()

    raw = ""
    log_path = None
    try:
        raw = call_llm(
            api_key=settings.secrets.openai_api_key,
            base_url=settings.llm.base_url,
            model=settings.llm.summary_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_retries=settings.llm.max_retries,
        )

        log_path = write_llm_log(root, "summary", paper_id, started_at, raw)
        summary = extract_json_object(raw)
        _validate_summary(summary)

        summary_json = json.dumps(summary, ensure_ascii=False)
        summary_md = _build_summary_md(paper.get("title", ""), summary, lang=settings.llm.lang)
        evidence_json = json.dumps(summary.get("evidence", []), ensure_ascii=False)

        ended_at = datetime.now(timezone.utc).isoformat()
        now = ended_at
        with db_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO summaries (paper_id, version, lang, model_name, summary_json, summary_md, evidence_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (paper_id, version, settings.llm.lang, settings.llm.summary_model, summary_json, summary_md, evidence_json, now),
            )
            conn.execute(
                "UPDATE papers SET summary_status = 'done', updated_at = ? WHERE id = ?",
                (now, paper_id),
            )
            conn.commit()

        record_task_run(
            db_path, "summary", "paper", str(paper_id), settings.llm.summary_model, "done",
            input_hash, started_at, ended_at, log_path,
        )

        return summary
    except Exception:
        ended_at = datetime.now(timezone.utc).isoformat()
        with db_connection(db_path) as conn:
            conn.execute(
                "UPDATE papers SET summary_status = 'failed', updated_at = ? WHERE id = ?",
                (ended_at, paper_id),
            )
            conn.commit()
        record_task_run(
            db_path, "summary", "paper", str(paper_id), settings.llm.summary_model, "failed",
            input_hash, started_at, ended_at, log_path,
        )
        raise


def _load_existing_summary(db_path: Path, paper_id: int) -> dict:
    with db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT summary_json FROM summaries WHERE paper_id = ? ORDER BY id DESC LIMIT 1",
            (paper_id,),
        ).fetchone()
    if row is None:
        raise FileNotFoundError(f"No existing summary for paper {paper_id}")
    return json.loads(row[0])


def _can_reuse_existing_summary(db_path: Path, paper_id: int, input_hash: str) -> bool:
    with db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT summary_status FROM papers WHERE id = ?",
            (paper_id,),
        ).fetchone()

    if row is None:
        return False
    if row[0] in {"stale", "failed"}:
        return False
    return is_task_completed(db_path, "summary", str(paper_id), input_hash)


def select_papers_for_summary(db_path: Path | str) -> list[int]:
    db = Path(db_path).expanduser().resolve()
    with db_connection(db) as conn:
        rows = conn.execute(
            """
            SELECT id FROM papers
            WHERE summary_status IN ('pending', 'stale', 'failed')
              AND parse_status = 'done'
              AND EXISTS (SELECT 1 FROM paper_files pf WHERE pf.paper_id = papers.id)
            ORDER BY id
            """
        ).fetchall()
    return [row[0] for row in rows]


def _validate_summary(data: dict) -> None:
    if any(f in data for f in REQUIRED_BIOMED_SUMMARY_FIELDS):
        required = REQUIRED_BIOMED_SUMMARY_FIELDS
    else:
        required = REQUIRED_SUMMARY_FIELDS
    missing = [f for f in required if f not in data]
    if missing:
        raise ValueError(f"Summary missing required fields: {', '.join(missing)}")


SUMMARY_HEADINGS: dict[str, dict[str, str]] = {
    "zh": {
        "problem": "核心问题",
        "main_contributions": "主要贡献",
        "core_innovations": "核心创新",
        "method_summary": "方法概述",
        "experiment_summary": "实验概述",
        "limitations": "局限性",
        "key_takeaways": "关键结论",
        "relation_to_user_research": "与研究方向的关系",
        "evidence": "证据",
        "study_question": "研究问题",
        "study_design": "研究设计",
        "participants": "受试者",
        "intervention": "干预措施",
        "comparator": "对照",
        "primary_outcome": "主要终点",
        "main_findings": "主要发现",
        "limitations_bias": "局限与偏倚",
        "clinical_relevance": "临床意义",
        "evidence_anchors": "证据锚点",
    },
    "en": {
        "problem": "Core Problem",
        "main_contributions": "Main Contributions",
        "core_innovations": "Core Innovations",
        "method_summary": "Method Summary",
        "experiment_summary": "Experiment Summary",
        "limitations": "Limitations",
        "key_takeaways": "Key Takeaways",
        "relation_to_user_research": "Relation to Research Context",
        "evidence": "Evidence",
        "study_question": "Study Question",
        "study_design": "Study Design",
        "participants": "Participants",
        "intervention": "Intervention",
        "comparator": "Comparator",
        "primary_outcome": "Primary Outcome",
        "main_findings": "Main Findings",
        "limitations_bias": "Limitations and Bias",
        "clinical_relevance": "Clinical Relevance",
        "evidence_anchors": "Evidence Anchors",
    },
}


def _apply_research_context(system_prompt: str, research_context: str) -> str:
    cleaned = research_context.strip()
    if cleaned:
        return system_prompt.replace("{research_context}", cleaned)
    if "{research_context}" not in system_prompt:
        return system_prompt
    lines = [line for line in system_prompt.splitlines() if "{research_context}" not in line]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _build_summary_md(title: str, summary: dict, lang: str = "zh") -> str:
    headings = SUMMARY_HEADINGS[normalize_lang(lang)]

    if any(field in summary for field in REQUIRED_BIOMED_SUMMARY_FIELDS):
        lines = [f"# {title}", ""]
        for key in (
            "study_question",
            "study_design",
            "participants",
            "intervention",
            "comparator",
            "primary_outcome",
            "main_findings",
            "limitations_bias",
            "clinical_relevance",
        ):
            lines.append(f"## {headings[key]}")
            lines.append(str(summary.get(key, "")))
            lines.append("")

        anchors = summary.get("evidence_anchors", [])
        if anchors:
            lines.append(f"## {headings['evidence_anchors']}")
            for anchor in anchors:
                lines.append(f"- **{anchor.get('claim', '')}**: {anchor.get('quote', '')}")
            lines.append("")

        return "\n".join(lines)

    lines = [f"# {title}", ""]

    lines.append(f"## {headings['problem']}")
    lines.append(summary.get("problem", ""))
    lines.append("")

    for key in ("main_contributions", "core_innovations"):
        lines.append(f"## {headings[key]}")
        for item in summary.get(key, []):
            lines.append(f"- {item}")
        lines.append("")

    lines.append(f"## {headings['method_summary']}")
    lines.append(summary.get("method_summary", ""))
    lines.append("")

    lines.append(f"## {headings['experiment_summary']}")
    lines.append(summary.get("experiment_summary", ""))
    lines.append("")

    for key in ("limitations", "key_takeaways"):
        lines.append(f"## {headings[key]}")
        for item in summary.get(key, []):
            lines.append(f"- {item}")
        lines.append("")

    lines.append(f"## {headings['relation_to_user_research']}")
    relation = summary.get("relation_to_user_research", "")
    if isinstance(relation, dict):
        relation_summary = relation.get("summary", "")
        if relation_summary:
            lines.append(str(relation_summary))
        applications = relation.get("applications", [])
        for item in applications:
            lines.append(f"- {item}")
    else:
        lines.append(str(relation))
    lines.append("")

    evidence = summary.get("evidence", [])
    if evidence:
        lines.append(f"## {headings['evidence']}")
        for e in evidence:
            lines.append(f"- **{e.get('claim', '')}**: {e.get('quote', '')}")
        lines.append("")

    return "\n".join(lines)
