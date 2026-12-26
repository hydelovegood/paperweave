from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from paperlab.config import load_settings, read_prompt_file, validate_prompt_path
from paperlab.llm.client import call_llm, extract_json_object
from paperlab.llm.task_common import infer_prompt_version, write_llm_log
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
    system_prompt = system_prompt.replace("{research_context}", settings.llm.research_context)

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
        summary_md = _build_summary_md(paper.get("title", ""), summary)
        evidence_items = (
            summary.get("evidence_anchors", [])
            if _is_biomed_summary(summary)
            else summary.get("evidence", [])
        )
        evidence_json = json.dumps(evidence_items, ensure_ascii=False)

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


_STANDARD_STR_FIELDS = (
    "problem",
    "method_summary",
    "experiment_summary",
)
_STANDARD_LIST_FIELDS = (
    "main_contributions",
    "core_innovations",
    "limitations",
    "key_takeaways",
)
_BIOMED_STR_FIELDS = (
    "study_question",
    "study_design",
    "participants",
    "intervention",
    "comparator",
    "primary_outcome",
    "main_findings",
    "limitations_bias",
    "clinical_relevance",
)


def _is_biomed_summary(data: dict) -> bool:
    return any(field in data for field in REQUIRED_BIOMED_SUMMARY_FIELDS)


def _validate_evidence_list(field_name: str, value: object) -> None:
    if not isinstance(value, list):
        raise ValueError(f"Summary field '{field_name}' must be a list, got {type(value).__name__}")
    for i, entry in enumerate(value):
        if not isinstance(entry, dict):
            raise ValueError(f"Summary field '{field_name}[{i}]' must be an object, got {type(entry).__name__}")
        for key in ("claim", "quote"):
            if key in entry and not isinstance(entry[key], str):
                raise ValueError(
                    f"Summary field '{field_name}[{i}].{key}' must be a string, got {type(entry[key]).__name__}"
                )


def _validate_summary(data: dict) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"Summary must be an object, got {type(data).__name__}")

    is_biomed = _is_biomed_summary(data)
    required = REQUIRED_BIOMED_SUMMARY_FIELDS if is_biomed else REQUIRED_SUMMARY_FIELDS
    missing = [f for f in required if f not in data]
    if missing:
        raise ValueError(f"Summary missing required fields: {', '.join(missing)}")

    if is_biomed:
        for field in _BIOMED_STR_FIELDS:
            if not isinstance(data[field], str):
                raise ValueError(
                    f"Summary field '{field}' must be a string, got {type(data[field]).__name__}"
                )
        _validate_evidence_list("evidence_anchors", data["evidence_anchors"])
        return

    for field in _STANDARD_STR_FIELDS:
        if not isinstance(data[field], str):
            raise ValueError(
                f"Summary field '{field}' must be a string, got {type(data[field]).__name__}"
            )

    for field in _STANDARD_LIST_FIELDS:
        value = data[field]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"Summary field '{field}' must be a list of strings")

    relation = data["relation_to_user_research"]
    if isinstance(relation, dict):
        if "summary" not in relation and "applications" not in relation:
            raise ValueError(
                "Summary field 'relation_to_user_research' object must contain 'summary' or 'applications'"
            )
        if "summary" in relation and not isinstance(relation["summary"], str):
            raise ValueError(
                "Summary field 'relation_to_user_research.summary' must be a string, "
                f"got {type(relation['summary']).__name__}"
            )
        if "applications" in relation:
            apps = relation["applications"]
            if not isinstance(apps, list) or not all(isinstance(item, str) for item in apps):
                raise ValueError(
                    "Summary field 'relation_to_user_research.applications' must be a list of strings"
                )
    elif not isinstance(relation, str):
        raise ValueError(
            "Summary field 'relation_to_user_research' must be a string or object, "
            f"got {type(relation).__name__}"
        )

    _validate_evidence_list("evidence", data["evidence"])


def _as_text(value: object) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _as_list(value: object) -> list:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _append_evidence_section(lines: list[str], heading: str, items: object) -> None:
    entries = _as_list(items)
    if not entries:
        return
    lines.append(f"## {heading}")
    for entry in entries:
        if isinstance(entry, dict):
            claim = _as_text(entry.get("claim"))
            quote = _as_text(entry.get("quote"))
            lines.append(f"- **{claim}**: {quote}")
        else:
            text = _as_text(entry)
            if text:
                lines.append(f"- {text}")
    lines.append("")


def _build_summary_md(title: str, summary: dict) -> str:
    safe_title = _as_text(title)
    if _is_biomed_summary(summary):
        lines = [f"# {safe_title}", ""]
        for heading, key in [
            ("研究问题", "study_question"),
            ("研究设计", "study_design"),
            ("受试者", "participants"),
            ("干预措施", "intervention"),
            ("对照", "comparator"),
            ("主要终点", "primary_outcome"),
            ("主要发现", "main_findings"),
            ("局限与偏倚", "limitations_bias"),
            ("临床意义", "clinical_relevance"),
        ]:
            lines.append(f"## {heading}")
            lines.append(_as_text(summary.get(key)))
            lines.append("")

        _append_evidence_section(lines, "证据锚点", summary.get("evidence_anchors"))
        return "\n".join(lines)

    lines = [f"# {safe_title}", ""]

    lines.append("## 核心问题")
    lines.append(_as_text(summary.get("problem")))
    lines.append("")

    for heading, key in [
        ("主要贡献", "main_contributions"),
        ("核心创新", "core_innovations"),
    ]:
        lines.append(f"## {heading}")
        for item in _as_list(summary.get(key)):
            text = _as_text(item)
            if text:
                lines.append(f"- {text}")
        lines.append("")

    lines.append("## 方法概述")
    lines.append(_as_text(summary.get("method_summary")))
    lines.append("")

    lines.append("## 实验概述")
    lines.append(_as_text(summary.get("experiment_summary")))
    lines.append("")

    for heading, key in [
        ("局限性", "limitations"),
        ("关键结论", "key_takeaways"),
    ]:
        lines.append(f"## {heading}")
        for item in _as_list(summary.get(key)):
            text = _as_text(item)
            if text:
                lines.append(f"- {text}")
        lines.append("")

    lines.append("## 与研究方向的关系")
    relation = summary.get("relation_to_user_research")
    if isinstance(relation, dict):
        relation_summary = _as_text(relation.get("summary"))
        if relation_summary:
            lines.append(relation_summary)
        for item in _as_list(relation.get("applications")):
            text = _as_text(item)
            if text:
                lines.append(f"- {text}")
    else:
        lines.append(_as_text(relation))
    lines.append("")

    _append_evidence_section(lines, "证据", summary.get("evidence"))
    return "\n".join(lines)
