from __future__ import annotations

from pathlib import Path

from paperlab.config.settings import normalize_lang

LANGUAGE_DIRECTIVES: dict[str, str] = {
    "zh": (
        "输出语言要求：请使用简体中文（zh）撰写所有自然语言内容，"
        "保持所有 JSON 键名及固定枚举值（如 type、answer_mode）不变。"
    ),
    "en": (
        "Output language requirement: Write all natural-language values in English (en). "
        "Keep all JSON keys and fixed enum values (such as type and answer_mode) unchanged."
    ),
}


def append_language_directive(system_prompt: str, lang: str) -> str:
    normalized = normalize_lang(lang)
    directive = LANGUAGE_DIRECTIVES[normalized]
    base = system_prompt.rstrip()
    if not base:
        return directive
    return f"{base}\n\n{directive}"


def infer_prompt_version(*paths: Path) -> str:
    for path in paths:
        for part in path.stem.split("_"):
            if part.startswith("v") and part[1:].isdigit():
                return part
    return "v1"


def write_llm_log(root: Path, task_name: str, paper_id: int, started_at: str, raw: str) -> str:
    safe_stamp = started_at.replace(":", "-")
    log_dir = root / "data" / "logs" / "llm"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{task_name}_paper_{paper_id}_{safe_stamp}.txt"
    log_path.write_text(raw, encoding="utf-8")
    return str(log_path.relative_to(root))
