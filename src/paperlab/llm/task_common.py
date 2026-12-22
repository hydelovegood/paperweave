from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from paperlab.config.settings import DEFAULT_MAX_PROMPT_CHARS

TRUNCATION_MARKER = "\n...[truncated]"
SECTION_SEPARATOR = "\n\n"

EXCLUDED_SECTION_HEADINGS = frozenset({
    "references",
    "bibliography",
    "works cited",
    "acknowledgment",
    "acknowledgments",
    "acknowledgement",
    "acknowledgements",
    "funding",
    "funding statement",
    "conflict of interest",
    "conflicts of interest",
    "competing interest",
    "competing interests",
    "declaration of competing interests",
    "author contribution",
    "author contributions",
    "ethics statement",
    "ethical statement",
    "data availability",
    "data availability statement",
})

_APPENDIX_EXACT_HEADINGS = frozenset({
    "appendix",
    "appendices",
    "supplementary",
    "supplementary material",
    "supplementary materials",
    "supplementary information",
    "supplementary data",
    "supplemental material",
    "supplemental materials",
    "supplemental information",
    "supporting information",
    "online appendix",
    "technical appendix",
})

_APPENDIX_PREFIXES = (
    "appendix ",
    "appendix:",
    "appendix-",
    "appendix.",
    "appendices ",
    "appendices:",
    "supplementary ",
    "supplementary:",
    "supplemental ",
    "supplemental:",
    "supporting information ",
    "supporting information:",
    "online appendix ",
    "online appendix:",
    "technical appendix ",
    "technical appendix:",
)

_LEADING_SECTION_NUMBER_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)*[.):-]?"
    r"|[A-Za-z](?:\.\d+)+[.):-]?"
    r"|[A-Za-z][.)]"
    r"|(?:[IVX]{2,}|[IVX]+[.)])"
    r")\s+"
)


def normalize_section_heading(heading: str) -> str:
    text = " ".join(heading.strip().split())
    while True:
        updated = _LEADING_SECTION_NUMBER_RE.sub("", text, count=1)
        if updated == text:
            break
        text = updated.strip()
    text = text.rstrip(":.").strip()
    return text.lower()


def classify_section_heading(
    heading: str,
    *,
    has_abstract: bool,
) -> Literal["exclude", "appendix", "core"]:
    normalized = normalize_section_heading(heading)
    if not normalized:
        return "core"
    if normalized in EXCLUDED_SECTION_HEADINGS:
        return "exclude"
    if has_abstract and normalized == "abstract":
        return "exclude"
    if normalized in _APPENDIX_EXACT_HEADINGS or normalized.startswith(_APPENDIX_PREFIXES):
        return "appendix"
    return "core"


def build_prompt_sections(
    paper: dict,
    *,
    max_chars: int | None = DEFAULT_MAX_PROMPT_CHARS,
) -> str:
    sections = paper.get("sections", [])
    if not sections:
        return ""
    if max_chars is not None and max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars!r}")

    has_abstract = bool(str(paper.get("abstract", "") or "").strip())

    core_sections: list[tuple[int, str, str]] = []
    appendix_sections: list[tuple[int, str, str]] = []

    for idx, section in enumerate(sections):
        if not isinstance(section, dict):
            continue
        name = str(section.get("name", "")).strip()
        text = str(section.get("text", ""))
        if not name and not text.strip():
            continue
        category = classify_section_heading(name, has_abstract=has_abstract)
        if category == "exclude":
            continue
        if category == "appendix":
            appendix_sections.append((idx, name, text))
        else:
            core_sections.append((idx, name, text))

    ordered_candidates = core_sections + appendix_sections
    if not ordered_candidates:
        return ""

    if max_chars is None:
        rendered = [(idx, f"## {name}\n{text}") for idx, name, text in ordered_candidates]
        rendered.sort(key=lambda item: item[0])
        return SECTION_SEPARATOR.join(block for _, block in rendered)

    selected: list[tuple[int, str]] = []
    used_chars = 0

    for idx, name, text in ordered_candidates:
        sep_len = len(SECTION_SEPARATOR) if selected else 0
        available = max_chars - used_chars - sep_len
        if available <= 0:
            break

        header = f"## {name}\n"
        full_block = f"{header}{text}"
        if len(full_block) <= available:
            selected.append((idx, full_block))
            used_chars += sep_len + len(full_block)
            continue

        min_needed = len(header) + len(TRUNCATION_MARKER)
        if available > min_needed:
            text_budget = available - min_needed
            truncated_text = text[:text_budget].rstrip()
            truncated_block = f"{header}{truncated_text}{TRUNCATION_MARKER}"
            selected.append((idx, truncated_block))
            used_chars += sep_len + len(truncated_block)
        elif not selected:
            if available >= len(TRUNCATION_MARKER):
                prefix_budget = available - len(TRUNCATION_MARKER)
                truncated_block = f"{full_block[:prefix_budget].rstrip()}{TRUNCATION_MARKER}"
            else:
                truncated_block = full_block[:available]
            selected.append((idx, truncated_block))
            used_chars += len(truncated_block)
        break

    selected.sort(key=lambda item: item[0])
    return SECTION_SEPARATOR.join(block for _, block in selected)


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
