from __future__ import annotations

import logging
from pathlib import Path

from paperlab.config import load_settings
from paperlab.config.settings import REQUIRED_PROMPT_FILES

log = logging.getLogger(__name__)

DEPENDENCY_DISPLAY_NAMES: dict[str, str] = {
    "openai": "openai",
    "requests": "requests",
    "fitz": "PyMuPDF",
    "deepxiv_sdk": "deepxiv-sdk",
}


def run_doctor(project_root: Path | str, check_llm: bool = False) -> dict:
    root = Path(project_root).expanduser().resolve()
    config_path = root / "configs" / "app.yaml"
    prompts_ok = all((root / "configs" / "prompts" / filename).exists() for filename in REQUIRED_PROMPT_FILES)

    report = {
        "config": config_path.exists(),
        "prompts": prompts_ok,
        "database": False,
        "dependencies": _dependency_status(),
        "llm_check": None,
    }

    if not report["config"]:
        return report

    settings = load_settings(root, require_prompts=False)
    db_path = (root / settings.database.path).resolve()
    report["database"] = db_path.exists()

    if check_llm:
        from paperlab.llm.client import call_llm, extract_json_object

        raw = call_llm(
            api_key=settings.secrets.openai_api_key,
            base_url=settings.llm.base_url,
            model=settings.llm.summary_model,
            system_prompt="Return only strict JSON.",
            user_prompt='Return {"status":"ok"}',
            max_retries=1,
        )
        report["llm_check"] = extract_json_object(raw)

    return report


def _dependency_status() -> dict[str, bool]:
    results: dict[str, bool] = {}
    for module_name in ("openai", "requests", "fitz", "deepxiv_sdk"):
        try:
            __import__(module_name)
            results[module_name] = True
        except ImportError:
            results[module_name] = False
    return results


def format_doctor_report(report: dict, project_root: Path | str) -> list[str]:
    root_str = str(project_root)
    lines: list[str] = []

    if report.get("config"):
        lines.append(f"{'[OK]':<6} Config (configs/app.yaml)")
    else:
        lines.append(f"{'[FAIL]':<6} Config (configs/app.yaml) -> Run: paperweave init {root_str}")

    if report.get("prompts"):
        lines.append(f"{'[OK]':<6} Prompts (configs/prompts/)")
    else:
        lines.append(f"{'[FAIL]':<6} Prompts (configs/prompts/) -> Run: paperweave init {root_str}")

    if report.get("database"):
        lines.append(f"{'[OK]':<6} Database")
    else:
        lines.append(f"{'[FAIL]':<6} Database -> Run: paperweave init {root_str}")

    dependencies = report.get("dependencies") or {}
    for module_name, available in dependencies.items():
        package_name = DEPENDENCY_DISPLAY_NAMES.get(module_name, module_name)
        if available:
            lines.append(f"{'[OK]':<6} Package: {package_name}")
        else:
            lines.append(f"{'[FAIL]':<6} Package: {package_name} -> Run: pip install {package_name}")

    llm_check = report.get("llm_check")
    if llm_check is None:
        lines.append(f"{'[SKIP]':<6} LLM connectivity (pass --check-llm to verify)")
    elif isinstance(llm_check, dict) and llm_check.get("status") == "ok":
        lines.append(f"{'[OK]':<6} LLM connectivity")
    else:
        lines.append(
            f"{'[FAIL]':<6} LLM connectivity -> Check OPENAI_API_KEY and llm.base_url in configs/app.yaml"
        )

    return lines

