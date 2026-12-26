from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_RELATIVE_PATH = Path("configs/app.yaml")
DEFAULT_ENV_RELATIVE_PATH = Path(".env")
REQUIRED_PROMPT_FILES = (
    "summary_system_v1.txt",
    "summary_user_v1.txt",
    "qa_system_v1.txt",
    "qa_user_v1.txt",
)
OPTIONAL_BIOMED_PROMPT_FILES = (
    "summary_biomed_v1.txt",
    "summary_biomed_user_v1.txt",
    "qa_biomed_v1.txt",
    "qa_biomed_user_v1.txt",
)


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    path: Path


@dataclass(frozen=True, slots=True)
class PathsSettings:
    parsed_dir: Path
    cache_dir: Path
    export_dir: Path
    logs_dir: Path


@dataclass(frozen=True, slots=True)
class LLMSettings:
    base_url: str
    summary_model: str
    qa_model: str
    lang: str
    max_retries: int
    research_context: str


@dataclass(frozen=True, slots=True)
class CitationSettings:
    default_year_start: int
    default_year_end: int
    default_max_results: int
    download_oa_only: bool


@dataclass(frozen=True, slots=True)
class ExportSettings:
    summary_file: Path
    qa_file: Path


@dataclass(frozen=True, slots=True)
class SecretSettings:
    deepxiv_token: str
    openai_api_key: str
    semantic_scholar_api_key: str
    unpaywall_email: str
    ncbi_api_key: str


@dataclass(frozen=True, slots=True)
class PromptSettings:
    summary_system: Path | None
    summary_user: Path | None
    qa_system: Path | None
    qa_user: Path | None


@dataclass(frozen=True, slots=True)
class PaperLabSettings:
    root_dir: Path
    database: DatabaseSettings
    paths: PathsSettings
    llm: LLMSettings
    citations: CitationSettings
    export: ExportSettings
    secrets: SecretSettings
    prompts: PromptSettings


def load_settings(
    project_root: Path | str,
    config_path: Path | str | None = None,
    *,
    require_prompts: bool = True,
) -> PaperLabSettings:
    root = Path(project_root).expanduser().resolve()
    config_file = Path(config_path).expanduser().resolve() if config_path else root / DEFAULT_CONFIG_RELATIVE_PATH
    env_file = root / DEFAULT_ENV_RELATIVE_PATH

    config_data = _load_config_file(config_file)
    env_data = _load_env_file(env_file)
    merged_env = {**env_data, **os.environ}

    prompts = PromptSettings(
        summary_system=_load_prompt_file(root, "summary_system_v1.txt", required=require_prompts),
        summary_user=_load_prompt_file(root, "summary_user_v1.txt", required=require_prompts),
        qa_system=_load_prompt_file(root, "qa_system_v1.txt", required=require_prompts),
        qa_user=_load_prompt_file(root, "qa_user_v1.txt", required=require_prompts),
    )
    for optional_prompt in OPTIONAL_BIOMED_PROMPT_FILES:
        _load_prompt_file(root, optional_prompt, required=False)

    export_config = config_data.get("export") or {}
    if not isinstance(export_config, dict):
        raise ValueError(f"Config 'export' section must be a mapping: {config_file}")

    return PaperLabSettings(
        root_dir=root,
        database=DatabaseSettings(
            path=_as_contained_path(root, config_data["database"]["path"], "database.path"),
        ),
        paths=PathsSettings(
            parsed_dir=_as_contained_path(root, config_data["paths"]["parsed_dir"], "paths.parsed_dir"),
            cache_dir=_as_contained_path(root, config_data["paths"]["cache_dir"], "paths.cache_dir"),
            export_dir=_as_contained_path(root, config_data["paths"]["export_dir"], "paths.export_dir"),
            logs_dir=_as_contained_path(root, config_data["paths"]["logs_dir"], "paths.logs_dir"),
        ),
        llm=LLMSettings(
            base_url=str(config_data["llm"].get("base_url", "https://open.bigmodel.cn/api/coding/paas/v4")),
            summary_model=str(config_data["llm"]["summary_model"]),
            qa_model=str(config_data["llm"]["qa_model"]),
            lang=str(config_data["llm"]["lang"]),
            max_retries=_as_int(config_data["llm"]["max_retries"]),
            research_context=str(config_data["llm"].get("research_context", "")),
        ),
        citations=CitationSettings(
            default_year_start=_as_int(config_data["citations"]["default_year_start"]),
            default_year_end=_as_int(config_data["citations"]["default_year_end"]),
            default_max_results=_as_int(config_data["citations"]["default_max_results"]),
            download_oa_only=_as_bool(config_data["citations"]["download_oa_only"]),
        ),
        export=ExportSettings(
            summary_file=_as_contained_path(
                root,
                export_config.get("summary_file", "data/exports/summary.md"),
                "export.summary_file",
            ),
            qa_file=_as_contained_path(
                root,
                export_config.get("qa_file", "data/exports/QA.md"),
                "export.qa_file",
            ),
        ),
        secrets=SecretSettings(
            deepxiv_token=merged_env.get("DEEPXIV_TOKEN", ""),
            openai_api_key=merged_env.get("OPENAI_API_KEY", ""),
            semantic_scholar_api_key=merged_env.get("SEMANTIC_SCHOLAR_API_KEY", ""),
            unpaywall_email=merged_env.get("UNPAYWALL_EMAIL", ""),
            ncbi_api_key=merged_env.get("NCBI_API_KEY", ""),
        ),
        prompts=prompts,
    )


def _load_config_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must parse to a mapping: {path}")
    return loaded


def _load_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    from dotenv import dotenv_values
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def _prompt_display_path(root: Path, candidate: Path, prompt_ref: Path | str) -> str:
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        return Path(prompt_ref).as_posix()


def validate_prompt_path(project_root: Path | str, prompt_ref: Path | str) -> Path:
    root = Path(project_root).expanduser().resolve()
    configs_dir = root / "configs"
    prompts_dir = configs_dir / "prompts"

    if configs_dir.is_symlink():
        raise ValueError("Prompt directory must not be a symlink: configs")
    if configs_dir.exists() and not configs_dir.is_dir():
        raise ValueError("Prompt directory parent is not a directory: configs")
    if prompts_dir.is_symlink():
        raise ValueError("Prompt directory must not be a symlink: configs/prompts")
    if prompts_dir.exists() and not prompts_dir.is_dir():
        raise ValueError("Prompt directory is not a directory: configs/prompts")

    ref_path = Path(prompt_ref)
    if ref_path.is_absolute():
        candidate = ref_path
    elif ref_path.parts[:2] == ("configs", "prompts"):
        candidate = root / ref_path
    else:
        candidate = prompts_dir / ref_path

    display_path = _prompt_display_path(root, candidate, prompt_ref)

    try:
        rel_under_prompts = candidate.relative_to(prompts_dir)
    except ValueError:
        rel_under_prompts = None

    if rel_under_prompts is not None:
        current = prompts_dir
        for part in rel_under_prompts.parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise ValueError(f"Prompt path escapes prompt directory: {display_path}")
            current = current / part
            if current.is_symlink():
                raise ValueError(f"Prompt path must not be a symlink: {display_path}")
    elif candidate.is_symlink():
        raise ValueError(f"Prompt path must not be a symlink: {display_path}")

    resolved_prompts_dir = prompts_dir.resolve(strict=False)
    if not candidate.resolve(strict=False).is_relative_to(resolved_prompts_dir):
        raise ValueError(f"Prompt path escapes prompt directory: {display_path}")

    try:
        st = os.lstat(candidate)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing required prompt file: {display_path}") from exc

    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Prompt path must not be a symlink: {display_path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Prompt path must be a regular file: {display_path}")

    resolved_prompts_dir = prompts_dir.resolve(strict=True)
    resolved_candidate = candidate.resolve(strict=True)
    if not resolved_candidate.is_relative_to(resolved_prompts_dir):
        raise ValueError(f"Prompt path escapes prompt directory: {display_path}")

    return resolved_candidate


def read_prompt_file(project_root: Path | str, prompt_ref: Path | str) -> str:
    root = Path(project_root).expanduser().resolve()
    resolved_path = validate_prompt_path(root, prompt_ref)
    display_path = _prompt_display_path(root, resolved_path, prompt_ref)

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(resolved_path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Prompt path must not be a symlink: {display_path}") from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Prompt path must be a regular file: {display_path}")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _load_prompt_file(root: Path, filename: str, *, required: bool) -> Path | None:
    try:
        validated = validate_prompt_path(root, filename)
    except FileNotFoundError:
        if required:
            raise
        return None
    return validated.relative_to(root)


def _as_contained_path(root: Path, value: Any, field_name: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise ValueError(f"Invalid path for '{field_name}': must be a non-empty path within the project root")
    raw = str(value)
    if not raw.strip() or "\x00" in raw:
        raise ValueError(f"Invalid path for '{field_name}': must be a non-empty path within the project root")

    raw_path = Path(raw)
    expanded = raw_path.expanduser()
    if raw_path.is_absolute() or expanded.is_absolute():
        raise ValueError(f"Invalid path for '{field_name}': path must be relative and stay within the project root")

    root_resolved = root.resolve()
    try:
        resolved = (root_resolved / expanded).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Invalid path for '{field_name}': path must stay within the project root") from exc

    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Invalid path for '{field_name}': path must stay within the project root")

    return resolved.relative_to(root_resolved)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "on"}:
            return True
        if lowered in {"false", "no", "0", "off"}:
            return False
    raise ValueError(f"Expected boolean value, got {value!r}")


def _as_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected integer value, got {value!r}") from exc
