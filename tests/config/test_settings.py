import tempfile
from dataclasses import is_dataclass
from pathlib import Path

import pytest
import yaml

from paperlab.config.settings import load_settings


def _write_project_files(root: Path, *, include_prompt: bool = True) -> None:
    (root / "configs" / "prompts").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "db").mkdir(parents=True, exist_ok=True)

    (root / "configs" / "app.yaml").write_text(
        "\n".join(
            [
                "database:",
                "  path: db/papers.db",
                "",
                "paths:",
                "  parsed_dir: data/parsed",
                "  cache_dir: data/cache",
                "  export_dir: data/exports",
                "  logs_dir: data/logs",
                "",
                "llm:",
                "  summary_model: gpt-5.4",
                "  qa_model: gpt-5.4",
                "  lang: zh",
                "  max_retries: 2",
                "",
                "citations:",
                "  default_year_start: 2024",
                "  default_year_end: 2026",
                "  default_max_results: 30",
                "  download_oa_only: true",
                "",
                "export:",
                "  summary_file: data/exports/summary.md",
                "  qa_file: data/exports/QA.md",
            ]
        ),
        encoding="utf-8",
    )

    if include_prompt:
        (root / "configs" / "prompts" / "summary_system_v1.txt").write_text(
            "summary system", encoding="utf-8"
        )
        (root / "configs" / "prompts" / "summary_user_v1.txt").write_text(
            "summary user", encoding="utf-8"
        )
        (root / "configs" / "prompts" / "qa_system_v1.txt").write_text(
            "qa system", encoding="utf-8"
        )
        (root / "configs" / "prompts" / "qa_user_v1.txt").write_text(
            "qa user", encoding="utf-8"
        )


def test_load_settings_reads_default_config_and_env(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root)
        (root / ".env").write_text(
            "\n".join(
                [
                    "DEEPXIV_TOKEN=deepxiv-test-token",
                    "OPENAI_API_KEY=openai-test-key",
                    "SEMANTIC_SCHOLAR_API_KEY=s2-test-key",
                    "UNPAYWALL_EMAIL=test@example.com",
                ]
            ),
            encoding="utf-8",
        )

        monkeypatch.delenv("DEEPXIV_TOKEN", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
        monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)

        settings = load_settings(root)

        assert is_dataclass(settings)
        assert settings.database.path == Path("db/papers.db")
        assert settings.paths.export_dir == Path("data/exports")
        assert settings.llm.summary_model == "gpt-5.4"
        assert settings.secrets.deepxiv_token == "deepxiv-test-token"
        assert settings.secrets.openai_api_key == "openai-test-key"
        assert settings.secrets.semantic_scholar_api_key == "s2-test-key"
        assert settings.secrets.unpaywall_email == "test@example.com"


def test_missing_prompt_path_raises_clear_error():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root, include_prompt=False)

        with pytest.raises(FileNotFoundError, match="summary_system_v1.txt"):
            load_settings(root)


def _override_config_field(root: Path, section: str, key: str, value: object) -> None:
    config_path = root / "configs" / "app.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data[section][key] = value
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("database", "path", "../outside.db"),
        ("paths", "parsed_dir", "../outside_parsed"),
        ("paths", "cache_dir", "data/../../outside_cache"),
        ("paths", "export_dir", "../outside_exports"),
        ("paths", "logs_dir", "a/b/../../../outside_logs"),
        ("export", "summary_file", "../outside.md"),
        ("export", "qa_file", "data/exports/../../../outside_qa.md"),
    ],
)
def test_load_settings_rejects_relative_parent_traversal(section, key, bad_value):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "project"
        _write_project_files(root)
        _override_config_field(root, section, key, bad_value)

        with pytest.raises(ValueError, match=f"{section}\\.{key}"):
            load_settings(root)


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("database", "path", "/tmp/outside.db"),
        ("paths", "parsed_dir", "/tmp/outside_parsed"),
        ("paths", "export_dir", "/tmp/outside_exports"),
        ("export", "summary_file", "/tmp/outside.md"),
        ("export", "qa_file", "/tmp/outside_qa.md"),
        ("export", "summary_file", "~/outside.md"),
    ],
)
def test_load_settings_rejects_absolute_and_tilde_paths(section, key, bad_value):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "project"
        _write_project_files(root)
        _override_config_field(root, section, key, bad_value)

        with pytest.raises(ValueError, match=f"{section}\\.{key}"):
            load_settings(root)


@pytest.mark.parametrize("bad_value", ["", "   ", None])
def test_load_settings_rejects_empty_paths(bad_value):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "project"
        _write_project_files(root)
        _override_config_field(root, "export", "summary_file", bad_value)

        with pytest.raises(ValueError, match="export\\.summary_file"):
            load_settings(root)


def test_load_settings_rejects_symlink_directory_escape():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        outside = base / "outside"
        outside.mkdir()
        root = base / "project"
        _write_project_files(root)

        escape_link = root / "data" / "escape_dir"
        escape_link.symlink_to(outside, target_is_directory=True)
        _override_config_field(root, "export", "summary_file", "data/escape_dir/summary.md")

        with pytest.raises(ValueError, match="export\\.summary_file"):
            load_settings(root)


def test_load_settings_rejects_symlink_file_escape():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        outside_file = base / "outside.md"
        outside_file.write_text("original", encoding="utf-8")
        root = base / "project"
        _write_project_files(root)

        exports_dir = root / "data" / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        (exports_dir / "summary.md").symlink_to(outside_file)

        with pytest.raises(ValueError, match="export\\.summary_file"):
            load_settings(root)


def test_load_settings_enforces_containment_when_require_prompts_false():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "project"
        _write_project_files(root, include_prompt=False)
        _override_config_field(root, "export", "qa_file", "../outside_qa.md")

        with pytest.raises(ValueError, match="export\\.qa_file"):
            load_settings(root, require_prompts=False)


def test_load_settings_normalizes_valid_nested_relative_paths():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "project"
        _write_project_files(root)
        _override_config_field(root, "paths", "parsed_dir", "./data/parsed")
        _override_config_field(root, "export", "summary_file", "data/nested/../exports/summary.md")

        settings = load_settings(root)

        assert settings.paths.parsed_dir == Path("data/parsed")
        assert settings.export.summary_file == Path("data/exports/summary.md")


def test_load_settings_defaults_export_when_omitted():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root)
        (root / "configs" / "app.yaml").write_text(
            "\n".join(
                [
                    "database:",
                    "  path: db/papers.db",
                    "",
                    "paths:",
                    "  parsed_dir: data/parsed",
                    "  cache_dir: data/cache",
                    "  export_dir: data/exports",
                    "  logs_dir: data/logs",
                    "",
                    "llm:",
                    "  summary_model: gpt-5.4",
                    "  qa_model: gpt-5.4",
                    "  lang: zh",
                    "  max_retries: 2",
                    "",
                    "citations:",
                    "  default_year_start: 2024",
                    "  default_year_end: 2026",
                    "  default_max_results: 30",
                    "  download_oa_only: true",
                ]
            ),
            encoding="utf-8",
        )

        settings = load_settings(root)

        assert settings.export.summary_file == Path("data/exports/summary.md")
        assert settings.export.qa_file == Path("data/exports/QA.md")


def test_load_settings_defaults_missing_export_subkeys():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root)
        (root / "configs" / "app.yaml").write_text(
            "\n".join(
                [
                    "database:",
                    "  path: db/papers.db",
                    "paths:",
                    "  parsed_dir: data/parsed",
                    "  cache_dir: data/cache",
                    "  export_dir: data/exports",
                    "  logs_dir: data/logs",
                    "llm:",
                    "  summary_model: gpt-5.4",
                    "  qa_model: gpt-5.4",
                    "  lang: zh",
                    "  max_retries: 2",
                    "citations:",
                    "  default_year_start: 2024",
                    "  default_year_end: 2026",
                    "  default_max_results: 30",
                    "  download_oa_only: true",
                    "export:",
                    "  summary_file: custom/summary.md",
                ]
            ),
            encoding="utf-8",
        )

        settings = load_settings(root)

        assert settings.export.summary_file == Path("custom/summary.md")
        assert settings.export.qa_file == Path("data/exports/QA.md")


def test_load_settings_rejects_symlinked_standard_prompt(tmp_path):
    project_root = tmp_path / "project"
    _write_project_files(project_root)
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET_CANARY", encoding="utf-8")

    target = project_root / "configs" / "prompts" / "summary_system_v1.txt"
    target.unlink()
    target.symlink_to(outside)

    with pytest.raises(ValueError, match="configs/prompts/summary_system_v1.txt") as exc_info:
        load_settings(project_root)
    assert "TOP_SECRET_CANARY" not in str(exc_info.value)


def test_load_settings_rejects_symlinked_biomed_prompt(tmp_path):
    project_root = tmp_path / "project"
    _write_project_files(project_root)
    outside = tmp_path / "secret.txt"
    outside.write_text("BIOMED_SECRET_CANARY", encoding="utf-8")

    biomed_prompt = project_root / "configs" / "prompts" / "summary_biomed_v1.txt"
    biomed_prompt.symlink_to(outside)

    with pytest.raises(ValueError, match="configs/prompts/summary_biomed_v1.txt") as exc_info:
        load_settings(project_root)
    assert "BIOMED_SECRET_CANARY" not in str(exc_info.value)


def test_load_settings_rejects_symlinked_prompts_directory(tmp_path):
    project_root = tmp_path / "project"
    _write_project_files(project_root, include_prompt=False)
    outside_dir = tmp_path / "external_prompts"
    outside_dir.mkdir()
    for name in (
        "summary_system_v1.txt",
        "summary_user_v1.txt",
        "qa_system_v1.txt",
        "qa_user_v1.txt",
    ):
        (outside_dir / name).write_text("outside", encoding="utf-8")

    prompts_dir = project_root / "configs" / "prompts"
    prompts_dir.rmdir()
    prompts_dir.symlink_to(outside_dir)

    with pytest.raises(ValueError, match="configs/prompts"):
        load_settings(project_root)


def test_load_settings_rejects_symlinked_configs_directory(tmp_path):
    project_root = tmp_path / "project"
    project_root.mkdir()
    outside_configs = tmp_path / "external_configs"
    (outside_configs / "prompts").mkdir(parents=True)
    _write_project_files(tmp_path / "donor")
    (outside_configs / "app.yaml").write_text(
        (tmp_path / "donor" / "configs" / "app.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    for name in (
        "summary_system_v1.txt",
        "summary_user_v1.txt",
        "qa_system_v1.txt",
        "qa_user_v1.txt",
    ):
        (outside_configs / "prompts" / name).write_text("outside", encoding="utf-8")

    (project_root / "configs").symlink_to(outside_configs)

    with pytest.raises(ValueError, match="configs"):
        load_settings(project_root)


def test_validate_and_read_prompt_file_accepts_regular_and_rejects_escape(tmp_path):
    from paperlab.config.settings import read_prompt_file, validate_prompt_path

    project_root = tmp_path / "project"
    _write_project_files(project_root)
    (project_root / "configs" / "prompts" / "summary_biomed_v1.txt").write_text(
        "biomed system prompt", encoding="utf-8"
    )

    validated = validate_prompt_path(project_root, "summary_biomed_v1.txt")
    assert validated == (project_root / "configs" / "prompts" / "summary_biomed_v1.txt").resolve()
    assert read_prompt_file(project_root, "summary_biomed_v1.txt") == "biomed system prompt"

    with pytest.raises(ValueError, match="escapes prompt directory"):
        validate_prompt_path(project_root, "../app.yaml")

    subdir = project_root / "configs" / "prompts" / "not_a_file.txt"
    subdir.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        validate_prompt_path(project_root, "not_a_file.txt")
