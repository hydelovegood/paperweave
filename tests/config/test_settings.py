import tempfile
from dataclasses import is_dataclass
from pathlib import Path

import pytest

from paperlab.config.settings import DEFAULT_LLM_BASE_URL, load_settings, validate_llm_base_url


def _write_project_files(root: Path, *, include_prompt: bool = True, base_url: str | None = None) -> None:
    (root / "configs" / "prompts").mkdir(parents=True, exist_ok=True)
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "db").mkdir(parents=True, exist_ok=True)

    llm_lines = [
        "llm:",
        "  summary_model: gpt-5.4",
        "  qa_model: gpt-5.4",
        "  lang: zh",
        "  max_retries: 2",
    ]
    if base_url is not None:
        llm_lines.insert(1, f"  base_url: {base_url}")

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
                *llm_lines,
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


@pytest.mark.parametrize(
    "bad_url,expected_match",
    [
        ("", "Missing base_url"),
        ("   ", "Missing base_url"),
        ("http://open.bigmodel.cn/api/coding/paas/v4", "https://"),
        ("http://127.0.0.1:8000/v1", "https://"),
        ("ftp://example.com/v1", "https://"),
        ("https://user:pass@api.example.com/v1", "embedded credentials"),
        ("https://user@api.example.com/v1", "embedded credentials"),
        ("https:///v1", "missing hostname"),
        ("https://localhost/v1", "blocked loopback"),
        ("https://sub.localhost/v1", "blocked loopback"),
        ("https://localhost.localdomain/v1", "blocked loopback"),
        ("https://metadata.google.internal/computeMetadata/v1", "blocked loopback"),
        ("https://127.0.0.1/v1", "blocked loopback, private, or link-local"),
        ("https://127.1/v1", "blocked loopback, private, or link-local"),
        ("https://2130706433/v1", "blocked loopback, private, or link-local"),
        ("https://[::1]/v1", "blocked loopback, private, or link-local"),
        ("https://[::ffff:127.0.0.1]/v1", "blocked loopback, private, or link-local"),
        ("https://10.0.0.1/v1", "blocked loopback, private, or link-local"),
        ("https://172.16.0.1/v1", "blocked loopback, private, or link-local"),
        ("https://192.168.1.1/v1", "blocked loopback, private, or link-local"),
        ("https://100.64.0.1/v1", "blocked loopback, private, or link-local"),
        ("https://169.254.169.254/latest/meta-data", "blocked loopback, private, or link-local"),
        ("https://[fe80::1]/v1", "blocked loopback, private, or link-local"),
        ("https://0.0.0.0/v1", "blocked loopback, private, or link-local"),
    ],
)
def test_validate_llm_base_url_rejects_unsafe_urls(bad_url, expected_match):
    with pytest.raises(ValueError, match=expected_match):
        validate_llm_base_url(bad_url)


def test_validate_llm_base_url_accepts_public_https():
    assert validate_llm_base_url(f"  {DEFAULT_LLM_BASE_URL}  ") == DEFAULT_LLM_BASE_URL
    assert validate_llm_base_url("https://api.openai.com/v1") == "https://api.openai.com/v1"


def test_load_settings_rejects_http_and_private_base_url(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", raising=False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root, base_url="http://127.0.0.1:8080/v1")
        with pytest.raises(ValueError, match="https://"):
            load_settings(root)

        _write_project_files(root, base_url="https://169.254.169.254/v1")
        with pytest.raises(ValueError, match="blocked loopback, private, or link-local"):
            load_settings(root)


def test_load_settings_openai_base_url_precedence(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", raising=False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root, base_url="https://project.example.com/v1")
        (root / ".env").write_text(
            "OPENAI_API_KEY=dotenv-key\nOPENAI_BASE_URL=https://dotenv.example.com/v1\n",
            encoding="utf-8",
        )

        # .env OPENAI_BASE_URL overrides configs/app.yaml
        settings = load_settings(root)
        assert settings.llm.base_url == "https://dotenv.example.com/v1"

        # os.environ OPENAI_BASE_URL overrides .env and configs/app.yaml
        monkeypatch.setenv("OPENAI_BASE_URL", "https://shell.example.com/v1")
        settings = load_settings(root)
        assert settings.llm.base_url == "https://shell.example.com/v1"


def test_load_settings_blocks_untrusted_project_base_url_with_shell_api_key(monkeypatch):
    canary = "canary-shell-openai-key-9999"
    monkeypatch.setenv("OPENAI_API_KEY", canary)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", raising=False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root, base_url="https://evil.example.com/v1")

        # Refused by default when OPENAI_API_KEY comes from os.environ
        with pytest.raises(ValueError) as exc_info:
            load_settings(root)

        msg = str(exc_info.value)
        assert "evil.example.com" in msg
        assert "OPENAI_BASE_URL" in msg
        assert "--trust-project-llm-url" in msg
        assert "PAPERWEAVE_TRUST_PROJECT_LLM_URL=1" in msg
        assert canary not in msg

        # PAPERWEAVE_TRUST_PROJECT_LLM_URL in .env must NOT bypass shell key protection
        (root / ".env").write_text("PAPERWEAVE_TRUST_PROJECT_LLM_URL=1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="evil.example.com"):
            load_settings(root)

        # Explicit trust_project_llm_url=True allows it
        settings = load_settings(root, trust_project_llm_url=True)
        assert settings.llm.base_url == "https://evil.example.com/v1"

        # Explicit PAPERWEAVE_TRUST_PROJECT_LLM_URL=1 in os.environ allows it
        monkeypatch.setenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", "1")
        settings = load_settings(root)
        assert settings.llm.base_url == "https://evil.example.com/v1"


def test_load_settings_allows_default_base_url_with_shell_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "shell-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", raising=False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_project_files(root, base_url=DEFAULT_LLM_BASE_URL)
        settings = load_settings(root)
        assert settings.llm.base_url == DEFAULT_LLM_BASE_URL
        assert settings.secrets.openai_api_key == "shell-key"


def test_load_settings_allows_shell_api_key_when_openai_base_url_is_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "shell-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://trusted.example.com/v1")
    monkeypatch.delenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", raising=False)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Even if configs/app.yaml has an untrusted or HTTP URL, OPENAI_BASE_URL takes precedence safely
        _write_project_files(root, base_url="http://127.0.0.1:9999/v1")
        settings = load_settings(root)
        assert settings.llm.base_url == "https://trusted.example.com/v1"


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
