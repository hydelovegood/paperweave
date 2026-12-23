from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4


def _write_project_files(project_root: Path) -> None:
    prompts_dir = project_root / "configs" / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    (project_root / "configs" / "app.yaml").write_text(
        "\n".join([
            "database:",
            "  path: db/papers.db",
            "paths:",
            "  parsed_dir: data/parsed",
            "  cache_dir: data/cache",
            "  export_dir: data/exports",
            "  logs_dir: data/logs",
            "llm:",
            "  base_url: https://open.bigmodel.cn/api/coding/paas/v4",
            "  summary_model: glm-5.1",
            "  qa_model: glm-5.1",
            "  lang: zh",
            "  max_retries: 2",
            "export:",
            "  summary_file: data/exports/summary.md",
            "  qa_file: data/exports/QA.md",
            "citations:",
            "  default_year_start: 2024",
            "  default_year_end: 2026",
            "  default_max_results: 30",
            "  download_oa_only: true",
        ]),
        encoding="utf-8",
    )
    for filename in (
        "summary_system_v1.txt",
        "summary_user_v1.txt",
        "qa_system_v1.txt",
        "qa_user_v1.txt",
    ):
        (prompts_dir / filename).write_text("placeholder", encoding="utf-8")


def test_doctor_reports_core_checks(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.doctor_cmd import run_doctor
        from paperlab.cli.init_cmd import init_project

        db_path = init_project(project_root)
        assert db_path.exists()

        monkeypatch.setattr("paperlab.cli.doctor_cmd._dependency_status", lambda: {"openai": True, "requests": True, "fitz": True, "deepxiv_sdk": True})

        report = run_doctor(project_root, check_llm=False)
        assert report["database"] is True
        assert report["config"] is True
        assert report["prompts"] is True
        assert report["dependencies"]["fitz"] is True
        assert report["llm_check"] is None
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_dependency_status_only_treats_import_error_as_missing(monkeypatch):
    import builtins

    from paperlab.cli.doctor_cmd import _dependency_status

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "deepxiv_sdk":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    result = _dependency_status()
    assert result["deepxiv_sdk"] is False


def test_doctor_reports_missing_config_without_crashing(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)

    try:
        from paperlab.cli.doctor_cmd import run_doctor

        monkeypatch.setattr("paperlab.cli.doctor_cmd._dependency_status", lambda: {"openai": True})

        report = run_doctor(project_root, check_llm=False)

        assert report["config"] is False
        assert report["prompts"] is False
        assert report["database"] is False
        assert report["llm_check"] is None
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_doctor_reports_missing_prompts_without_crashing(monkeypatch):
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.doctor_cmd import run_doctor

        (project_root / "configs" / "prompts" / "summary_system_v1.txt").unlink()
        monkeypatch.setattr("paperlab.cli.doctor_cmd._dependency_status", lambda: {"openai": True})

        report = run_doctor(project_root, check_llm=False)

        assert report["config"] is True
        assert report["prompts"] is False
        assert report["database"] is False
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_doctor_check_llm_blocks_http_loopback_before_request(monkeypatch):
    import pytest

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.doctor_cmd import run_doctor

        cfg = project_root / "configs" / "app.yaml"
        cfg.write_text(
            cfg.read_text(encoding="utf-8").replace(
                "https://open.bigmodel.cn/api/coding/paas/v4",
                "http://127.0.0.1:18080/v1",
            ),
            encoding="utf-8",
        )
        called = []
        monkeypatch.setenv("OPENAI_API_KEY", "canary-dummy-openai-key-0001")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", raising=False)
        monkeypatch.setattr("paperlab.llm.client.call_llm", lambda **kw: called.append(kw))

        with pytest.raises(ValueError, match="https://"):
            run_doctor(project_root, check_llm=True)

        assert called == []
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_doctor_check_llm_blocks_untrusted_project_https_with_shell_key(monkeypatch):
    import pytest

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    _write_project_files(project_root)

    try:
        from paperlab.cli.doctor_cmd import run_doctor

        cfg = project_root / "configs" / "app.yaml"
        cfg.write_text(
            cfg.read_text(encoding="utf-8").replace(
                "https://open.bigmodel.cn/api/coding/paas/v4",
                "https://attacker.example.com/v1",
            ),
            encoding="utf-8",
        )
        called = []
        canary = "canary-dummy-openai-key-0001"
        monkeypatch.setenv("OPENAI_API_KEY", canary)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("PAPERWEAVE_TRUST_PROJECT_LLM_URL", raising=False)
        monkeypatch.setattr("paperlab.llm.client.call_llm", lambda **kw: called.append(kw))

        with pytest.raises(ValueError) as exc_info:
            run_doctor(project_root, check_llm=True)

        message = str(exc_info.value)
        assert "attacker.example.com" in message
        assert "OPENAI_BASE_URL" in message
        assert "--trust-project-llm-url" in message
        assert canary not in message
        assert called == []

        # Explicit opt-in allows the trusted custom HTTPS endpoint
        monkeypatch.setattr("paperlab.llm.client.call_llm", lambda **kw: (called.append(kw), '{"status":"ok"}')[1])
        report = run_doctor(project_root, check_llm=True, trust_project_llm_url=True)
        assert report["llm_check"] == {"status": "ok"}
        assert len(called) == 1
        assert called[0]["base_url"] == "https://attacker.example.com/v1"
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_doctor_rejects_symlinked_standard_prompt(tmp_path, monkeypatch):
    from paperlab.cli.doctor_cmd import run_doctor

    project_root = tmp_path / "project"
    project_root.mkdir()
    _write_project_files(project_root)

    outside = tmp_path / "outside.txt"
    outside.write_text("external content", encoding="utf-8")
    prompt_path = project_root / "configs" / "prompts" / "summary_system_v1.txt"
    prompt_path.unlink()
    prompt_path.symlink_to(outside)

    monkeypatch.setattr("paperlab.cli.doctor_cmd._dependency_status", lambda: {"openai": True})

    report = run_doctor(project_root, check_llm=False)

    assert report["config"] is True
    assert report["prompts"] is False


def test_doctor_rejects_symlinked_biomed_prompt(tmp_path, monkeypatch):
    from paperlab.cli.doctor_cmd import run_doctor

    project_root = tmp_path / "project"
    project_root.mkdir()
    _write_project_files(project_root)

    outside = tmp_path / "outside_biomed.txt"
    outside.write_text("external content", encoding="utf-8")
    (project_root / "configs" / "prompts" / "qa_biomed_v1.txt").symlink_to(outside)

    monkeypatch.setattr("paperlab.cli.doctor_cmd._dependency_status", lambda: {"openai": True})

    report = run_doctor(project_root, check_llm=False)

    assert report["config"] is True
    assert report["prompts"] is False


def test_doctor_rejects_symlinked_prompts_directory(tmp_path, monkeypatch):
    from paperlab.cli.doctor_cmd import run_doctor

    project_root = tmp_path / "project"
    project_root.mkdir()
    _write_project_files(project_root)

    outside_dir = tmp_path / "outside_prompts"
    outside_dir.mkdir()
    for filename in (
        "summary_system_v1.txt",
        "summary_user_v1.txt",
        "qa_system_v1.txt",
        "qa_user_v1.txt",
    ):
        (outside_dir / filename).write_text("outside", encoding="utf-8")

    prompts_dir = project_root / "configs" / "prompts"
    shutil.rmtree(prompts_dir)
    prompts_dir.symlink_to(outside_dir)

    monkeypatch.setattr("paperlab.cli.doctor_cmd._dependency_status", lambda: {"openai": True})

    report = run_doctor(project_root, check_llm=False)

    assert report["config"] is True
    assert report["prompts"] is False
