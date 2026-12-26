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


def test_doctor_cli_exits_0_when_healthy(monkeypatch, caplog):
    from click.testing import CliRunner

    from paperlab.cli.init_cmd import init_project
    from paperlab.cli.main import cli

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    caplog.set_level("INFO")

    try:
        init_project(project_root)
        monkeypatch.setattr(
            "paperlab.cli.doctor_cmd._dependency_status",
            lambda: {"openai": True, "requests": True, "fitz": True, "deepxiv_sdk": True},
        )
        runner = CliRunner()
        result = runner.invoke(cli, ["doctor", str(project_root)])

        assert result.exit_code == 0
        assert "config: True" in caplog.text
        assert "database: True" in caplog.text
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_doctor_cli_exits_1_and_prints_report_on_failures(monkeypatch, caplog):
    from click.testing import CliRunner

    from paperlab.cli.init_cmd import init_project
    from paperlab.cli.main import cli

    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    project_root.mkdir(parents=True, exist_ok=True)
    runner = CliRunner()
    caplog.set_level("INFO")

    try:
        # 1. Missing config
        monkeypatch.setattr(
            "paperlab.cli.doctor_cmd._dependency_status",
            lambda: {"openai": True, "requests": True, "fitz": True, "deepxiv_sdk": True},
        )
        res_missing_cfg = runner.invoke(cli, ["doctor", str(project_root)])
        assert res_missing_cfg.exit_code == 1
        assert "config: False" in caplog.text
        assert "database: False" in caplog.text

        # 2. Initialized project, but missing dependency
        init_project(project_root)
        caplog.clear()
        monkeypatch.setattr(
            "paperlab.cli.doctor_cmd._dependency_status",
            lambda: {"openai": True, "requests": False, "fitz": True, "deepxiv_sdk": True},
        )
        res_missing_dep = runner.invoke(cli, ["doctor", str(project_root)])
        assert res_missing_dep.exit_code == 1
        assert "'requests': False" in caplog.text

        # 3. Failed --check-llm still prints full report and exits 1
        caplog.clear()
        monkeypatch.setattr(
            "paperlab.cli.doctor_cmd._dependency_status",
            lambda: {"openai": True, "requests": True, "fitz": True, "deepxiv_sdk": True},
        )
        monkeypatch.setattr(
            "paperlab.llm.client.call_llm",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("api unreachable")),
        )
        res_bad_llm = runner.invoke(cli, ["doctor", str(project_root), "--check-llm"])
        assert res_bad_llm.exit_code == 1
        assert "config: True" in caplog.text
        assert "api unreachable" in caplog.text

        # 4. Passing --check-llm exits 0
        caplog.clear()
        monkeypatch.setattr(
            "paperlab.llm.client.call_llm",
            lambda *a, **kw: '{"status": "ok"}',
        )
        res_ok_llm = runner.invoke(cli, ["doctor", str(project_root), "--check-llm"])
        assert res_ok_llm.exit_code == 0
        assert "'status': 'ok'" in caplog.text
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
