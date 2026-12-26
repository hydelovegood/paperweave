from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from paperlab.cli.main import cli


def test_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "PaperWeave" in result.output
    assert "--project-root" in result.output


def test_init_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["init", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output


def test_ingest_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output


def test_parse_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["parse", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output
    assert "--paper-ids" in result.output
    assert "--fail-fast" in result.output
    assert "--changed" not in result.output


def test_summarize_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["summarize", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output
    assert "--paper-ids" in result.output
    assert "--fail-fast" in result.output
    assert "--changed" not in result.output


def test_qa_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["qa", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output
    assert "--paper-ids" in result.output
    assert "--fail-fast" in result.output
    assert "--changed" not in result.output


def test_citations_forward_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["citations", "forward", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output
    assert "--paper-ids" in result.output


def test_export_summary_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["export", "summary", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output


def test_export_qa_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["export", "qa", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output


def test_doctor_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["doctor", "--help"])
    assert result.exit_code == 0
    assert "--project-root" in result.output


def test_project_root_defaults_to_cwd_and_supports_override(monkeypatch, tmp_path: Path):
    runner = CliRunner()
    cwd_project = tmp_path / "cwd_proj"
    other_project = tmp_path / "other_proj"
    cwd_project.mkdir()

    monkeypatch.chdir(cwd_project)
    res_default = runner.invoke(cli, ["init"])
    assert res_default.exit_code == 0
    assert (cwd_project / "db" / "papers.db").exists()

    res_doc = runner.invoke(cli, ["doctor"])
    assert res_doc.exit_code == 0

    res_override = runner.invoke(cli, ["init", "--project-root", str(other_project)])
    assert res_override.exit_code == 0
    assert (other_project / "db" / "papers.db").exists()

    res_group_override = runner.invoke(cli, ["--project-root", str(other_project), "doctor"])
    assert res_group_override.exit_code == 0


def test_extra_positional_path_shows_project_root_hint():
    runner = CliRunner()
    result = runner.invoke(cli, ["parse", "/some/project"])
    assert result.exit_code == 2
    assert "--project-root" in result.output

    run_result = runner.invoke(cli, ["run", "/some/project", "/some/pdfs"])
    assert run_result.exit_code == 2
    assert "--project-root" in run_result.output


@pytest.mark.parametrize(
    ("cmd_args", "patch_target", "return_value"),
    [
        (["parse"], "paperlab.cli.parse_cmd.parse_path", SimpleNamespace(completed=[], failed=[])),
        (["summarize"], "paperlab.cli.summarize_cmd.summarize_path", []),
        (["qa"], "paperlab.cli.qa_cmd.qa_path", []),
        (["citations", "forward"], "paperlab.cli.citations_cmd.citations_forward_cmd", []),
    ],
)
@pytest.mark.parametrize(
    "id_flags",
    [
        ["--paper-ids", "1,2,3"],
        ["--paper-ids", "1", "--paper-ids", "2", "--paper-ids", "3"],
        ["--paper-ids", "1,2", "--paper-ids", "2,3"],
    ],
)
def test_paper_ids_accepts_comma_and_repeatable_syntax(monkeypatch, cmd_args, patch_target, return_value, id_flags):
    captured: dict = {}

    def fake_handler(project_root, *args, **kwargs):
        captured["project_root"] = project_root
        captured["kwargs"] = kwargs
        return return_value

    monkeypatch.setattr(patch_target, fake_handler)
    runner = CliRunner()
    result = runner.invoke(cli, [*cmd_args, *id_flags])

    assert result.exit_code == 0, result.output
    assert captured["project_root"] == "."
    assert captured["kwargs"]["paper_ids"] == [1, 2, 3]


@pytest.mark.parametrize("bad_value", ["abc", "1,foo,3", "", "1,,2", "0", "-5"])
def test_paper_ids_rejects_invalid_values(bad_value):
    runner = CliRunner()
    result = runner.invoke(cli, ["summarize", f"--paper-ids={bad_value}"])
    assert result.exit_code == 2
    assert "--paper-ids 1,2,3" in result.output


def test_changed_flag_still_accepted_as_hidden_noop(monkeypatch):
    captured: dict = {}

    def fake_parse(project_root, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(completed=[], failed=[])

    monkeypatch.setattr("paperlab.cli.parse_cmd.parse_path", fake_parse)
    runner = CliRunner()
    result = runner.invoke(cli, ["parse", "--changed"])
    assert result.exit_code == 0
    assert captured["changed"] is True
    assert captured["all_"] is False


def test_summarize_and_qa_cli_forward_fail_fast(monkeypatch):
    calls: list[tuple[str, dict]] = []

    def fake_summarize(project_root, **kwargs):
        calls.append(("summarize", kwargs))
        return []

    def fake_qa(project_root, **kwargs):
        calls.append(("qa", kwargs))
        return []

    monkeypatch.setattr("paperlab.cli.summarize_cmd.summarize_path", fake_summarize)
    monkeypatch.setattr("paperlab.cli.qa_cmd.qa_path", fake_qa)

    runner = CliRunner()
    res_sum = runner.invoke(cli, ["summarize", "--paper-ids", "1,2", "--force", "--fail-fast"])
    res_qa = runner.invoke(cli, ["qa", "--paper-ids", "1,2", "--force", "--fail-fast"])

    assert res_sum.exit_code == 0
    assert res_qa.exit_code == 0
    assert calls[0] == (
        "summarize",
        {"paper_ids": [1, 2], "changed": True, "all_": False, "force": True, "fail_fast": True, "concurrency": 1},
    )
    assert calls[1] == (
        "qa",
        {"paper_ids": [1, 2], "changed": True, "all_": False, "force": True, "fail_fast": True, "concurrency": 1},
    )


def test_summarize_and_qa_fail_fast_stops_on_first_worker_failure(monkeypatch, tmp_path: Path):
    from paperlab.cli.init_cmd import init_project

    init_project(tmp_path)

    sum_calls: list[int] = []

    def fail_summarize(_root, pid):
        sum_calls.append(pid)
        raise ValueError(f"boom {pid}")

    monkeypatch.setattr("paperlab.cli.summarize_cmd.summarize_paper", fail_summarize)
    runner = CliRunner()
    res_sum = runner.invoke(
        cli,
        ["summarize", "--project-root", str(tmp_path), "--paper-ids", "1,2,3", "--fail-fast"],
    )
    assert res_sum.exit_code != 0
    assert isinstance(res_sum.exception, ValueError)
    assert sum_calls == [1]

    qa_calls: list[int] = []

    def fail_qa(_root, pid):
        qa_calls.append(pid)
        raise ValueError(f"boom {pid}")

    monkeypatch.setattr("paperlab.cli.qa_cmd.generate_qa", fail_qa)
    res_qa = runner.invoke(
        cli,
        ["qa", "--project-root", str(tmp_path), "--paper-ids", "1,2,3", "--fail-fast"],
    )
    assert res_qa.exit_code != 0
    assert isinstance(res_qa.exception, ValueError)
    assert qa_calls == [1]


def test_run_cli_passes_force_and_all_independently(monkeypatch):
    captured: list[dict] = []

    def fake_run(project_root, target, **kwargs):
        captured.append({"project_root": project_root, "target": target, **kwargs})
        return SimpleNamespace(
            ingest=SimpleNamespace(discovered=0, registered=0, updated=0),
            parse=SimpleNamespace(completed=[], failed=[]),
            summarized=[],
            qa=[],
            summary_exports=0,
            qa_exports=0,
        )

    monkeypatch.setattr("paperlab.cli.run_cmd.run_path", fake_run)
    runner = CliRunner()

    res_force = runner.invoke(cli, ["run", "papers_dir", "--force"])
    assert res_force.exit_code == 0
    assert captured[-1]["project_root"] == "."
    assert captured[-1]["target"] == "papers_dir"
    assert captured[-1]["force"] is True
    assert captured[-1]["all_"] is False

    res_all_force = runner.invoke(cli, ["run", "papers_dir", "--all", "--force"])
    assert res_all_force.exit_code == 0
    assert captured[-1]["force"] is True
    assert captured[-1]["all_"] is True
