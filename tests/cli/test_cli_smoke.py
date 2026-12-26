from click.testing import CliRunner

from paperlab.cli.main import cli


def test_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "PaperWeave" in result.output


def test_init_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["init", "--help"])
    assert result.exit_code == 0


def test_ingest_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["ingest", "--help"])
    assert result.exit_code == 0


def test_summarize_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["summarize", "--help"])
    assert result.exit_code == 0


def test_qa_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["qa", "--help"])
    assert result.exit_code == 0


def test_citations_forward_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["citations", "forward", "--help"])
    assert result.exit_code == 0


def test_export_summary_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["export", "summary", "--help"])
    assert result.exit_code == 0


def test_export_qa_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["export", "qa", "--help"])
    assert result.exit_code == 0


def test_doctor_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["doctor", "--help"])
    assert result.exit_code == 0


def test_list_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["list", "--help"])
    assert result.exit_code == 0
    assert "--status" in result.output
    assert "--stage" in result.output
    assert "--query" in result.output
    assert "--json" in result.output


def test_show_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["show", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.output


def test_status_help():
    runner = CliRunner()
    result = runner.invoke(cli, ["status", "--help"])
    assert result.exit_code == 0
    assert "--json" in result.output
