from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

import yaml
from click.testing import CliRunner

from paperlab.cli.main import cli


def test_cli_init_scaffolds_neutral_defaults_and_prints_next_steps():
    project_root = Path(__file__).resolve().parent / ".tmp" / str(uuid4())
    runner = CliRunner()

    try:
        result = runner.invoke(cli, ["init", str(project_root)])

        assert result.exit_code == 0
        assert ".env" in result.output
        assert "configs/app.yaml" in result.output
        assert "paperweave doctor" in result.output

        config_text = (project_root / "configs" / "app.yaml").read_text(encoding="utf-8")
        assert "bigmodel.cn" not in config_text
        assert "glm-5.1" not in config_text
        assert "多智能体强化学习" not in config_text
        assert "multi-agent reinforcement learning" not in config_text
        assert "#" in config_text

        parsed_config = yaml.safe_load(config_text)
        assert parsed_config["llm"]["base_url"] == "https://api.openai.com/v1"
        assert parsed_config["llm"]["research_context"] == ""
        assert parsed_config["llm"]["lang"] in {"zh", "en"}

        env_text = (project_root / ".env.example").read_text(encoding="utf-8")
        assert "Required" in env_text
        assert "Optional" in env_text
        for key in (
            "OPENAI_API_KEY=",
            "DEEPXIV_TOKEN=",
            "SEMANTIC_SCHOLAR_API_KEY=",
            "UNPAYWALL_EMAIL=",
            "NCBI_API_KEY=",
        ):
            assert key in env_text

        biomed_prompt = (project_root / "configs" / "prompts" / "summary_biomed_v1.txt").read_text(
            encoding="utf-8"
        )
        assert "多智能体系统" not in biomed_prompt
        assert "强化学习" not in biomed_prompt
    finally:
        shutil.rmtree(project_root, ignore_errors=True)


def test_repo_default_files_are_neutralized():
    repo_root = Path(__file__).resolve().parents[2]

    config_text = (repo_root / "configs" / "app.yaml").read_text(encoding="utf-8")
    assert "bigmodel.cn" not in config_text
    assert "glm-5.1" not in config_text
    assert "多智能体强化学习" not in config_text

    env_text = (repo_root / ".env.example").read_text(encoding="utf-8")
    assert "Required" in env_text
    assert "Optional" in env_text

    biomed_prompt = (repo_root / "configs" / "prompts" / "summary_biomed_v1.txt").read_text(
        encoding="utf-8"
    )
    assert "多智能体系统" not in biomed_prompt
    assert "强化学习" not in biomed_prompt
