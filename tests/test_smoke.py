from __future__ import annotations

from typer.testing import CliRunner

from manifolddiff import __version__
from manifolddiff.cli import app

_runner = CliRunner()


def test_version_command() -> None:
    result = _runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_verify_env_command() -> None:
    result = _runner.invoke(app, ["verify-env"])
    assert result.exit_code == 0
    assert "PyTorch" in result.stdout
