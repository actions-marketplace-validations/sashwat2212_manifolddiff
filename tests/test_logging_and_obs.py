from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from typer.testing import CliRunner

from manifolddiff import __version__
from manifolddiff.cli import app
from manifolddiff.logging import (
    JsonLogFormatter,
    TextLogFormatter,
    configure_logging,
    redact_secrets,
)

if TYPE_CHECKING:
    import pytest

_runner = CliRunner()
_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_redact_secrets_query_params_bearer_and_prefixes() -> None:
    raw = (
        "GET https://api.example.com/v1?apikey=super_secret_1&api_key=super_secret_2"
        "&token=tok_val_3&secret=sec_val_4 "
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
        "tokens: gho_AbCdEf123456 ghp_ZyXwVu987654 hf_QwErTy555666"
    )
    redacted = redact_secrets(raw)

    for leaked in (
        "super_secret_1",
        "super_secret_2",
        "tok_val_3",
        "sec_val_4",
        "eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "gho_AbCdEf123456",
        "ghp_ZyXwVu987654",
        "hf_QwErTy555666",
    ):
        assert leaked not in redacted

    assert "apikey=[REDACTED]" in redacted
    assert "api_key=[REDACTED]" in redacted
    assert "token=[REDACTED]" in redacted
    assert "secret=[REDACTED]" in redacted
    assert "Bearer [REDACTED]" in redacted


def test_redact_secrets_runtime_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    env_secrets = {
        "HF_TOKEN": "runtime_hf_secret_alpha",
        "E2E_API_KEY": "runtime_e2e_key_beta",
        "E2E_AUTH_TOKEN": "runtime_e2e_auth_gamma",
        "R2_ACCESS_KEY_ID": "runtime_r2_access_delta",
        "R2_SECRET_ACCESS_KEY": "runtime_r2_secret_epsilon",
        "CLOUDFLARE_API_TOKEN": "runtime_cf_token_zeta",
    }
    for key, value in env_secrets.items():
        monkeypatch.setenv(key, value)

    raw = " | ".join(f"{k}={v}" for k, v in env_secrets.items())
    redacted = redact_secrets(raw)
    for secret_val in env_secrets.values():
        assert secret_val not in redacted
    assert "[REDACTED]" in redacted


def test_json_log_formatter_redacts_message_and_nested_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("E2E_API_KEY", "e2e_live_secret_999")
    stream = io.StringIO()
    logger = configure_logging("json", verbose=True, stream=stream)

    logger.info(
        "Request failed with Bearer top_secret_jwt and key e2e_live_secret_999",
        extra={
            "event": "http.request",
            "request": {
                "url": "https://worker.example.com/run?apikey=abc123xyz&ok=1",
                "headers": ["Authorization: Bearer nested_jwt_token", "X-Trace: ok"],
                "nested": {"hf": "hf_NestedSecretToken123", "env": "e2e_live_secret_999"},
            },
        },
    )

    output = stream.getvalue().strip()
    lines = output.splitlines()
    assert len(lines) == 1

    payload = json.loads(lines[0])
    assert payload["level"] == "INFO"
    assert payload["logger"] == "manifolddiff"
    assert payload["event"] == "http.request"
    assert "ts_utc" in payload
    assert "top_secret_jwt" not in lines[0]
    assert "e2e_live_secret_999" not in lines[0]
    assert "abc123xyz" not in lines[0]
    assert "nested_jwt_token" not in lines[0]
    assert "hf_NestedSecretToken123" not in lines[0]
    assert payload["request"]["url"] == "https://worker.example.com/run?apikey=[REDACTED]&ok=1"
    assert payload["request"]["headers"][0] == "Authorization: Bearer [REDACTED]"
    assert payload["request"]["nested"]["hf"] == "[REDACTED]"
    assert payload["request"]["nested"]["env"] == "[REDACTED]"


def test_text_log_formatter_redacts_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("E2E_API_KEY", "text_secret_42")
    stream = io.StringIO()
    logger = configure_logging("text", verbose=True, stream=stream)
    logger.warning("Leaked gho_SecretToken777 and text_secret_42")

    output = stream.getvalue()
    assert "gho_SecretToken777" not in output
    assert "text_secret_42" not in output
    assert "[REDACTED]" in output
    assert isinstance(logger.handlers[0].formatter, TextLogFormatter)


def test_formatters_redact_exception_and_custom_objects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _raise_runtime() -> None:
        msg = "boom with Bearer exc_bearer_xyz and hf_exc_secret_123"
        raise RuntimeError(msg)

    def _raise_value() -> None:
        msg = "text boom with ghp_ExcToken999"
        raise ValueError(msg)

    monkeypatch.setenv("HF_TOKEN", "hf_exc_secret_123")
    json_stream = io.StringIO()
    json_logger = configure_logging("json", verbose=True, stream=json_stream)
    try:
        _raise_runtime()
    except RuntimeError:
        json_logger.exception(
            "handled failure",
            extra={"path": tmp_path / "apikey=path_secret_9", "count": 3},
        )

    json_line = json_stream.getvalue().strip()
    payload = json.loads(json_line)
    assert "exc_bearer_xyz" not in json_line
    assert "hf_exc_secret_123" not in json_line
    assert "path_secret_9" not in json_line
    assert payload["count"] == 3
    assert "exc_info" in payload

    text_stream = io.StringIO()
    text_logger = configure_logging("text", verbose=True, stream=text_stream)
    try:
        _raise_value()
    except ValueError:
        text_logger.exception("text failure")
    text_out = text_stream.getvalue()
    assert "ghp_ExcToken999" not in text_out
    assert "[REDACTED]" in text_out


def test_configure_logging_does_not_duplicate_handlers() -> None:
    stream_a = io.StringIO()
    stream_b = io.StringIO()
    logger_a = configure_logging("json", verbose=False, stream=stream_a)
    logger_b = configure_logging("json", verbose=True, stream=stream_b)

    assert logger_a is logger_b
    assert len(logger_b.handlers) == 1
    assert isinstance(logger_b.handlers[0].formatter, JsonLogFormatter)
    assert logger_b.level == logging.DEBUG


def test_cli_global_json_logging_flags_version_and_verify_env() -> None:
    res_version = _runner.invoke(app, ["--log-format", "json", "--verbose", "version"])
    assert res_version.exit_code == 0, res_version.output
    assert __version__ in res_version.stdout
    stderr_lines = [line for line in res_version.stderr.splitlines() if line.strip()]
    assert len(stderr_lines) >= 1
    parsed = json.loads(stderr_lines[0])
    assert parsed["event"] == "cli.invoke"
    assert parsed["subcommand"] == "version"

    res_verify = _runner.invoke(app, ["--log-format", "json", "--verbose", "verify-env"])
    assert res_verify.exit_code == 0, res_verify.output
    assert "PyTorch" in res_verify.stdout


def test_ui_privacy_first_analytics_and_csp_headers() -> None:
    index_html = (_REPO_ROOT / "ui" / "index.html").read_text(encoding="utf-8")
    headers_text = (_REPO_ROOT / "ui" / "public" / "_headers").read_text(encoding="utf-8")

    assert "VITE_CF_BEACON_TOKEN" in index_html
    assert 'src="https://static.cloudflareinsights.com/beacon.min.js"' not in index_html

    assert "X-Frame-Options: DENY" in headers_text
    csp_lines = [
        line.strip()
        for line in headers_text.splitlines()
        if line.strip().startswith("Content-Security-Policy:")
    ]
    assert len(csp_lines) == 1
    csp = csp_lines[0]
    directives = {
        part.strip().split()[0]: part.strip().split()[1:]
        for part in csp.removeprefix("Content-Security-Policy:").split(";")
        if part.strip()
    }
    assert "'self'" in directives["script-src"]
    assert "https://static.cloudflareinsights.com" in directives["script-src"]
    assert "'unsafe-inline'" not in directives["script-src"]
    assert "'self'" in directives["connect-src"]
    assert "https://cloudflareinsights.com" in directives["connect-src"]
