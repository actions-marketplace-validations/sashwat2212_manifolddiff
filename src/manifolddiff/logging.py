"""Structured logging and deterministic secret redaction for ManifoldDiff (NFR-021)."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TextIO

LogFormat = Literal["text", "json"]

_REDACTED_MARKER = "[REDACTED]"

_SENSITIVE_ENV_VARS: tuple[str, ...] = (
    "HF_TOKEN",
    "E2E_API_KEY",
    "E2E_AUTH_TOKEN",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "CLOUDFLARE_API_TOKEN",
)

_QUERY_PARAM_RE = re.compile(
    r"(?i)\b(apikey|api_key|token|secret)=([^\s&\"'`,;]+)",
)
_BEARER_AUTH_RE = re.compile(
    r"(?i)\bBearer\s+([^\s\"'`,;]+)",
)
_KNOWN_PREFIX_RE = re.compile(
    r"\b(?:gho|ghp|hf)_[A-Za-z0-9_]+\b",
)

_STANDARD_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "event",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "level",
        "levelname",
        "levelno",
        "lineno",
        "logger",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
        "ts_utc",
    }
)


def redact_secrets(text: str) -> str:
    """Deterministically redact credentials, auth headers, and runtime env secrets."""
    redacted = text

    runtime_values = sorted(
        {val for name in _SENSITIVE_ENV_VARS if (val := os.environ.get(name))},
        key=len,
        reverse=True,
    )
    for value in runtime_values:
        redacted = redacted.replace(value, _REDACTED_MARKER)

    redacted = _QUERY_PARAM_RE.sub(rf"\1={_REDACTED_MARKER}", redacted)
    redacted = _BEARER_AUTH_RE.sub(f"Bearer {_REDACTED_MARKER}", redacted)
    return _KNOWN_PREFIX_RE.sub(_REDACTED_MARKER, redacted)


def _redact_structured(value: object) -> object:
    """Recursively redact secret material inside structured extra values."""
    if isinstance(value, str):
        return redact_secrets(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        return {redact_secrets(str(k)): _redact_structured(v) for k, v in mapping.items()}
    if isinstance(value, (list, tuple)):
        seq = cast("Sequence[object]", value)
        return [_redact_structured(item) for item in seq]
    return redact_secrets(str(value))


def _format_utc_timestamp(created: float) -> str:
    return datetime.fromtimestamp(created, tz=UTC).isoformat().replace("+00:00", "Z")


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON log formatter with deterministic secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as a single-line redacted JSON object."""
        raw_event = getattr(record, "event", None)
        event_name = (
            redact_secrets(raw_event)
            if isinstance(raw_event, str) and raw_event
            else record.funcName or "log"
        )
        payload: dict[str, object] = {
            "ts_utc": _format_utc_timestamp(record.created),
            "level": record.levelname,
            "logger": record.name,
            "event": event_name,
            "message": redact_secrets(record.getMessage()),
        }

        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key.startswith("_"):
                continue
            payload[redact_secrets(key)] = _redact_structured(value)

        if record.exc_info:
            payload["exc_info"] = redact_secrets(self.formatException(record.exc_info))
        if record.stack_info:
            payload["stack_info"] = redact_secrets(self.formatStack(record.stack_info))

        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


class TextLogFormatter(logging.Formatter):
    """Concise human-readable log formatter with deterministic secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as concise redacted text."""
        ts_utc = _format_utc_timestamp(record.created)
        message = redact_secrets(record.getMessage())
        line = f"{ts_utc} {record.levelname} {record.name}: {message}"
        if record.exc_info:
            line = f"{line}\n{redact_secrets(self.formatException(record.exc_info))}"
        if record.stack_info:
            line = f"{line}\n{redact_secrets(self.formatStack(record.stack_info))}"
        return line


def configure_logging(
    log_format: LogFormat = "text",
    *,
    verbose: bool = False,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure the ``manifolddiff`` logger without duplicating handlers."""
    logger = logging.getLogger("manifolddiff")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False

    for existing in list(logger.handlers):
        logger.removeHandler(existing)

    handler: logging.StreamHandler[TextIO] = logging.StreamHandler(
        stream if stream is not None else sys.stderr
    )
    formatter: logging.Formatter = (
        JsonLogFormatter() if log_format == "json" else TextLogFormatter()
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger
