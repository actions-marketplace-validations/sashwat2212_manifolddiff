"""2-layer E2E Networks billing kill-switch and pure-Python R2/HF artifact uploaders."""

from __future__ import annotations

import fnmatch
import importlib
import logging
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_E2E_API_BASE_URL: Final[str] = "https://api.e2enetworks.com/myaccount/api/v1"
DEFAULT_TIMEOUT_S: Final[float] = 15.0
_HTTP_OK_MIN: Final[int] = 200
_HTTP_OK_MAX: Final[int] = 300
_HTTP_SERVER_ERROR_MIN: Final[int] = 500
_HTTP_SERVER_ERROR_MAX: Final[int] = 600
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost", "::1"})
_APIKEY_QUERY_RE: Final[re.Pattern[str]] = re.compile(r"(apikey=)[^&\s'\"]+", re.IGNORECASE)
_BEARER_HEADER_RE: Final[re.Pattern[str]] = re.compile(r"(Bearer\s+)[^\s'\"]+", re.IGNORECASE)


class _S3ClientProtocol(Protocol):
    def upload_file(self, filename: str, bucket: str, key: str) -> None: ...


class _Boto3ModuleProtocol(Protocol):
    def client(
        self,
        service_name: str,
        *,
        endpoint_url: str,
        aws_access_key_id: str,
        aws_secret_access_key: str,
        region_name: str,
    ) -> _S3ClientProtocol: ...


class _HfApiProtocol(Protocol):
    def upload_folder(
        self,
        *,
        folder_path: str,
        repo_id: str,
        repo_type: str,
        path_in_repo: str | None = None,
        ignore_patterns: list[str] | None = None,
    ) -> object: ...


class _HfHubModuleProtocol(Protocol):
    def HfApi(self, *, token: str | None = None) -> _HfApiProtocol: ...  # noqa: N802


@dataclass(frozen=True, slots=True)
class E2EKillSwitchConfig:
    """Configuration for the E2E Networks REST API node-termination kill-switch."""

    api_key: str = field(repr=False)
    auth_token: str = field(repr=False)
    project_id: str
    node_id: str
    api_base_url: str = DEFAULT_E2E_API_BASE_URL
    timeout_s: float = DEFAULT_TIMEOUT_S

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> E2EKillSwitchConfig:
        """Build configuration from environment variables (or an explicit mapping)."""
        source = os.environ if env is None else env
        required = (
            ("E2E_API_KEY", "api_key"),
            ("E2E_AUTH_TOKEN", "auth_token"),
            ("E2E_PROJECT_ID", "project_id"),
            ("E2E_NODE_ID", "node_id"),
        )
        missing = [env_key for env_key, _ in required if not source.get(env_key, "").strip()]
        if missing:
            missing_csv = ", ".join(missing)
            msg = f"Missing required E2E kill-switch environment variable(s): {missing_csv}"
            raise ValueError(msg)

        raw_timeout = source.get("E2E_TIMEOUT_S", "").strip()
        timeout_s = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_S
        base_url = source.get("E2E_API_BASE_URL", "").strip() or DEFAULT_E2E_API_BASE_URL
        return cls(
            api_key=source["E2E_API_KEY"].strip(),
            auth_token=source["E2E_AUTH_TOKEN"].strip(),
            project_id=source["E2E_PROJECT_ID"].strip(),
            node_id=source["E2E_NODE_ID"].strip(),
            api_base_url=base_url,
            timeout_s=timeout_s,
        )


@dataclass(frozen=True, slots=True)
class TerminationResult:
    """Structured outcome of a 2-layer E2E node termination attempt."""

    api_terminated: bool
    attempts: int
    status_code: int | None
    poweroff_fallback_triggered: bool
    message: str


def zero_resource_audit_checklist() -> str:
    """Print and return the mandatory 4-item E2E post-job MyAccount billing checklist."""
    checklist = (
        "=== MANDATORY E2E MyAccount Zero-Resource Audit Checklist ===\n"
        "[ ] 1. Verify 0 active nodes (Spot & On-Demand Compute).\n"
        "[ ] 2. Verify 0 orphaned block volumes / unattached storage disks.\n"
        "[ ] 3. Verify 0 reserved IPs / floating IPs retained on account.\n"
        "[ ] 4. Verify billing <= ₹500 INR total (incl. 18% GST + egress).\n"
        "============================================================="
    )
    print(checklist)
    return checklist


def _sanitize_secret_text(text: str, *, api_key: str = "", auth_token: str = "") -> str:
    """Redact API keys and bearer tokens from URLs, logs, and exception messages."""
    sanitized = _APIKEY_QUERY_RE.sub(r"\1[REDACTED]", text)
    sanitized = _BEARER_HEADER_RE.sub(r"\1[REDACTED]", sanitized)
    for secret in (api_key, auth_token):
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
            quoted = urllib.parse.quote(secret, safe="")
            if quoted != secret:
                sanitized = sanitized.replace(quoted, "[REDACTED]")
    return sanitized


def _build_delete_url(cfg: E2EKillSwitchConfig) -> str:
    parsed = urllib.parse.urlparse(cfg.api_base_url)
    host = (parsed.hostname or "").lower()
    scheme_ok = parsed.scheme == "https" or (parsed.scheme == "http" and host in _LOOPBACK_HOSTS)
    if not scheme_ok or not parsed.netloc or parsed.username or parsed.password:
        msg = (
            "Invalid E2E API base URL (expected https://, or http:// only for "
            f"localhost/127.0.0.1 without embedded credentials): {cfg.api_base_url!r}"
        )
        raise ValueError(msg)
    node_seg = urllib.parse.quote(cfg.node_id, safe="")
    query = urllib.parse.urlencode(
        {"apikey": cfg.api_key, "project_id": cfg.project_id},
        quote_via=urllib.parse.quote,
    )
    clean_base = urllib.parse.urlunparse(parsed._replace(query="", fragment="")).rstrip("/")
    return f"{clean_base}/nodes/{node_seg}/?{query}"


def _trigger_poweroff_fallback(node_id: str, reason: str) -> str:
    logger.critical(
        "Layer 1 E2E API termination failed for node %s (%s). "
        "Triggering Layer 2 fallback: `sudo -n poweroff`. "
        "URGENT: OS poweroff does NOT release attached storage or reserved IPs; "
        "audit E2E MyAccount immediately for orphaned volumes/IPs!",
        node_id,
        reason,
    )
    zero_resource_audit_checklist()
    proc = subprocess.run(
        ["sudo", "-n", "poweroff"],  # noqa: S607
        check=False,
        capture_output=True,
        text=True,
    )
    return (
        f"Layer 1 API termination failed ({reason}); Layer 2 `sudo -n poweroff` "
        f"invoked (rc={proc.returncode}). Audit MyAccount for orphaned volumes/IPs."
    )


def _send_delete_once(
    url: str,
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[bool, int | None, bool, str]:
    """Execute one DELETE request; returns ``(succeeded, status_code, retryable, detail)``."""
    req = urllib.request.Request(url, headers=headers, method="DELETE")  # noqa: S310
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            status = int(resp.status)
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        retryable = _HTTP_SERVER_ERROR_MIN <= code < _HTTP_SERVER_ERROR_MAX
        return False, code, retryable, f"HTTP {code}: {exc.reason}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, None, True, f"{type(exc).__name__}: {exc}"

    if _HTTP_OK_MIN <= status < _HTTP_OK_MAX:
        return True, status, False, f"HTTP {status}"
    retryable = _HTTP_SERVER_ERROR_MIN <= status < _HTTP_SERVER_ERROR_MAX
    return False, status, retryable, f"HTTP {status}"


def terminate_e2e_node(
    cfg: E2EKillSwitchConfig,
    *,
    max_retries: int = 3,
    backoff_s: float = 0.5,
    dry_run: bool = False,
    allow_poweroff_fallback: bool = True,
) -> TerminationResult:
    """Terminate an E2E Networks GPU node via REST API with optional poweroff fallback."""
    if max_retries < 1:
        msg = f"max_retries must be >= 1, got {max_retries}."
        raise ValueError(msg)
    if backoff_s < 0.0:
        msg = f"backoff_s must be >= 0.0, got {backoff_s}."
        raise ValueError(msg)

    url = _build_delete_url(cfg)
    parsed_base = urllib.parse.urlparse(cfg.api_base_url)
    clean_base = urllib.parse.urlunparse(parsed_base._replace(query="", fragment="")).rstrip("/")
    redacted_endpoint = f"{clean_base}/nodes/{cfg.node_id}/"

    if dry_run:
        msg = (
            f"[dry-run] Would send DELETE {redacted_endpoint} "
            f"(project_id={cfg.project_id}) with Bearer auth."
        )
        logger.info("%s", msg)
        return TerminationResult(
            api_terminated=False,
            attempts=0,
            status_code=None,
            poweroff_fallback_triggered=False,
            message=msg,
        )

    headers = {
        "Authorization": f"Bearer {cfg.auth_token}",
        "Accept": "application/json",
        "User-Agent": "manifolddiff-e2e-killswitch/1.0",
    }

    last_status: int | None = None
    last_error = "unknown error"
    attempts = 0

    for attempt in range(1, max_retries + 1):
        attempts = attempt
        ok, status, retryable, raw_detail = _send_delete_once(url, headers, cfg.timeout_s)
        detail = _sanitize_secret_text(
            raw_detail,
            api_key=cfg.api_key,
            auth_token=cfg.auth_token,
        )
        if status is not None:
            last_status = status
        if ok:
            msg = (
                f"E2E node {cfg.node_id} terminated via API on attempt "
                f"{attempt}/{max_retries} ({detail})."
            )
            logger.info("%s", msg)
            return TerminationResult(
                api_terminated=True,
                attempts=attempt,
                status_code=status,
                poweroff_fallback_triggered=False,
                message=msg,
            )

        last_error = detail
        logger.warning(
            "E2E DELETE %s attempt %d/%d failed: %s",
            redacted_endpoint,
            attempt,
            max_retries,
            detail,
        )
        if not retryable:
            break
        if attempt < max_retries and backoff_s > 0.0:
            time.sleep(backoff_s * (2 ** (attempt - 1)))

    if allow_poweroff_fallback:
        fallback_msg = _trigger_poweroff_fallback(cfg.node_id, last_error)
        return TerminationResult(
            api_terminated=False,
            attempts=attempts,
            status_code=last_status,
            poweroff_fallback_triggered=True,
            message=fallback_msg,
        )

    fail_msg = (
        f"Failed to terminate E2E node {cfg.node_id} after {attempts} attempt(s) "
        f"({last_error}); poweroff fallback disabled."
    )
    logger.error("%s", fail_msg)
    return TerminationResult(
        api_terminated=False,
        attempts=attempts,
        status_code=last_status,
        poweroff_fallback_triggered=False,
        message=fail_msg,
    )


def _iter_sorted_files(local_dir: Path) -> list[Path]:
    if not local_dir.is_dir():
        msg = f"Local upload directory does not exist: {local_dir}"
        raise FileNotFoundError(msg)
    return sorted(
        (path for path in local_dir.rglob("*") if path.is_file()),
        key=lambda p: p.relative_to(local_dir).as_posix(),
    )


def upload_dir_to_r2(local_dir: Path, prefix: str, *, dry_run: bool = False) -> list[str]:
    """Upload every file under ``local_dir`` to Cloudflare R2 via pure-Python ``boto3``."""
    files = _iter_sorted_files(local_dir)
    clean_prefix = prefix.strip("/")
    planned_keys = [
        f"{clean_prefix}/{path.relative_to(local_dir).as_posix()}"
        if clean_prefix
        else path.relative_to(local_dir).as_posix()
        for path in files
    ]

    if dry_run:
        logger.info(
            "[dry-run] Would upload %d file(s) from %s to R2 prefix %r.",
            len(planned_keys),
            local_dir,
            clean_prefix,
        )
        return planned_keys

    required_vars = (
        "R2_ACCOUNT_ID",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
    )
    missing = [key for key in required_vars if not os.environ.get(key, "").strip()]
    if missing:
        msg = f"Missing required Cloudflare R2 environment variable(s): {', '.join(missing)}"
        raise ValueError(msg)

    boto3_mod = cast("_Boto3ModuleProtocol", importlib.import_module("boto3"))
    account_id = os.environ["R2_ACCOUNT_ID"].strip()
    bucket = os.environ["R2_BUCKET"].strip()
    client = boto3_mod.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"].strip(),
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"].strip(),
        region_name="auto",
    )

    for file_path, key in zip(files, planned_keys, strict=True):
        client.upload_file(str(file_path), bucket, key)
    logger.info(
        "Uploaded %d file(s) from %s to r2://%s/%s",
        len(planned_keys),
        local_dir,
        bucket,
        clean_prefix,
    )
    return planned_keys


def _filter_ignored_files(
    files: list[Path],
    base_dir: Path,
    ignore_patterns: Sequence[str] | None,
) -> list[Path]:
    if not ignore_patterns:
        return files
    kept: list[Path] = []
    for path in files:
        rel_posix = path.relative_to(base_dir).as_posix()
        if any(
            fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(path.name, pat)
            for pat in ignore_patterns
        ):
            continue
        kept.append(path)
    return kept


def upload_dir_to_hf(
    local_dir: Path,
    repo_id: str,
    *,
    path_in_repo: str | None = None,
    ignore_patterns: Sequence[str] | None = None,
    dry_run: bool = False,
) -> str:
    """Upload ``local_dir`` to a Hugging Face dataset repository via ``huggingface_hub``."""
    files = _filter_ignored_files(_iter_sorted_files(local_dir), local_dir, ignore_patterns)
    clean_path = path_in_repo.strip("/") if path_in_repo else None
    target_desc = (
        f"hf://datasets/{repo_id}/{clean_path}" if clean_path else f"hf://datasets/{repo_id}"
    )
    if dry_run:
        msg = f"[dry-run] Would upload {len(files)} file(s) from {local_dir} to {target_desc}."
        logger.info("%s", msg)
        return msg

    hf_mod = cast("_HfHubModuleProtocol", importlib.import_module("huggingface_hub"))
    api = hf_mod.HfApi(token=os.environ.get("HF_TOKEN"))
    upload_kwargs: dict[str, object] = {
        "folder_path": str(local_dir),
        "repo_id": repo_id,
        "repo_type": "dataset",
    }
    if clean_path:
        upload_kwargs["path_in_repo"] = clean_path
    if ignore_patterns:
        upload_kwargs["ignore_patterns"] = list(ignore_patterns)
    commit_info = cast("Callable[..., object]", api.upload_folder)(**upload_kwargs)
    msg = f"Uploaded {len(files)} file(s) to {target_desc} ({commit_info})."
    logger.info("%s", msg)
    return msg
