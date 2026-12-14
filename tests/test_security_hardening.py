"""Security hardening regression tests for Phase 4A sharp-edge fixes."""

from __future__ import annotations

import logging
import urllib.error
import urllib.request
from typing import TYPE_CHECKING

import pytest
import torch

from manifolddiff.io.safe_loader import (
    SafeLoadPolicy,
    UnsafeCheckpointError,
    safe_load_state_dict,
)
from scripts.e2e.e2e_killswitch import (
    E2EKillSwitchConfig,
    terminate_e2e_node,
)
from scripts.e2e.run_atlas_batch import (
    _default_hf_access_checker,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# Hotspot 1: safe_loader.py — CWE-502 & symlink / non-file protections
# ---------------------------------------------------------------------------


def test_safe_loader_weights_only_false_unreachable_even_if_mutated(tmp_path: Path) -> None:
    """Defense-in-depth: forged policy with weights_only=False & allow_unsafe_pickle=False fails."""
    ckpt = tmp_path / "weights.pt"
    torch.save({"w": torch.ones(2)}, ckpt)
    policy = SafeLoadPolicy(use_safetensors=False, weights_only=True, allow_unsafe_pickle=False)
    object.__setattr__(policy, "weights_only", False)

    with pytest.raises(UnsafeCheckpointError, match="allow_unsafe_pickle"):
        safe_load_state_dict(ckpt, policy=policy)


def test_safe_loader_rejects_directory_path(tmp_path: Path) -> None:
    """Non-regular file (directory with .safetensors suffix) must fail closed."""
    fake_dir = tmp_path / "model.safetensors"
    fake_dir.mkdir()

    with pytest.raises(UnsafeCheckpointError, match="regular file"):
        safe_load_state_dict(fake_dir)


def test_safe_loader_rejects_symlink_escaping_parent_directory(tmp_path: Path) -> None:
    """Symlink pointing outside the checkpoint parent directory must fail closed."""
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"placeholder")
    subdir = tmp_path / "checkpoints"
    subdir.mkdir()
    escape_link = subdir / "model.safetensors"
    escape_link.symlink_to(outside)

    with pytest.raises(UnsafeCheckpointError, match="symlink"):
        safe_load_state_dict(escape_link)


def test_safe_loader_rejects_symlink_suffix_spoofing(tmp_path: Path) -> None:
    """Symlink named .safetensors pointing to a .pt pickle file in same dir must fail closed."""
    target = tmp_path / "evil.pt"
    torch.save({"w": torch.ones(2)}, target)
    spoofed = tmp_path / "innocent.safetensors"
    spoofed.symlink_to(target)

    with pytest.raises(UnsafeCheckpointError, match="safetensors"):
        safe_load_state_dict(spoofed)


# ---------------------------------------------------------------------------
# Hotspot 2: e2e_killswitch.py — HTTPS enforcement & secret redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_base_url",
    [
        "http://api.e2enetworks.com/myaccount/api/v1",
        "http://evil.example.com/v1",
        "http://127.0.0.1.evil.com/v1",
        "https://user:pass@api.e2enetworks.com/v1",
        "ftp://api.e2enetworks.com/v1",
    ],
)
def test_killswitch_rejects_non_https_remote_or_credentialed_base_urls(bad_base_url: str) -> None:
    """Cleartext HTTP to non-loopback hosts and embedded credentials must be rejected."""
    cfg = E2EKillSwitchConfig(
        api_key="super-secret-api-key",
        auth_token="super-secret-bearer-token",  # noqa: S106
        project_id="proj-1",
        node_id="node-1",
        api_base_url=bad_base_url,
    )
    with pytest.raises(ValueError, match="Invalid E2E API base URL"):
        terminate_e2e_node(cfg, dry_run=True, allow_poweroff_fallback=False)


def test_killswitch_redacts_secrets_in_repr_logs_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """api_key and auth_token must never appear in repr(cfg), logs, or TerminationResult."""
    secret_key = "e2e_live_secret_key_98765"  # noqa: S105
    secret_tok = "e2e_live_bearer_tok_54321"  # noqa: S105
    cfg = E2EKillSwitchConfig(
        api_key=secret_key,
        auth_token=secret_tok,
        project_id="proj-1",
        node_id="node-1",
        api_base_url="https://api.e2enetworks.com/myaccount/api/v1",
    )

    assert secret_key not in repr(cfg)
    assert secret_tok not in repr(cfg)

    def _leaky_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> object:
        _ = timeout
        msg = f"connection reset for {req.full_url} with header {req.get_header('Authorization')}"
        raise urllib.error.URLError(msg)

    monkeypatch.setattr(urllib.request, "urlopen", _leaky_urlopen)

    with caplog.at_level(logging.DEBUG, logger="scripts.e2e.e2e_killswitch"):
        result = terminate_e2e_node(
            cfg,
            max_retries=1,
            backoff_s=0.0,
            dry_run=False,
            allow_poweroff_fallback=False,
        )

    assert result.api_terminated is False
    assert secret_key not in result.message
    assert secret_tok not in result.message
    assert "apikey=[REDACTED]" in result.message
    for record in caplog.records:
        rendered = record.getMessage()
        assert secret_key not in rendered
        assert secret_tok not in rendered


# ---------------------------------------------------------------------------
# Hotspot 3: run_atlas_batch.py — HF repo_id validation & HTTPS pinning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_repo_id",
    [
        "../../evil",
        "org/../secret",
        "@attacker.com/model",
        "org/model?token=leak",
        "org/model#fragment",
        "https://attacker.com/model",
        "org/model/extra/segment",
        "org/model\r\nX-Injected: 1",
        "",
        "   ",
    ],
)
def test_hf_access_checker_rejects_malicious_repo_ids(
    malicious_repo_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Path traversal and URL injection in repo_id must fail closed before any HTTP call."""
    called = False

    def _must_not_be_called(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        err_msg = "urlopen must not be called for invalid repo_id"
        raise AssertionError(err_msg)

    monkeypatch.setattr(urllib.request, "urlopen", _must_not_be_called)

    with pytest.raises(ValueError, match="Invalid Hugging Face repo_id"):
        _default_hf_access_checker(malicious_repo_id, "hf_secret_token")
    assert called is False
