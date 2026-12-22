"""Tests for Phase 2 E2E Spot batch runner, 2-layer kill-switch, and Triton benchmark."""

from __future__ import annotations

import hashlib
import http.server
import importlib
import json
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import nn

from manifolddiff.io.parquet_io import read_report_parquet
from manifolddiff.io.schema import AtlasManifest
from scripts.e2e.benchmark_triton import main as benchmark_main
from scripts.e2e.benchmark_triton import run_benchmark
from scripts.e2e.e2e_killswitch import (
    E2EKillSwitchConfig,
    terminate_e2e_node,
    upload_dir_to_hf,
    upload_dir_to_r2,
    zero_resource_audit_checklist,
)
from scripts.e2e.run_atlas_batch import (
    CONVNEXT_MODEL_ID,
    DINOV2_FALLBACK_ID,
    DINOV3_MODEL_ID,
    FLAGSHIP_STUDY_IDS,
    QWEN_BASE_MODEL_ID,
    QWEN_INSTRUCT_MODEL_ID,
    resolve_vision_pair,
    run_batch,
)
from scripts.e2e.run_atlas_batch import main as batch_main

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from manifolddiff.hf_adapter import HFModelSpec

type MockServerFactory = Callable[[list[int]], tuple[str, _MockE2EServerState]]


class _MockE2EServerState:
    def __init__(self, status_sequence: list[int]) -> None:
        self.status_sequence = list(status_sequence)
        self.requests: list[dict[str, str | None]] = []
        self.lock = threading.Lock()


def _start_mock_e2e_server(
    status_sequence: list[int],
) -> tuple[http.server.HTTPServer, _MockE2EServerState, threading.Thread]:
    state = _MockE2EServerState(status_sequence)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_DELETE(self) -> None:
            with state.lock:
                attempt_idx = len(state.requests)
                state.requests.append(
                    {
                        "method": "DELETE",
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                    }
                )
                code = (
                    state.status_sequence[attempt_idx]
                    if attempt_idx < len(state.status_sequence)
                    else state.status_sequence[-1]
                )
            body = json.dumps({"status": code, "attempt": attempt_idx + 1}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, thread


def _verify_sha256sums(sums_file: Path, base_dir: Path) -> int:
    lines = [line for line in sums_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    for line in lines:
        expected_hex, rel_path = line.split("  ", maxsplit=1)
        target = base_dir / rel_path
        assert target.is_file(), f"Missing checksum target: {target}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex
    return len(lines)


@pytest.fixture
def mock_e2e_factory() -> Iterator[MockServerFactory]:
    servers: list[tuple[http.server.HTTPServer, threading.Thread]] = []

    def _factory(status_sequence: list[int]) -> tuple[str, _MockE2EServerState]:
        server, state, thread = _start_mock_e2e_server(status_sequence)
        servers.append((server, thread))
        host, port = server.server_address[:2]
        return f"http://{host}:{port}/myaccount/api/v1", state

    yield _factory

    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_killswitch_retries_after_500_and_succeeds(mock_e2e_factory: MockServerFactory) -> None:
    base_url, state = mock_e2e_factory([500, 200])
    cfg = E2EKillSwitchConfig(
        api_key="key-test-123",
        auth_token="tok-fixture-456",  # noqa: S106
        project_id="proj-42",
        node_id="node-99",
        api_base_url=base_url,
        timeout_s=5.0,
    )

    result = terminate_e2e_node(
        cfg,
        max_retries=3,
        backoff_s=0.01,
        dry_run=False,
        allow_poweroff_fallback=False,
    )

    assert result.api_terminated is True
    assert result.attempts == 2
    assert result.status_code == 200
    assert result.poweroff_fallback_triggered is False
    assert len(state.requests) == 2
    expected_path = "/myaccount/api/v1/nodes/node-99/?apikey=key-test-123&project_id=proj-42"
    for req in state.requests:
        assert req["method"] == "DELETE"
        assert req["authorization"] == "Bearer tok-fixture-456"
        assert req["path"] == expected_path


def test_killswitch_handles_total_failure_without_poweroff(
    mock_e2e_factory: MockServerFactory,
) -> None:
    base_url, state = mock_e2e_factory([503, 502, 500])
    cfg = E2EKillSwitchConfig(
        api_key="key-fail",
        auth_token="tok-fail",  # noqa: S106
        project_id="proj-1",
        node_id="node-7",
        api_base_url=base_url,
        timeout_s=5.0,
    )

    result = terminate_e2e_node(
        cfg,
        max_retries=3,
        backoff_s=0.01,
        dry_run=False,
        allow_poweroff_fallback=False,
    )

    assert result.api_terminated is False
    assert result.attempts == 3
    assert result.status_code == 500
    assert result.poweroff_fallback_triggered is False
    assert len(state.requests) == 3


def test_killswitch_dry_run_has_zero_side_effects(mock_e2e_factory: MockServerFactory) -> None:
    base_url, state = mock_e2e_factory([500])
    cfg = E2EKillSwitchConfig(
        api_key="key-dry",
        auth_token="tok-dry",  # noqa: S106
        project_id="proj-dry",
        node_id="node-dry",
        api_base_url=base_url,
    )

    result = terminate_e2e_node(
        cfg,
        max_retries=3,
        backoff_s=0.01,
        dry_run=True,
        allow_poweroff_fallback=True,
    )

    assert result.api_terminated is False
    assert result.attempts == 0
    assert result.status_code is None
    assert result.poweroff_fallback_triggered is False
    assert state.requests == []


def test_killswitch_config_from_env_and_dry_run_uploaders(tmp_path: Path) -> None:
    env = {
        "E2E_API_KEY": "k1",
        "E2E_AUTH_TOKEN": "t1",
        "E2E_PROJECT_ID": "p1",
        "E2E_NODE_ID": "n1",
    }
    cfg = E2EKillSwitchConfig.from_env(env)
    assert cfg.api_key == "k1"
    assert cfg.auth_token == "t1"  # noqa: S105
    assert cfg.project_id == "p1"
    assert cfg.node_id == "n1"
    assert cfg.api_base_url == "https://api.e2enetworks.com/myaccount/api/v1"

    missing_env = {"E2E_API_KEY": "k1", "E2E_AUTH_TOKEN": "t1", "E2E_PROJECT_ID": "p1"}
    with pytest.raises(ValueError, match="E2E_NODE_ID"):
        E2EKillSwitchConfig.from_env(missing_env)

    sample_dir = tmp_path / "artifacts"
    (sample_dir / "nested").mkdir(parents=True)
    (sample_dir / "summary.json").write_text("{}", encoding="utf-8")
    (sample_dir / "nested" / "layers.parquet").write_bytes(b"PAR1")

    planned_keys = upload_dir_to_r2(sample_dir, "atlas/v1", dry_run=True)
    assert planned_keys == ["atlas/v1/nested/layers.parquet", "atlas/v1/summary.json"]

    hf_msg = upload_dir_to_hf(sample_dir, "sashwat/manifolddiff-atlas", dry_run=True)
    assert "sashwat/manifolddiff-atlas" in hf_msg
    assert "dry-run" in hf_msg.lower()

    checklist = zero_resource_audit_checklist()
    assert "0 active nodes" in checklist.lower()
    assert "0 orphaned block volumes" in checklist.lower()
    assert "0 reserved ips" in checklist.lower()
    assert "500" in checklist


def test_resolve_vision_pair_fallback_and_gated_selection() -> None:
    assert resolve_vision_pair(None) == (DINOV2_FALLBACK_ID, CONVNEXT_MODEL_ID)
    assert resolve_vision_pair("   ") == (DINOV2_FALLBACK_ID, CONVNEXT_MODEL_ID)
    assert resolve_vision_pair("hf_valid", access_checker=lambda _repo, _tok: True) == (
        DINOV3_MODEL_ID,
        CONVNEXT_MODEL_ID,
    )
    assert resolve_vision_pair("hf_denied", access_checker=lambda _repo, _tok: False) == (
        DINOV2_FALLBACK_ID,
        CONVNEXT_MODEL_ID,
    )


def test_batch_checkpoint_and_resume_skips_completed_studies(tmp_path: Path) -> None:
    out_dir = tmp_path / "resume_run"
    first_study = "paper-repro-rich-vs-lazy"
    second_study = "paper-repro-rnn-vs-ssm"

    # Run only the first study to create its atomic .completed.json checkpoint.
    summary_1 = run_batch(
        out_dir=out_dir,
        study_ids=[first_study],
        dry_run=True,
        seed=42,
        allow_poweroff_fallback=False,
    )
    assert summary_1.completed_studies == [first_study]
    assert summary_1.skipped_studies == []

    marker_path = out_dir / "reports" / first_study / ".completed.json"
    assert marker_path.is_file()
    layers_path = out_dir / "reports" / first_study / "layers.parquet"
    mtime_before = layers_path.stat().st_mtime_ns

    time.sleep(0.02)

    # Resume with both studies: first must be skipped untouched, second executed.
    summary_2 = run_batch(
        out_dir=out_dir,
        study_ids=[first_study, second_study],
        dry_run=True,
        seed=42,
        allow_poweroff_fallback=False,
    )
    assert summary_2.skipped_studies == [first_study]
    assert summary_2.completed_studies == [second_study]
    assert layers_path.stat().st_mtime_ns == mtime_before
    assert (out_dir / "reports" / second_study / ".completed.json").is_file()


def test_run_atlas_batch_dry_run_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "full_dry_run"
    exit_code = batch_main(["--dry-run", "--out", str(out_dir), "--seed", "42"])
    assert exit_code == 0

    atlas_dir = out_dir / "atlas"
    manifest_file = atlas_dir / "manifest.json"
    assert manifest_file.is_file()
    manifest = AtlasManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    assert manifest.study_count == len(FLAGSHIP_STUDY_IDS)
    assert {entry.study_id for entry in manifest.studies} == set(FLAGSHIP_STUDY_IDS)

    for study_id in FLAGSHIP_STUDY_IDS:
        report_dir = out_dir / "reports" / study_id
        assert (report_dir / ".completed.json").is_file()
        report = read_report_parquet(report_dir / "layers.parquet")
        assert report.study_id == study_id
        assert len(report.layers) >= 1

        study_atlas = atlas_dir / study_id
        assert (study_atlas / "summary.json").is_file()
        assert (study_atlas / "mesh.bin").is_file()
        assert (study_atlas / "layers.parquet").is_file()
        assert (study_atlas / "samples.parquet").is_file()
        checked = _verify_sha256sums(study_atlas / "SHA256SUMS.txt", study_atlas)
        assert checked == 4

    root_checked = _verify_sha256sums(atlas_dir / "SHA256SUMS.txt", atlas_dir)
    assert root_checked >= len(FLAGSHIP_STUDY_IDS) * 5 + 1


def test_benchmark_triton_dry_run_parity_and_outputs(tmp_path: Path) -> None:
    result = run_benchmark(dry_run=True)
    assert result.parity_ok is True
    assert result.max_abs_diff_triton_vs_ref <= 1e-4
    assert result.max_abs_diff_ref_vs_naive <= 1e-4
    assert result.chunked_ms > 0.0
    assert result.naive_ms > 0.0

    json_out = tmp_path / "bench.json"
    md_out = tmp_path / "bench.md"
    exit_code = benchmark_main(["--dry-run", "--json-out", str(json_out), "--md-out", str(md_out)])
    assert exit_code == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["parity_ok"] is True
    assert payload["vocab_size"] > 0
    md_text = md_out.read_text(encoding="utf-8")
    assert "Fisher-Rao" in md_text


class _LiveFakeBlock(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.q_proj.weight.normal_(0.0, 0.25, generator=gen)
            self.q_proj.bias.zero_()
            self.v_proj.weight.normal_(0.0, 0.25, generator=gen)
            self.v_proj.bias.zero_()

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
        n = self.norm(h)
        return (h + 0.3 * torch.tanh(self.q_proj(n) + self.v_proj(n)), None)


class _LiveFakeQwenBackbone(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_LiveFakeBlock(d_model, seed + i) for i in range(3)])


class _LiveFakeQwen(nn.Module):
    def __init__(self, *, d_model: int = 12, vocab: int = 48, seed: int = 1) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 100)
        self.config = SimpleNamespace(
            hidden_size=d_model,
            vocab_size=vocab,
            architectures=["Qwen2ForCausalLM"],
        )
        self.model = _LiveFakeQwenBackbone(d_model, seed)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.normal_(0.0, 0.2, generator=gen)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = use_cache
        h = inputs_embeds
        for layer in self.model.layers:
            out = cast("tuple[torch.Tensor, None]", layer(h))
            h = out[0]
        return SimpleNamespace(logits=self.lm_head(h), last_hidden_state=h)


class _LiveFakeViTEncoder(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        layers: list[nn.Module] = []
        for _ in range(3):
            lin = nn.Linear(8, 8)
            with torch.no_grad():
                lin.weight.normal_(0.0, 0.25, generator=gen)
                lin.bias.zero_()
            layers.append(lin)
        self.layer = nn.ModuleList(layers)


class _LiveFakeViT(nn.Module):
    def __init__(self, seed: int = 10) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=12, num_channels=3)
        self.stem = nn.Conv2d(3, 8, kernel_size=3, stride=3)
        self.encoder = _LiveFakeViTEncoder(seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.stem(pixel_values).flatten(2).transpose(1, 2)
        for blk in self.encoder.layer:
            proj = cast("torch.Tensor", blk(h))
            h = h + 0.2 * torch.tanh(proj)
        return SimpleNamespace(last_hidden_state=h)


class _LiveFakeConvNeXtEncoder(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        stages: list[nn.Module] = []
        for _ in range(3):
            conv = nn.Conv2d(8, 8, kernel_size=3, padding=1)
            with torch.no_grad():
                conv.weight.normal_(0.0, 0.25, generator=gen)
            stages.append(conv)
        self.stages = nn.ModuleList(stages)


class _LiveFakeConvNeXt(nn.Module):
    def __init__(self, seed: int = 20) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=12, num_channels=3)
        self.stem = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.encoder = _LiveFakeConvNeXtEncoder(seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.stem(pixel_values)
        for stage in self.encoder.stages:
            proj = cast("torch.Tensor", stage(h))
            h = h + 0.2 * torch.tanh(proj)
        return SimpleNamespace(last_hidden_state=h)


def test_run_batch_live_mode_executes_real_hf_studies_and_atlas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    loaded_specs: list[HFModelSpec] = []

    def _fake_model_loader(spec: HFModelSpec, *, task: str = "auto") -> nn.Module:
        _ = task
        loaded_specs.append(spec)
        if spec.repo_or_path in (DINOV2_FALLBACK_ID, DINOV3_MODEL_ID):
            return _LiveFakeViT(seed=10)
        if spec.repo_or_path == CONVNEXT_MODEL_ID:
            return _LiveFakeConvNeXt(seed=20)
        if spec.repo_or_path == QWEN_INSTRUCT_MODEL_ID:
            return _LiveFakeQwen(seed=77)
        if spec.repo_or_path == QWEN_BASE_MODEL_ID and spec.quantize_nf4:
            return _LiveFakeQwen(seed=55)
        return _LiveFakeQwen(seed=11)

    live_studies = (
        "vision-vit-vs-convnext",
        "qwen3b-base-vs-instruct",
        "qwen3b-bf16-vs-nf4",
        "qwen3b-lora-rank-sweep",
    )
    out_dir = tmp_path / "live_run"
    summary = run_batch(
        out_dir=out_dir,
        study_ids=live_studies,
        dry_run=False,
        seed=42,
        r2_prefix=None,
        allow_poweroff_fallback=False,
        model_loader=_fake_model_loader,
        probes=4,
        samples=4,
        max_layers=3,
        seq_len=3,
    )

    assert summary.dry_run is False
    assert summary.preempted is False
    assert summary.completed_studies == list(live_studies)
    assert summary.atlas_manifest_path is not None
    assert summary.atlas_manifest_path.is_file()
    assert summary.verified_checksum_count >= len(live_studies) * 5 + 1

    vision_report = read_report_parquet(
        out_dir / "reports" / "vision-vit-vs-convnext" / "layers.parquet"
    )
    assert vision_report.provenance.engine == "continuous"
    assert vision_report.max_msa_distance() > 0.0

    instruct_report = read_report_parquet(
        out_dir / "reports" / "qwen3b-base-vs-instruct" / "layers.parquet"
    )
    assert instruct_report.provenance.engine == "statistical"
    assert instruct_report.max_msa_distance() > 0.0

    nf4_report = read_report_parquet(out_dir / "reports" / "qwen3b-bf16-vs-nf4" / "layers.parquet")
    assert nf4_report.provenance.engine == "statistical"
    assert nf4_report.provenance.ad_backend == "central_fd"
    assert all(layer.ad_backend == "central_fd" for layer in nf4_report.layers)

    lora_report = read_report_parquet(
        out_dir / "reports" / "qwen3b-lora-rank-sweep" / "layers.parquet"
    )
    assert lora_report.provenance.engine == "statistical"
    assert lora_report.max_msa_distance() > 0.0
    assert any(spec.quantize_nf4 for spec in loaded_specs)


def test_upload_dir_to_hf_forwards_path_in_repo_and_ignore_patterns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_uploads: list[dict[str, object]] = []

    class _FakeApi:
        def upload_folder(self, **kwargs: object) -> str:
            recorded_uploads.append(kwargs)
            return "commit-123"

    real_import = importlib.import_module

    def _fake_api(**_kw: object) -> _FakeApi:
        return _FakeApi()

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "huggingface_hub":
            return SimpleNamespace(HfApi=_fake_api)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    study_dir = tmp_path / "study"
    study_dir.mkdir()
    (study_dir / "layers.parquet").write_bytes(b"PAR1")
    (study_dir / ".completed.json").write_text("{}", encoding="utf-8")

    dry_msg = upload_dir_to_hf(
        study_dir,
        "org/dataset",
        path_in_repo="reports/study-1",
        ignore_patterns=[".completed.json"],
        dry_run=True,
    )
    assert "1 file(s)" in dry_msg
    assert "hf://datasets/org/dataset/reports/study-1" in dry_msg

    live_msg = upload_dir_to_hf(
        study_dir,
        "org/dataset",
        path_in_repo="reports/study-1",
        ignore_patterns=[".completed.json"],
        dry_run=False,
    )
    assert "1 file(s)" in live_msg
    assert len(recorded_uploads) == 1
    assert recorded_uploads[0]["path_in_repo"] == "reports/study-1"
    assert recorded_uploads[0]["ignore_patterns"] == [".completed.json"]
