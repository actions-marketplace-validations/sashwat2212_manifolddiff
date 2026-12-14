from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from torch import nn
from typer.testing import CliRunner

from manifolddiff.api import DiffConfig, diff_modules
from manifolddiff.cli import app
from manifolddiff.io import build_atlas_bundle, read_report_parquet, write_report_parquet

if TYPE_CHECKING:
    from pathlib import Path

_runner = CliRunner()


def _make_mlp(seed: int, in_dim: int = 8, hidden_dim: int = 16) -> nn.Sequential:
    gen = torch.Generator().manual_seed(seed)
    layer1 = nn.Linear(in_dim, hidden_dim)
    layer2 = nn.Linear(hidden_dim, hidden_dim)
    with torch.no_grad():
        layer1.weight.normal_(0.0, 0.5, generator=gen)
        layer1.bias.zero_()
        layer2.weight.normal_(0.0, 0.5, generator=gen)
        layer2.bias.zero_()
    return nn.Sequential(layer1, nn.Tanh(), layer2, nn.Tanh())


def test_diff_modules_continuous_identical_and_distorted(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(7)
    model_a = _make_mlp(seed=1)
    model_same = _make_mlp(seed=1)
    model_diff = _make_mlp(seed=99)
    inputs = torch.randn(10, 8, generator=gen)

    cfg = DiffConfig(
        engine="continuous",
        probes=6,
        seed=42,
        study_id="mlp-continuous",
        title="MLP Continuous Test",
        bootstrap_resamples=100,
    )

    same_report = diff_modules(
        model_a,
        model_same,
        inputs,
        layer_names=["0", "2"],
        config=cfg,
    )
    assert len(same_report.layers) == 2
    assert len(same_report.samples) == 20
    for rec in same_report.layers:
        assert rec.msa_distance == pytest.approx(0.0, abs=1e-6)
        assert rec.msa_similarity == pytest.approx(1.0, abs=1e-6)
        assert rec.cka_linear == pytest.approx(1.0, abs=1e-5)

    diff_report = diff_modules(
        model_a,
        model_diff,
        inputs,
        layer_names=["0", "2"],
        config=cfg,
    )
    assert diff_report.max_msa_distance() > 0.1
    layers_path, samples_path, summary_path = write_report_parquet(diff_report, tmp_path / "rep")
    assert summary_path.exists()
    reloaded = read_report_parquet(layers_path, samples_path)
    assert reloaded.study_id == "mlp-continuous"
    assert len(reloaded.layers) == 2

    manifest = build_atlas_bundle([tmp_path / "rep"], tmp_path / "atlas")
    assert manifest.study_count == 1


def test_diff_modules_statistical_fisher_rao_with_quantized_dispatch() -> None:
    gen = torch.Generator().manual_seed(11)
    model_a = _make_mlp(seed=3, in_dim=6, hidden_dim=10)
    model_b = _make_mlp(seed=4, in_dim=6, hidden_dim=10)
    lm_head_a = torch.randn(64, 10, generator=gen)
    lm_head_b = torch.randn(64, 10, generator=gen)
    inputs = torch.randn(6, 6, generator=gen)

    cfg = DiffConfig(
        engine="statistical",
        probes=4,
        seed=123,
        study_id="stat-quant-test",
        chunk_size=32,
        bootstrap_resamples=50,
    )

    report = diff_modules(
        model_a,
        model_b,
        inputs,
        layer_names=["2"],
        config=cfg,
        lm_head_a=lm_head_a,
        lm_head_b=lm_head_b,
        is_quantized_b=True,
    )
    assert len(report.layers) == 1
    assert report.layers[0].ad_backend == "central_fd"
    assert 0.0 < report.layers[0].msa_distance <= 1.0
    assert report.provenance.engine == "statistical"


def test_cli_diff_demo_study_and_ci_gate(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo-report"
    result = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--probes",
            "4",
            "--samples",
            "8",
            "--out",
            str(out_dir),
            "--html",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "layers.parquet").exists()
    assert (out_dir / "samples.parquet").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "report.html").exists()

    gate_fail = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--probes",
            "4",
            "--samples",
            "8",
            "--out",
            str(tmp_path / "gate-fail"),
            "--fail-on-msa-distance",
            "0.01",
        ],
    )
    assert gate_fail.exit_code == 2

    ssm_res = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rnn-vs-ssm",
            "--probes",
            "4",
            "--samples",
            "6",
            "--out",
            str(tmp_path / "rnn-ssm"),
        ],
    )
    assert ssm_res.exit_code == 0, ssm_res.output
    assert (tmp_path / "rnn-ssm" / "layers.parquet").exists()
