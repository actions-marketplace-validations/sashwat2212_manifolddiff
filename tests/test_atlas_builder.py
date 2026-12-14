from __future__ import annotations

import hashlib
import json
import struct
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from manifolddiff.cli import app
from manifolddiff.io.atlas_builder import (
    MAX_STATIC_ASSET_BYTES,
    MESH_MAGIC,
    MESH_VERSION,
    AssetSizeLimitError,
    build_atlas_bundle,
    pack_mesh_bin,
    unpack_mesh_bin,
)
from manifolddiff.io.parquet_io import write_report_parquet
from manifolddiff.io.schema import (
    SCHEMA_VERSION,
    AtlasManifest,
    DiffReport,
    LayerMetricsRecord,
    ProvenanceMetadata,
    SampleMetricsRecord,
)

if TYPE_CHECKING:
    from pathlib import Path

_runner = CliRunner()


def _build_sample_report(study_id: str, max_dist: float) -> DiffReport:
    prov = ProvenanceMetadata(
        schema_version=SCHEMA_VERSION,
        manifolddiff_version="0.1.0",
        git_sha="310f642",
        pytorch_version="2.6.0",
        triton_version=None,
        device="cpu",
        dtype="float32",
        seed=42,
        engine="statistical",
        ad_backend="central_fd",
        damping_eps=1e-5,
        probe_count=16,
        sample_count=4,
        model_a_id="Qwen/Qwen2.5-3B",
        model_a_revision="main",
        model_b_id="Qwen/Qwen2.5-3B-NF4",
        model_b_revision="main",
        created_at_utc="2026-12-14T00:00:00+00:00",
    )
    layers = [
        LayerMetricsRecord(
            study_id=study_id,
            layer_idx=0,
            layer_name="model.layers.0",
            msa_distance=0.10,
            msa_similarity=0.90,
            msa_ci_low=0.08,
            msa_ci_high=0.12,
            hilbert_distance=0.22,
            cka_linear=0.99,
            cka_rbf=0.98,
            rsa_spearman=0.95,
            divergence_gap=0.09,
            airm_distance=0.15,
            log_euclid_distance=0.14,
            bures_w_distance=0.11,
            cond_a=10.0,
            cond_b=11.0,
            logdet_a=-1.0,
            logdet_b=-1.2,
            eff_rank_a=14.0,
            eff_rank_b=13.5,
            top_gen_eigvals=[4.0, 2.0, 1.0],
            ad_backend="central_fd",
            degenerate_flag=False,
        ),
        LayerMetricsRecord(
            study_id=study_id,
            layer_idx=1,
            layer_name="model.layers.1",
            msa_distance=max_dist,
            msa_similarity=round(1.0 - max_dist, 6),
            msa_ci_low=max(0.0, max_dist - 0.04),
            msa_ci_high=min(1.0, max_dist + 0.04),
            hilbert_distance=1.20,
            cka_linear=0.96,
            cka_rbf=0.95,
            rsa_spearman=0.92,
            divergence_gap=round(0.96 - (1.0 - max_dist), 6),
            airm_distance=0.65,
            log_euclid_distance=0.60,
            bures_w_distance=0.45,
            cond_a=12.0,
            cond_b=24.0,
            logdet_a=-2.0,
            logdet_b=-3.5,
            eff_rank_a=13.0,
            eff_rank_b=8.5,
            top_gen_eigvals=[10.0, 5.0],
            ad_backend="central_fd",
            degenerate_flag=False,
        ),
    ]
    samples = [
        SampleMetricsRecord(
            study_id=study_id,
            sample_idx=0,
            layer_idx=0,
            layer_name="model.layers.0",
            msa_distance=0.10,
            msa_similarity=0.90,
            hilbert_distance=0.22,
            cond_a=10.0,
            cond_b=11.0,
            degenerate_flag=False,
        )
    ]
    return DiffReport(
        study_id=study_id,
        title=f"Study {study_id}",
        description="Flagship comparison",
        provenance=prov,
        layers=layers,
        samples=samples,
    )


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


def test_pack_mesh_bin_deterministic_layout_and_normalization() -> None:
    report = _build_sample_report("mesh-study", max_dist=0.52)
    packed_a = pack_mesh_bin(report.layers)
    packed_b = pack_mesh_bin(list(reversed(report.layers)))
    assert packed_a == packed_b

    magic, version, n_layers, n_modes = struct.unpack_from("<4sIII", packed_a, 0)
    assert magic == MESH_MAGIC == b"MDIF"
    assert version == MESH_VERSION == 1
    assert n_layers == 2
    assert n_modes == 3
    expected_len = 16 + (3 * n_layers + n_layers * n_modes) * 4
    assert len(packed_a) == expected_len

    unpacked = unpack_mesh_bin(packed_a)
    assert unpacked["n_layers"] == 2
    assert unpacked["n_modes"] == 3
    assert unpacked["msa_distance"] == pytest.approx([0.10, 0.52], abs=1e-5)
    assert unpacked["cka_linear"] == pytest.approx([0.99, 0.96], abs=1e-5)
    # Row 0: [4, 2, 1] -> [1.0, 0.5, 0.25]; Row 1: [10, 5, 0] -> [1.0, 0.5, 0.0]
    assert unpacked["eigvals_grid"][0] == pytest.approx([1.0, 0.5, 0.25], abs=1e-5)
    assert unpacked["eigvals_grid"][1] == pytest.approx([1.0, 0.5, 0.0], abs=1e-5)


def test_pack_and_unpack_mesh_bin_edge_cases() -> None:
    report = _build_sample_report("empty-eig", max_dist=0.2)
    layer_empty = report.layers[1].model_copy(update={"top_gen_eigvals": []})
    packed = pack_mesh_bin([report.layers[0], layer_empty])
    unpacked = unpack_mesh_bin(packed)
    assert unpacked["eigvals_grid"][1] == [0.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="too short"):
        unpack_mesh_bin(b"short")
    with pytest.raises(ValueError, match="magic"):
        unpack_mesh_bin(struct.pack("<4sIII", b"NOPE", 1, 0, 0))
    with pytest.raises(ValueError, match="version"):
        unpack_mesh_bin(struct.pack("<4sIII", b"MDIF", 99, 0, 0))
    with pytest.raises(ValueError, match="byte length mismatch"):
        unpack_mesh_bin(struct.pack("<4sIII", b"MDIF", 1, 2, 2))


def test_build_atlas_bundle_and_verify_checksums(tmp_path: Path) -> None:
    rep1_dir = tmp_path / "inputs" / "s1"
    rep2_dir = tmp_path / "inputs" / "s2"
    write_report_parquet(_build_sample_report("study-b", max_dist=0.45), rep1_dir)
    write_report_parquet(_build_sample_report("study-a", max_dist=0.25), rep2_dir)

    atlas_out = tmp_path / "atlas"
    manifest = build_atlas_bundle([rep1_dir, rep2_dir], atlas_out)

    assert MAX_STATIC_ASSET_BYTES == 20 * 1024 * 1024
    assert manifest.study_count == 2
    # Deterministic sorted order by study_id
    assert [s.study_id for s in manifest.studies] == ["study-a", "study-b"]

    manifest_file = atlas_out / "manifest.json"
    assert manifest_file.is_file()
    parsed_manifest = AtlasManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    assert parsed_manifest == manifest

    for study_id in ("study-a", "study-b"):
        study_dir = atlas_out / study_id
        for fname in (
            "summary.json",
            "mesh.bin",
            "layers.parquet",
            "samples.parquet",
            "SHA256SUMS.txt",
        ):
            assert (study_dir / fname).is_file()
        checked_study = _verify_sha256sums(study_dir / "SHA256SUMS.txt", study_dir)
        assert checked_study == 4

    root_sums = atlas_out / "SHA256SUMS.txt"
    assert root_sums.is_file()
    checked_root = _verify_sha256sums(root_sums, atlas_out)
    # manifest.json + 2 studies * 5 files each (including study SHA256SUMS.txt)
    assert checked_root >= 9


def test_build_atlas_bundle_validation_errors(tmp_path: Path) -> None:
    rep_dir = tmp_path / "inputs" / "s1"
    write_report_parquet(_build_sample_report("study-big", max_dist=0.4), rep_dir)

    with pytest.raises(AssetSizeLimitError):
        build_atlas_bundle([rep_dir], tmp_path / "atlas_too_small", max_bytes=128)
    with pytest.raises(ValueError, match="at least one"):
        build_atlas_bundle([], tmp_path / "atlas_empty")
    with pytest.raises(ValueError, match="positive"):
        build_atlas_bundle([rep_dir], tmp_path / "atlas_zero", max_bytes=0)
    with pytest.raises(FileNotFoundError, match=r"layers\.parquet"):
        build_atlas_bundle([tmp_path / "inputs"], tmp_path / "atlas_missing")
    with pytest.raises(ValueError, match="Duplicate study_id"):
        build_atlas_bundle([rep_dir, rep_dir], tmp_path / "atlas_dup")


def test_build_atlas_bundle_rejects_path_traversal_study_id(tmp_path: Path) -> None:
    rep_dir = tmp_path / "inputs" / "evil"
    write_report_parquet(_build_sample_report("../escape", max_dist=0.3), rep_dir)

    with pytest.raises(ValueError, match="study_id"):
        build_atlas_bundle([rep_dir], tmp_path / "atlas_escape")


def test_cli_atlas_build_success_and_size_limit_failure(tmp_path: Path) -> None:
    rep_dir = tmp_path / "inputs" / "s1"
    write_report_parquet(_build_sample_report("cli-study", max_dist=0.33), rep_dir)

    atlas_out = tmp_path / "cli_atlas"
    res = _runner.invoke(app, ["atlas", "build", str(rep_dir), "--out", str(atlas_out)])
    assert res.exit_code == 0
    manifest_data = json.loads((atlas_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["study_count"] == 1
    assert manifest_data["studies"][0]["study_id"] == "cli-study"

    res_fail = _runner.invoke(
        app,
        ["atlas", "build", str(rep_dir), "--out", str(tmp_path / "cli_fail"), "--max-bytes", "64"],
    )
    assert res_fail.exit_code == 1
