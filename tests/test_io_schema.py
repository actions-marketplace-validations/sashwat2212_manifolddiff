from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Protocol, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from manifolddiff.cli import app
from manifolddiff.io.html_report import render_html_report, write_html_report
from manifolddiff.io.parquet_io import (
    LAYERS_ARROW_SCHEMA,
    read_report_parquet,
    write_report_parquet,
)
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


class _ColumnMetaProto(Protocol):
    @property
    def compression(self) -> str: ...


class _RowGroupMetaProto(Protocol):
    @property
    def num_columns(self) -> int: ...

    def column(self, idx: int) -> _ColumnMetaProto: ...


class _FileMetaProto(Protocol):
    def row_group(self, idx: int) -> _RowGroupMetaProto: ...


class _ArrowSchemaMetaProto(Protocol):
    @property
    def metadata(self) -> dict[bytes, bytes] | None: ...


class _ParquetFileProto(Protocol):
    @property
    def metadata(self) -> _FileMetaProto | None: ...

    @property
    def num_row_groups(self) -> int: ...

    @property
    def schema_arrow(self) -> _ArrowSchemaMetaProto: ...


def _open_parquet_file(path: Path) -> _ParquetFileProto:
    return cast("_ParquetFileProto", pq.ParquetFile(path))


def _make_provenance(**overrides: object) -> ProvenanceMetadata:
    data: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "manifolddiff_version": "0.1.0",
        "git_sha": "310f642",
        "pytorch_version": "2.6.0",
        "triton_version": None,
        "device": "cpu",
        "dtype": "float32",
        "seed": 42,
        "engine": "continuous",
        "ad_backend": "exact_dual_jvp",
        "damping_eps": 1e-5,
        "probe_count": 16,
        "sample_count": 8,
        "model_a_id": "org/model-a",
        "model_a_revision": "main",
        "model_b_id": "org/model-b",
        "model_b_revision": "rev1",
        "created_at_utc": "2026-12-14T00:00:00+00:00",
    }
    data.update(overrides)
    return ProvenanceMetadata.model_validate(data)


def _make_layer(
    *,
    study_id: str = "study-alpha",
    layer_idx: int = 0,
    layer_name: str = "model.layers.0",
    msa_distance: float = 0.25,
    cka_linear: float = 0.96,
) -> LayerMetricsRecord:
    msa_sim = round(1.0 - msa_distance, 6)
    return LayerMetricsRecord(
        study_id=study_id,
        layer_idx=layer_idx,
        layer_name=layer_name,
        msa_distance=msa_distance,
        msa_similarity=msa_sim,
        msa_ci_low=max(0.0, msa_distance - 0.03),
        msa_ci_high=min(1.0, msa_distance + 0.03),
        hilbert_distance=0.58,
        cka_linear=cka_linear,
        cka_rbf=0.94,
        rsa_spearman=0.91,
        divergence_gap=round(cka_linear - msa_sim, 6),
        airm_distance=0.42,
        log_euclid_distance=0.39,
        bures_w_distance=0.28,
        cond_a=12.5,
        cond_b=18.2,
        logdet_a=-4.2,
        logdet_b=-5.1,
        eff_rank_a=11.3,
        eff_rank_b=9.7,
        top_gen_eigvals=[2.4, 1.8, 1.2, 0.9],
        ad_backend="exact_dual_jvp",
        degenerate_flag=False,
    )


def _make_sample(
    *,
    study_id: str = "study-alpha",
    sample_idx: int = 0,
    layer_idx: int = 0,
    layer_name: str = "model.layers.0",
    msa_distance: float = 0.24,
) -> SampleMetricsRecord:
    return SampleMetricsRecord(
        study_id=study_id,
        sample_idx=sample_idx,
        layer_idx=layer_idx,
        layer_name=layer_name,
        msa_distance=msa_distance,
        msa_similarity=round(1.0 - msa_distance, 6),
        hilbert_distance=0.55,
        cond_a=12.1,
        cond_b=17.9,
        degenerate_flag=False,
    )


def _make_report(study_id: str = "study-alpha") -> DiffReport:
    return DiffReport(
        study_id=study_id,
        title="Qwen2.5-3B BF16 vs NF4",
        description="Intrinsic curvature comparison across transformer blocks.",
        provenance=_make_provenance(),
        layers=[
            _make_layer(
                study_id=study_id,
                layer_idx=0,
                layer_name="model.layers.0",
                msa_distance=0.12,
                cka_linear=0.98,
            ),
            _make_layer(
                study_id=study_id,
                layer_idx=1,
                layer_name="model.layers.1",
                msa_distance=0.48,
                cka_linear=0.95,
            ),
            _make_layer(
                study_id=study_id,
                layer_idx=2,
                layer_name="model.layers.2",
                msa_distance=0.31,
                cka_linear=0.97,
            ),
        ],
        samples=[
            _make_sample(study_id=study_id, sample_idx=0, layer_idx=0),
            _make_sample(
                study_id=study_id,
                sample_idx=1,
                layer_idx=1,
                layer_name="model.layers.1",
                msa_distance=0.50,
            ),
        ],
    )


def test_schema_version_constant() -> None:
    assert SCHEMA_VERSION == "1.0.0"


@pytest.mark.parametrize("bad_distance", [-0.01, 1.01, float("nan"), float("inf")])
def test_layer_metrics_rejects_out_of_range_msa_distance(bad_distance: float) -> None:
    with pytest.raises(ValidationError):
        _make_layer(msa_distance=bad_distance)


@pytest.mark.parametrize("bad_similarity", [-0.1, 1.5])
def test_layer_metrics_rejects_out_of_range_msa_similarity(bad_similarity: float) -> None:
    layer_data = _make_layer().model_dump()
    layer_data["msa_similarity"] = bad_similarity
    with pytest.raises(ValidationError):
        LayerMetricsRecord.model_validate(layer_data)


def test_layer_metrics_rejects_inverted_ci_bounds_and_negative_eigvals() -> None:
    layer_data = _make_layer().model_dump()
    layer_data["msa_ci_low"] = 0.6
    layer_data["msa_ci_high"] = 0.4
    with pytest.raises(ValidationError):
        LayerMetricsRecord.model_validate(layer_data)

    bad_eig = _make_layer().model_dump()
    bad_eig["top_gen_eigvals"] = [1.0, -0.5]
    with pytest.raises(ValidationError):
        LayerMetricsRecord.model_validate(bad_eig)


def test_provenance_and_manifest_validation_errors() -> None:
    with pytest.raises(ValidationError):
        _make_provenance(schema_version="2.0.0")
    with pytest.raises(ValidationError):
        _make_provenance(created_at_utc="not-a-timestamp")
    with pytest.raises(ValidationError):
        AtlasManifest(schema_version="2.0.0", study_count=0, studies=[])
    with pytest.raises(ValidationError):
        AtlasManifest(study_count=1, studies=[])


def test_diff_report_rejects_mismatched_study_ids() -> None:
    with pytest.raises(ValidationError):
        DiffReport(
            study_id="study-alpha",
            title="Mismatch",
            provenance=_make_provenance(),
            layers=[_make_layer(study_id="study-beta")],
            samples=[],
        )
    with pytest.raises(ValidationError):
        DiffReport(
            study_id="study-alpha",
            title="Sample Mismatch",
            provenance=_make_provenance(),
            layers=[_make_layer(study_id="study-alpha")],
            samples=[_make_sample(study_id="study-beta")],
        )


def test_parquet_roundtrip_uncompressed_and_metadata(tmp_path: Path) -> None:
    report = _make_report()
    layers_path, samples_path, summary_path = write_report_parquet(report, tmp_path / "out")

    assert layers_path.name == "layers.parquet"
    assert samples_path.name == "samples.parquet"
    assert summary_path.name == "summary.json"
    assert summary_path.stat().st_size < 150 * 1024

    for pq_path in (layers_path, samples_path):
        pf = _open_parquet_file(pq_path)
        assert pf.metadata is not None
        for rg_idx in range(pf.num_row_groups):
            rg = pf.metadata.row_group(rg_idx)
            for col_idx in range(rg.num_columns):
                assert rg.column(col_idx).compression == "UNCOMPRESSED"
        schema_meta = pf.schema_arrow.metadata
        assert schema_meta is not None
        assert b"manifolddiff_provenance_json" in schema_meta

    loaded = read_report_parquet(layers_path, samples_path)
    assert loaded == report

    loaded_auto_samples = read_report_parquet(layers_path)
    assert loaded_auto_samples == report

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["study_id"] == report.study_id
    assert len(summary["layers"]) == 3


def test_parquet_roundtrip_empty_samples(tmp_path: Path) -> None:
    report = _make_report().model_copy(update={"samples": []})
    layers_path, samples_path, _ = write_report_parquet(report, tmp_path / "empty_samples")
    loaded = read_report_parquet(layers_path, samples_path)
    assert loaded.samples == []
    assert len(loaded.layers) == 3


class _ArrowTableCtorProto(Protocol):
    def from_pylist(
        self,
        mapping: list[dict[str, object]],
        schema: object = None,
    ) -> object: ...


class _PaModuleProto(Protocol):
    Table: _ArrowTableCtorProto


class _PqWriteProto(Protocol):
    def write_table(self, table: object, where: Path, *, compression: str = "NONE") -> None: ...


def test_parquet_read_rejects_empty_table_and_missing_metadata(tmp_path: Path) -> None:
    table_cls = cast("_PaModuleProto", pa).Table
    pq_writer = cast("_PqWriteProto", pq)

    empty_path = tmp_path / "empty_layers.parquet"
    empty_table = table_cls.from_pylist([], schema=LAYERS_ARROW_SCHEMA)
    pq_writer.write_table(empty_table, empty_path, compression="NONE")
    with pytest.raises(ValueError, match="zero rows"):
        read_report_parquet(empty_path)

    no_meta_path = tmp_path / "no_meta.parquet"
    row = _make_layer().model_dump(mode="python")
    no_meta_table = table_cls.from_pylist([row], schema=LAYERS_ARROW_SCHEMA)
    pq_writer.write_table(no_meta_table, no_meta_path, compression="NONE")
    with pytest.raises(ValueError, match="manifolddiff_provenance_json"):
        read_report_parquet(no_meta_path)


def test_html_report_escapes_xss_and_has_no_external_cdns(tmp_path: Path) -> None:
    xss_payload = '<script>alert("xss")</script>'
    evil_layer = '<img src=x onerror="alert(1)">'
    report = DiffReport(
        study_id=xss_payload,
        title=f"Report {xss_payload}",
        description=f"Desc {evil_layer}",
        provenance=_make_provenance(model_a_id=xss_payload),
        layers=[
            _make_layer(
                study_id=xss_payload,
                layer_idx=0,
                layer_name=evil_layer,
                msa_distance=0.35,
            )
        ],
        samples=[],
    )
    html_text = render_html_report(report)

    assert "<script>alert" not in html_text
    assert 'onerror="alert(1)"' not in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html_text
    assert "<svg" in html_text
    assert "<style>" in html_text

    # Zero external CDN script/link tags
    assert re.search(r"<(?:script|link)\b[^>]+https?://", html_text, flags=re.IGNORECASE) is None

    out_html = write_html_report(report, tmp_path / "nested" / "report.html")
    assert out_html.is_file()
    assert out_html.read_text(encoding="utf-8") == html_text


def test_cli_inspect_table_json_and_exit_gate(tmp_path: Path) -> None:
    report = _make_report()
    layers_path, _, _ = write_report_parquet(report, tmp_path / "rep")

    res_table = _runner.invoke(app, ["inspect", str(layers_path), "--top", "2"])
    assert res_table.exit_code == 0
    assert "model.layers.1" in res_table.stdout

    res_json = _runner.invoke(app, ["inspect", str(layers_path), "--top", "2", "--json"])
    assert res_json.exit_code == 0
    parsed = json.loads(res_json.stdout)
    assert parsed["study_id"] == report.study_id
    assert len(parsed["layers"]) == 2
    assert parsed["layers"][0]["layer_name"] == "model.layers.1"

    # Below threshold -> exit 0
    res_pass = _runner.invoke(app, ["inspect", str(layers_path), "--fail-on-msa-distance", "0.60"])
    assert res_pass.exit_code == 0

    # Exceeds threshold (max is 0.48 > 0.40) -> exit 2
    res_fail = _runner.invoke(app, ["inspect", str(layers_path), "--fail-on-msa-distance", "0.40"])
    assert res_fail.exit_code == 2


def test_cli_export_json_and_html(tmp_path: Path) -> None:
    report = _make_report()
    layers_path, _, _ = write_report_parquet(report, tmp_path / "rep")

    json_out = tmp_path / "exported" / "report.json"
    res_json = _runner.invoke(
        app,
        ["export", str(layers_path), "--format", "json", "--out", str(json_out)],
    )
    assert res_json.exit_code == 0
    assert DiffReport.model_validate_json(json_out.read_text(encoding="utf-8")) == report

    html_out = tmp_path / "exported" / "report.html"
    res_html = _runner.invoke(
        app,
        ["export", str(layers_path), "--format", "html", "--out", str(html_out)],
    )
    assert res_html.exit_code == 0
    html_content = html_out.read_text(encoding="utf-8")
    assert "<svg" in html_content
    assert report.title in html_content
