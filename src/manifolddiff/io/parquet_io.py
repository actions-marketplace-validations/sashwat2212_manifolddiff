"""Uncompressed Parquet + Tier-0 JSON serialization for ManifoldDiff Schema v1.0."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final, Protocol, cast

import pyarrow as pa
import pyarrow.parquet as pq

from manifolddiff.io.schema import (
    SCHEMA_VERSION,
    DiffReport,
    LayerMetricsRecord,
    ProvenanceMetadata,
    SampleMetricsRecord,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

PROVENANCE_META_KEY: Final[bytes] = b"manifolddiff_provenance_json"
REPORT_META_KEY: Final[bytes] = b"manifolddiff_report_meta_json"
SCHEMA_VERSION_META_KEY: Final[bytes] = b"manifolddiff_schema_version"


class _ArrowDataType(Protocol):
    """Minimal structural protocol for PyArrow DataType objects."""


class _ArrowField(Protocol):
    """Minimal structural protocol for PyArrow Field objects."""


class ArrowSchema(Protocol):
    """Minimal structural protocol for PyArrow Schema objects."""

    @property
    def metadata(self) -> dict[bytes, bytes] | None:
        """Schema key-value metadata mapping."""
        ...

    def with_metadata(self, metadata: dict[bytes, bytes]) -> ArrowSchema:
        """Return a new schema with replaced metadata."""
        ...


class _ArrowTable(Protocol):
    """Minimal structural protocol for PyArrow Table objects."""

    @property
    def schema(self) -> ArrowSchema:
        """Table Arrow schema."""
        ...

    def to_pylist(self) -> list[dict[str, object]]:
        """Convert table rows to a list of Python dicts."""
        ...


class _ArrowTableFactory(Protocol):
    """Minimal structural protocol for ``pyarrow.Table`` constructors."""

    def from_pylist(
        self,
        mapping: Sequence[dict[str, object]],
        schema: ArrowSchema | None = None,
    ) -> _ArrowTable:
        """Build an Arrow table from Python row dicts."""
        ...


class _PyArrowModule(Protocol):
    """Minimal structural protocol for the untyped ``pyarrow`` module."""

    Table: _ArrowTableFactory

    def schema(self, fields: Sequence[_ArrowField]) -> ArrowSchema:
        """Create an Arrow schema."""
        ...

    def field(
        self,
        name: str,
        data_type: _ArrowDataType,
        *,
        nullable: bool = True,
    ) -> _ArrowField:
        """Create an Arrow field."""
        ...

    def string(self) -> _ArrowDataType:
        """Return Arrow UTF-8 string type."""
        ...

    def int32(self) -> _ArrowDataType:
        """Return Arrow int32 type."""
        ...

    def float64(self) -> _ArrowDataType:
        """Return Arrow float64 type."""
        ...

    def bool_(self) -> _ArrowDataType:
        """Return Arrow boolean type."""
        ...

    def list_(self, value_type: _ArrowDataType) -> _ArrowDataType:
        """Return Arrow list type."""
        ...


class _PyArrowParquetModule(Protocol):
    """Minimal structural protocol for the untyped ``pyarrow.parquet`` module."""

    def write_table(
        self,
        table: _ArrowTable,
        where: Path,
        *,
        compression: str = "NONE",
    ) -> None:
        """Write an Arrow table to Parquet."""
        ...

    def read_table(self, source: Path) -> _ArrowTable:
        """Read a Parquet file into an Arrow table."""
        ...


_pa: Final[_PyArrowModule] = cast("_PyArrowModule", pa)
_pq: Final[_PyArrowParquetModule] = cast("_PyArrowParquetModule", pq)

LAYERS_ARROW_SCHEMA: Final[ArrowSchema] = _pa.schema(
    [
        _pa.field("study_id", _pa.string(), nullable=False),
        _pa.field("layer_idx", _pa.int32(), nullable=False),
        _pa.field("layer_name", _pa.string(), nullable=False),
        _pa.field("msa_distance", _pa.float64(), nullable=False),
        _pa.field("msa_similarity", _pa.float64(), nullable=False),
        _pa.field("msa_ci_low", _pa.float64(), nullable=False),
        _pa.field("msa_ci_high", _pa.float64(), nullable=False),
        _pa.field("hilbert_distance", _pa.float64(), nullable=False),
        _pa.field("cka_linear", _pa.float64(), nullable=False),
        _pa.field("cka_rbf", _pa.float64(), nullable=False),
        _pa.field("rsa_spearman", _pa.float64(), nullable=False),
        _pa.field("divergence_gap", _pa.float64(), nullable=False),
        _pa.field("airm_distance", _pa.float64(), nullable=False),
        _pa.field("log_euclid_distance", _pa.float64(), nullable=False),
        _pa.field("bures_w_distance", _pa.float64(), nullable=False),
        _pa.field("cond_a", _pa.float64(), nullable=False),
        _pa.field("cond_b", _pa.float64(), nullable=False),
        _pa.field("logdet_a", _pa.float64(), nullable=False),
        _pa.field("logdet_b", _pa.float64(), nullable=False),
        _pa.field("eff_rank_a", _pa.float64(), nullable=False),
        _pa.field("eff_rank_b", _pa.float64(), nullable=False),
        _pa.field("top_gen_eigvals", _pa.list_(_pa.float64()), nullable=False),
        _pa.field("ad_backend", _pa.string(), nullable=False),
        _pa.field("degenerate_flag", _pa.bool_(), nullable=False),
    ]
)

SAMPLES_ARROW_SCHEMA: Final[ArrowSchema] = _pa.schema(
    [
        _pa.field("study_id", _pa.string(), nullable=False),
        _pa.field("sample_idx", _pa.int32(), nullable=False),
        _pa.field("layer_idx", _pa.int32(), nullable=False),
        _pa.field("layer_name", _pa.string(), nullable=False),
        _pa.field("msa_distance", _pa.float64(), nullable=False),
        _pa.field("msa_similarity", _pa.float64(), nullable=False),
        _pa.field("hilbert_distance", _pa.float64(), nullable=False),
        _pa.field("cond_a", _pa.float64(), nullable=False),
        _pa.field("cond_b", _pa.float64(), nullable=False),
        _pa.field("degenerate_flag", _pa.bool_(), nullable=False),
    ]
)


def _build_arrow_metadata(report: DiffReport) -> dict[bytes, bytes]:
    report_meta = {
        "study_id": report.study_id,
        "title": report.title,
        "description": report.description,
    }
    return {
        SCHEMA_VERSION_META_KEY: SCHEMA_VERSION.encode("utf-8"),
        PROVENANCE_META_KEY: report.provenance.model_dump_json().encode("utf-8"),
        REPORT_META_KEY: json.dumps(report_meta, separators=(",", ":")).encode("utf-8"),
    }


def _layers_to_table(report: DiffReport) -> _ArrowTable:
    schema_with_meta = LAYERS_ARROW_SCHEMA.with_metadata(_build_arrow_metadata(report))
    rows = [layer.model_dump(mode="python") for layer in report.layers]
    return _pa.Table.from_pylist(rows, schema=schema_with_meta)


def _samples_to_table(report: DiffReport) -> _ArrowTable:
    schema_with_meta = SAMPLES_ARROW_SCHEMA.with_metadata(_build_arrow_metadata(report))
    rows = [sample.model_dump(mode="python") for sample in report.samples]
    return _pa.Table.from_pylist(rows, schema=schema_with_meta)


def write_report_parquet(report: DiffReport, out_dir: Path) -> tuple[Path, Path, Path]:
    """Write uncompressed layers/samples Parquet files and Tier-0 summary.json.

    Parameters
    ----------
    report:
        Validated Schema v1.0 :class:`DiffReport`.
    out_dir:
        Destination directory (created if missing).

    Returns
    -------
    tuple[Path, Path, Path]
        Paths to ``(layers.parquet, samples.parquet, summary.json)``.

    """
    out_dir.mkdir(parents=True, exist_ok=True)
    layers_path = out_dir / "layers.parquet"
    samples_path = out_dir / "samples.parquet"
    summary_path = out_dir / "summary.json"

    layers_table = _layers_to_table(report)
    samples_table = _samples_to_table(report)

    _pq.write_table(layers_table, layers_path, compression="NONE")
    _pq.write_table(samples_table, samples_path, compression="NONE")

    summary_json = json.dumps(report.summary_dict(), separators=(",", ":"), sort_keys=True)
    summary_path.write_text(summary_json, encoding="utf-8")

    return layers_path, samples_path, summary_path


def _extract_report_metadata(
    schema_metadata: dict[bytes, bytes] | None,
    fallback_study_id: str,
) -> tuple[ProvenanceMetadata, str, str, str]:
    if schema_metadata is None or PROVENANCE_META_KEY not in schema_metadata:
        msg = (
            f"Parquet file is missing required Arrow metadata key "
            f"{PROVENANCE_META_KEY.decode('utf-8')!r}."
        )
        raise ValueError(msg)

    provenance = ProvenanceMetadata.model_validate_json(
        schema_metadata[PROVENANCE_META_KEY].decode("utf-8")
    )

    study_id = fallback_study_id
    title = fallback_study_id
    description = ""
    if REPORT_META_KEY in schema_metadata:
        raw_meta = cast(
            "dict[str, object]",
            json.loads(schema_metadata[REPORT_META_KEY].decode("utf-8")),
        )
        raw_study_id = raw_meta.get("study_id")
        raw_title = raw_meta.get("title")
        raw_desc = raw_meta.get("description")
        if isinstance(raw_study_id, str) and raw_study_id:
            study_id = raw_study_id
        if isinstance(raw_title, str) and raw_title:
            title = raw_title
        if isinstance(raw_desc, str):
            description = raw_desc

    return provenance, study_id, title, description


def read_report_parquet(
    layers_path: Path,
    samples_path: Path | None = None,
) -> DiffReport:
    """Read and strictly validate a ManifoldDiff report from Parquet artifacts.

    If ``samples_path`` is omitted, a sibling ``samples.parquet`` next to
    ``layers_path`` is automatically loaded when present.
    """
    layers_table = _pq.read_table(layers_path)
    layer_rows = layers_table.to_pylist()
    if not layer_rows:
        msg = f"layers.parquet at {layers_path} contains zero rows."
        raise ValueError(msg)

    layers = [LayerMetricsRecord.model_validate(row) for row in layer_rows]
    provenance, study_id, title, description = _extract_report_metadata(
        layers_table.schema.metadata,
        fallback_study_id=layers[0].study_id,
    )

    resolved_samples_path: Path | None
    if samples_path is not None:
        resolved_samples_path = samples_path
    else:
        sibling = layers_path.parent / "samples.parquet"
        resolved_samples_path = sibling if sibling.is_file() else None

    samples: list[SampleMetricsRecord] = []
    if resolved_samples_path is not None:
        samples_table = _pq.read_table(resolved_samples_path)
        sample_rows = samples_table.to_pylist()
        samples = [SampleMetricsRecord.model_validate(row) for row in sample_rows]

    return DiffReport(
        study_id=study_id,
        title=title,
        description=description,
        provenance=provenance,
        layers=layers,
        samples=samples,
    )


_SUMMARY_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "study_id",
        "title",
        "description",
        "provenance",
        "metrics_summary",
        "layers",
        "samples",
    }
)


def read_report_json(json_path: Path) -> DiffReport:
    """Read and strictly validate a ManifoldDiff report from ``summary.json`` or full JSON."""
    raw_obj: object = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict):
        msg = f"Expected JSON object in {json_path}, got {type(raw_obj).__name__}."
        raise TypeError(msg)

    raw_dict = cast("dict[str, object]", raw_obj)
    if "metrics_summary" in raw_dict or "schema_version" in raw_dict:
        unknown_keys = sorted(set(raw_dict) - _SUMMARY_ALLOWED_KEYS)
        if unknown_keys:
            msg = f"Unexpected summary JSON field(s): {', '.join(unknown_keys)}."
            raise ValueError(msg)
        schema_ver = raw_dict.get("schema_version")
        if schema_ver is not None and schema_ver != SCHEMA_VERSION:
            msg = f"Unsupported schema_version {schema_ver!r}; expected {SCHEMA_VERSION!r}."
            raise ValueError(msg)
        normalized = {
            "study_id": raw_dict.get("study_id"),
            "title": raw_dict.get("title"),
            "description": raw_dict.get("description", ""),
            "provenance": raw_dict.get("provenance"),
            "layers": raw_dict.get("layers"),
            "samples": raw_dict.get("samples", []),
        }
        return DiffReport.model_validate(normalized)

    return DiffReport.model_validate(raw_dict)
