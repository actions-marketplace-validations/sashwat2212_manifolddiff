"""Pydantic v2 Artifact Schema v1.0 for ManifoldDiff reports and Atlas manifests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from manifolddiff import __version__

SCHEMA_VERSION: Final[str] = "1.0.0"

EngineName = Literal["auto", "continuous", "statistical"]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _empty_samples() -> list[SampleMetricsRecord]:
    return []


class _StrictSchemaModel(BaseModel):
    """Base strict Pydantic v2 model forbidding extras and NaN/Inf floats."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )


class ProvenanceMetadata(_StrictSchemaModel):
    """Immutable provenance header embedded in every ManifoldDiff artifact."""

    schema_version: str = Field(default=SCHEMA_VERSION)
    manifolddiff_version: str = Field(default=__version__, min_length=1)
    git_sha: str = Field(default="unknown", min_length=1)
    pytorch_version: str = Field(min_length=1)
    triton_version: str | None = None
    device: str = Field(min_length=1)
    dtype: str = Field(min_length=1)
    seed: int = Field(ge=0)
    engine: EngineName
    ad_backend: str = Field(min_length=1)
    damping_eps: float = Field(gt=0.0)
    probe_count: int = Field(ge=1)
    sample_count: int = Field(ge=1)
    model_a_id: str = Field(min_length=1)
    model_a_revision: str = Field(default="main", min_length=1)
    model_b_id: str = Field(min_length=1)
    model_b_revision: str = Field(default="main", min_length=1)
    model_a_sha256: str | None = None
    model_b_sha256: str | None = None
    created_at_utc: str = Field(default_factory=_utc_now_iso, min_length=1)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            msg = f"Unsupported schema_version {value!r}; expected {SCHEMA_VERSION!r}."
            raise ValueError(msg)
        return value

    @field_validator("created_at_utc")
    @classmethod
    def _validate_created_at_utc(cls, value: str) -> str:
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            msg = f"created_at_utc must be a valid ISO-8601 timestamp, got {value!r}."
            raise ValueError(msg) from exc
        return value


class LayerMetricsRecord(_StrictSchemaModel):
    """Per-layer geometric diff record matching layers.parquet Schema v1.0."""

    study_id: str = Field(min_length=1)
    layer_idx: int = Field(ge=0)
    layer_name: str = Field(min_length=1)
    msa_distance: float = Field(ge=0.0, le=1.0)
    msa_similarity: float = Field(ge=0.0, le=1.0)
    msa_ci_low: float = Field(ge=0.0, le=1.0)
    msa_ci_high: float = Field(ge=0.0, le=1.0)
    hilbert_distance: float = Field(ge=0.0)
    cka_linear: float = Field(ge=0.0, le=1.0)
    cka_rbf: float = Field(ge=0.0, le=1.0)
    rsa_spearman: float = Field(ge=-1.0, le=1.0)
    divergence_gap: float = Field(ge=-1.0, le=1.0)
    airm_distance: float = Field(ge=0.0)
    log_euclid_distance: float = Field(ge=0.0)
    bures_w_distance: float = Field(ge=0.0)
    cond_a: float = Field(ge=0.0)
    cond_b: float = Field(ge=0.0)
    logdet_a: float
    logdet_b: float
    eff_rank_a: float = Field(ge=0.0)
    eff_rank_b: float = Field(ge=0.0)
    top_gen_eigvals: list[float]
    ad_backend: str = Field(min_length=1)
    degenerate_flag: bool = False

    @field_validator("top_gen_eigvals")
    @classmethod
    def _validate_non_negative_eigvals(cls, values: list[float]) -> list[float]:
        for eigval in values:
            if eigval < 0.0:
                msg = f"top_gen_eigvals must be non-negative, got {eigval}."
                raise ValueError(msg)
        return values

    @model_validator(mode="after")
    def _validate_ci_bounds(self) -> LayerMetricsRecord:
        if self.msa_ci_low > self.msa_ci_high:
            msg = f"msa_ci_low ({self.msa_ci_low}) must be <= msa_ci_high ({self.msa_ci_high})."
            raise ValueError(msg)
        return self


class SampleMetricsRecord(_StrictSchemaModel):
    """Per-sample, per-layer geometric diff record for samples.parquet."""

    study_id: str = Field(min_length=1)
    sample_idx: int = Field(ge=0)
    layer_idx: int = Field(ge=0)
    layer_name: str = Field(min_length=1)
    msa_distance: float = Field(ge=0.0, le=1.0)
    msa_similarity: float = Field(ge=0.0, le=1.0)
    hilbert_distance: float = Field(ge=0.0)
    cond_a: float = Field(ge=0.0)
    cond_b: float = Field(ge=0.0)
    degenerate_flag: bool = False


class DiffReport(_StrictSchemaModel):
    """Complete ManifoldDiff study report with provenance, layers, and samples."""

    study_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    provenance: ProvenanceMetadata
    layers: list[LayerMetricsRecord] = Field(min_length=1)
    samples: list[SampleMetricsRecord] = Field(default_factory=_empty_samples)

    @model_validator(mode="after")
    def _validate_study_id_consistency(self) -> DiffReport:
        for layer in self.layers:
            if layer.study_id != self.study_id:
                msg = (
                    f"Layer {layer.layer_name!r} study_id {layer.study_id!r} "
                    f"does not match report study_id {self.study_id!r}."
                )
                raise ValueError(msg)
        for sample in self.samples:
            if sample.study_id != self.study_id:
                msg = (
                    f"Sample idx={sample.sample_idx} study_id {sample.study_id!r} "
                    f"does not match report study_id {self.study_id!r}."
                )
                raise ValueError(msg)
        return self

    def max_msa_distance(self) -> float:
        """Return the maximum per-layer MSA distance."""
        return max(layer.msa_distance for layer in self.layers)

    def mean_msa_distance(self) -> float:
        """Return the arithmetic mean per-layer MSA distance."""
        return sum(layer.msa_distance for layer in self.layers) / len(self.layers)

    def mean_msa_similarity(self) -> float:
        """Return the arithmetic mean per-layer MSA similarity."""
        return sum(layer.msa_similarity for layer in self.layers) / len(self.layers)

    def mean_cka_linear(self) -> float:
        """Return the arithmetic mean per-layer Linear CKA."""
        return sum(layer.cka_linear for layer in self.layers) / len(self.layers)

    def max_divergence_gap(self) -> float:
        """Return the maximum CKA-vs-MSA divergence gap across layers."""
        return max(layer.divergence_gap for layer in self.layers)

    def top_distorted_layers(self, count: int = 5) -> list[LayerMetricsRecord]:
        """Return the top `count` layers sorted by descending `msa_distance`."""
        ordered = sorted(
            self.layers,
            key=lambda rec: (-rec.msa_distance, rec.layer_idx),
        )
        return ordered[:count]

    def summary_dict(self) -> dict[str, object]:
        """Return a compact Tier-0 JSON-serializable summary payload."""
        ordered_layers = sorted(self.layers, key=lambda rec: rec.layer_idx)
        return {
            "schema_version": SCHEMA_VERSION,
            "study_id": self.study_id,
            "title": self.title,
            "description": self.description,
            "provenance": self.provenance.model_dump(mode="json"),
            "metrics_summary": {
                "layer_count": len(self.layers),
                "sample_count": len(self.samples),
                "max_msa_distance": self.max_msa_distance(),
                "mean_msa_distance": self.mean_msa_distance(),
                "mean_msa_similarity": self.mean_msa_similarity(),
                "mean_cka_linear": self.mean_cka_linear(),
                "max_divergence_gap": self.max_divergence_gap(),
                "top_distorted_layer_names": [
                    rec.layer_name for rec in self.top_distorted_layers(count=5)
                ],
            },
            "layers": [rec.model_dump(mode="json") for rec in ordered_layers],
        }


class AtlasStudyEntry(_StrictSchemaModel):
    """Single study entry inside an Atlas root manifest.json."""

    study_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str = ""
    layer_count: int = Field(ge=1)
    sample_count: int = Field(ge=0)
    max_msa_distance: float = Field(ge=0.0, le=1.0)
    mean_msa_distance: float = Field(ge=0.0, le=1.0)
    max_divergence_gap: float = Field(ge=-1.0, le=1.0)
    summary_path: str = Field(min_length=1)
    mesh_path: str = Field(min_length=1)
    layers_parquet_path: str = Field(min_length=1)
    samples_parquet_path: str = Field(min_length=1)
    checksums_path: str = Field(min_length=1)
    provenance: ProvenanceMetadata


class AtlasManifest(_StrictSchemaModel):
    """Root manifest.json contract for a static-web Model Geometry Atlas bundle."""

    schema_version: str = Field(default=SCHEMA_VERSION)
    generated_at_utc: str = Field(default_factory=_utc_now_iso, min_length=1)
    study_count: int = Field(ge=0)
    studies: list[AtlasStudyEntry]

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            msg = f"Unsupported schema_version {value!r}; expected {SCHEMA_VERSION!r}."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_study_count(self) -> AtlasManifest:
        if self.study_count != len(self.studies):
            msg = f"study_count ({self.study_count}) must equal len(studies) ({len(self.studies)})."
            raise ValueError(msg)
        return self
