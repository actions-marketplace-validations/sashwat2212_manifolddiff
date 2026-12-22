"""Artifact schema, Parquet/HTML/Atlas serialization, and safe checkpoint loading."""

from __future__ import annotations

from manifolddiff.io.atlas_builder import (
    MAX_STATIC_ASSET_BYTES,
    MESH_MAGIC,
    MESH_VERSION,
    AssetSizeLimitError,
    UnpackedMesh,
    build_atlas_bundle,
    pack_mesh_bin,
    unpack_mesh_bin,
)
from manifolddiff.io.html_report import render_html_report, write_html_report
from manifolddiff.io.parquet_io import (
    LAYERS_ARROW_SCHEMA,
    SAMPLES_ARROW_SCHEMA,
    read_report_json,
    read_report_parquet,
    write_report_parquet,
)
from manifolddiff.io.safe_loader import (
    SAFETENSORS_SUFFIXES,
    UNSAFE_PICKLE_SUFFIXES,
    SafeLoadPolicy,
    UnsafeCheckpointError,
    hf_load_kwargs,
    safe_load_state_dict,
    validate_checkpoint_path,
)
from manifolddiff.io.schema import (
    SCHEMA_VERSION,
    AtlasManifest,
    AtlasStudyEntry,
    DiffReport,
    LayerMetricsRecord,
    ProvenanceMetadata,
    SampleMetricsRecord,
)

__all__ = [
    "LAYERS_ARROW_SCHEMA",
    "MAX_STATIC_ASSET_BYTES",
    "MESH_MAGIC",
    "MESH_VERSION",
    "SAFETENSORS_SUFFIXES",
    "SAMPLES_ARROW_SCHEMA",
    "SCHEMA_VERSION",
    "UNSAFE_PICKLE_SUFFIXES",
    "AssetSizeLimitError",
    "AtlasManifest",
    "AtlasStudyEntry",
    "DiffReport",
    "LayerMetricsRecord",
    "ProvenanceMetadata",
    "SafeLoadPolicy",
    "SampleMetricsRecord",
    "UnpackedMesh",
    "UnsafeCheckpointError",
    "build_atlas_bundle",
    "hf_load_kwargs",
    "pack_mesh_bin",
    "read_report_json",
    "read_report_parquet",
    "render_html_report",
    "safe_load_state_dict",
    "unpack_mesh_bin",
    "validate_checkpoint_path",
    "write_html_report",
    "write_report_parquet",
]
