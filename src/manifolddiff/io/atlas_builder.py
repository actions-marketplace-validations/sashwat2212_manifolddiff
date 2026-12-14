"""Static-web Model Geometry Atlas bundle builder with 20 MiB asset cap & SHA-256 sums."""

from __future__ import annotations

import hashlib
import re
import struct
from typing import TYPE_CHECKING, Final, TypedDict

import numpy as np

from manifolddiff.io.parquet_io import read_report_parquet, write_report_parquet
from manifolddiff.io.schema import AtlasManifest, AtlasStudyEntry

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from manifolddiff.io.schema import LayerMetricsRecord

MAX_STATIC_ASSET_BYTES: Final[int] = 20 * 1024 * 1024  # 20 MiB (< 25 MiB CF Workers cap)
MESH_MAGIC: Final[bytes] = b"MDIF"
MESH_VERSION: Final[int] = 1
_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("<4sIII")
_SAFE_STUDY_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class AssetSizeLimitError(ValueError):
    """Raised when an Atlas static asset exceeds the configured byte cap."""


class UnpackedMesh(TypedDict):
    """Decoded representation of a packed ``mesh.bin`` buffer."""

    version: int
    n_layers: int
    n_modes: int
    msa_distance: list[float]
    cka_linear: list[float]
    divergence_gap: list[float]
    eigvals_grid: list[list[float]]


def _validate_study_id_slug(study_id: str) -> None:
    if not _SAFE_STUDY_ID_RE.match(study_id) or ".." in study_id:
        msg = (
            f"Invalid study_id {study_id!r} for Atlas directory name: must match "
            f"{_SAFE_STUDY_ID_RE.pattern!r} without '..' path segments."
        )
        raise ValueError(msg)


def _check_file_size(path: Path, max_bytes: int) -> None:
    size = path.stat().st_size
    if size > max_bytes:
        msg = (
            f"Static asset {path} is {size} bytes, exceeding max_bytes={max_bytes} "
            "(Cloudflare Workers Static Assets safety cap)."
        )
        raise AssetSizeLimitError(msg)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_sha256sums(base_dir: Path, files: Sequence[Path], out_file: Path) -> Path:
    entries: list[tuple[str, str]] = []
    for file_path in files:
        rel_posix = file_path.relative_to(base_dir).as_posix()
        entries.append((rel_posix, _sha256_file(file_path)))
    entries.sort(key=lambda item: item[0])
    content = "".join(f"{hex_digest}  {rel_posix}\n" for rel_posix, hex_digest in entries)
    out_file.write_text(content, encoding="utf-8")
    return out_file


def pack_mesh_bin(layers: Sequence[LayerMetricsRecord]) -> bytes:
    """Pack deterministic little-endian Float32 binary mesh buffer for Tier-0 Three.js."""
    ordered = sorted(layers, key=lambda rec: rec.layer_idx)
    n_layers = len(ordered)
    n_modes = max((len(rec.top_gen_eigvals) for rec in ordered), default=0)

    header = _HEADER_STRUCT.pack(MESH_MAGIC, MESH_VERSION, n_layers, n_modes)

    msa_arr = np.asarray([rec.msa_distance for rec in ordered], dtype="<f4")
    cka_arr = np.asarray([rec.cka_linear for rec in ordered], dtype="<f4")
    gap_arr = np.asarray([rec.divergence_gap for rec in ordered], dtype="<f4")

    grid = np.zeros((n_layers, n_modes), dtype="<f4")
    if n_modes > 0:
        for row_idx, rec in enumerate(ordered):
            eigvals = rec.top_gen_eigvals
            if not eigvals:
                continue
            max_ev = max(eigvals)
            for col_idx, val in enumerate(eigvals):
                grid[row_idx, col_idx] = float(val / max_ev) if max_ev > 0.0 else 0.0

    return b"".join(
        (
            header,
            msa_arr.tobytes(order="C"),
            cka_arr.tobytes(order="C"),
            gap_arr.tobytes(order="C"),
            grid.tobytes(order="C"),
        )
    )


def unpack_mesh_bin(data: bytes) -> UnpackedMesh:
    """Unpack and validate a ``mesh.bin`` buffer produced by :func:`pack_mesh_bin`."""
    if len(data) < _HEADER_STRUCT.size:
        msg = f"mesh.bin buffer too short ({len(data)} bytes); expected >= {_HEADER_STRUCT.size}."
        raise ValueError(msg)

    magic, version, n_layers, n_modes = _HEADER_STRUCT.unpack_from(data, 0)
    if magic != MESH_MAGIC:
        msg = f"Invalid mesh.bin magic {magic!r}; expected {MESH_MAGIC!r}."
        raise ValueError(msg)
    if version != MESH_VERSION:
        msg = f"Unsupported mesh.bin version {version}; expected {MESH_VERSION}."
        raise ValueError(msg)

    expected_floats = 3 * n_layers + n_layers * n_modes
    expected_bytes = _HEADER_STRUCT.size + expected_floats * 4
    if len(data) != expected_bytes:
        msg = f"mesh.bin byte length mismatch: got {len(data)}, expected {expected_bytes}."
        raise ValueError(msg)

    floats = np.frombuffer(data, dtype="<f4", offset=_HEADER_STRUCT.size)
    offset = 0
    msa_slice = floats[offset : offset + n_layers]
    offset += n_layers
    cka_slice = floats[offset : offset + n_layers]
    offset += n_layers
    gap_slice = floats[offset : offset + n_layers]
    offset += n_layers
    grid_slice = floats[offset:].reshape((n_layers, n_modes))

    return UnpackedMesh(
        version=int(version),
        n_layers=int(n_layers),
        n_modes=int(n_modes),
        msa_distance=[float(x) for x in msa_slice],
        cka_linear=[float(x) for x in cka_slice],
        divergence_gap=[float(x) for x in gap_slice],
        eigvals_grid=[[float(v) for v in row] for row in grid_slice],
    )


def build_atlas_bundle(
    report_dirs: Sequence[Path],
    out_dir: Path,
    *,
    max_bytes: int = MAX_STATIC_ASSET_BYTES,
) -> AtlasManifest:
    """Compile validated ManifoldDiff report directories into a static-web Atlas bundle."""
    if not report_dirs:
        msg = "report_dirs must contain at least one report directory."
        raise ValueError(msg)
    if max_bytes <= 0:
        msg = f"max_bytes must be positive, got {max_bytes}."
        raise ValueError(msg)

    out_dir.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    entries: list[AtlasStudyEntry] = []
    root_checksum_targets: list[Path] = []

    for report_dir in report_dirs:
        layers_in = report_dir / "layers.parquet"
        if not layers_in.is_file():
            msg = f"Report directory {report_dir} is missing layers.parquet."
            raise FileNotFoundError(msg)

        samples_in = report_dir / "samples.parquet"
        report = read_report_parquet(
            layers_in,
            samples_path=samples_in if samples_in.is_file() else None,
        )
        _validate_study_id_slug(report.study_id)
        if report.study_id in seen_ids:
            msg = f"Duplicate study_id {report.study_id!r} in Atlas build inputs."
            raise ValueError(msg)
        seen_ids.add(report.study_id)

        study_dir = out_dir / report.study_id
        layers_out, samples_out, summary_out = write_report_parquet(report, study_dir)
        mesh_out = study_dir / "mesh.bin"
        mesh_out.write_bytes(pack_mesh_bin(report.layers))

        study_assets = [summary_out, mesh_out, layers_out, samples_out]
        for asset in study_assets:
            _check_file_size(asset, max_bytes)

        study_sums = _write_sha256sums(study_dir, study_assets, study_dir / "SHA256SUMS.txt")
        _check_file_size(study_sums, max_bytes)
        root_checksum_targets.extend([*study_assets, study_sums])

        entries.append(
            AtlasStudyEntry(
                study_id=report.study_id,
                title=report.title,
                description=report.description,
                layer_count=len(report.layers),
                sample_count=len(report.samples),
                max_msa_distance=report.max_msa_distance(),
                mean_msa_distance=report.mean_msa_distance(),
                max_divergence_gap=report.max_divergence_gap(),
                summary_path=f"{report.study_id}/summary.json",
                mesh_path=f"{report.study_id}/mesh.bin",
                layers_parquet_path=f"{report.study_id}/layers.parquet",
                samples_parquet_path=f"{report.study_id}/samples.parquet",
                checksums_path=f"{report.study_id}/SHA256SUMS.txt",
                provenance=report.provenance,
            )
        )

    entries.sort(key=lambda item: item.study_id)
    manifest = AtlasManifest(study_count=len(entries), studies=entries)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    _check_file_size(manifest_path, max_bytes)

    root_checksum_targets.append(manifest_path)
    root_sums = _write_sha256sums(out_dir, root_checksum_targets, out_dir / "SHA256SUMS.txt")
    _check_file_size(root_sums, max_bytes)

    return manifest
