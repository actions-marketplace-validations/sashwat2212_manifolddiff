import type { LayerMetricsRecord, UnpackedMesh } from '../types/atlas';

export const MESH_MAGIC = 'MDIF';
export const MESH_VERSION = 1;
export const MESH_HEADER_BYTES = 16; // <4sIII: 4-byte ASCII magic + 3x uint32 little-endian

/**
 * Parse a Tier-0 `mesh.bin` buffer produced by `manifolddiff.io.atlas_builder.pack_mesh_bin`.
 *
 * Binary layout (little-endian):
 *   - Bytes 0..3:   ASCII magic `"MDIF"`
 *   - Bytes 4..7:   uint32 version (must be `1`)
 *   - Bytes 8..11:  uint32 n_layers
 *   - Bytes 12..15: uint32 n_modes
 *   - Followed by `(3 * n_layers + n_layers * n_modes)` IEEE-754 float32 values:
 *       1. `msa_distance[n_layers]`
 *       2. `cka_linear[n_layers]`
 *       3. `divergence_gap[n_layers]`
 *       4. `eigvals_grid[n_layers * n_modes]` (row-major, normalized per layer)
 */
export function parseMeshBin(buffer: ArrayBuffer): UnpackedMesh {
  if (buffer.byteLength < MESH_HEADER_BYTES) {
    throw new Error(
      `mesh.bin buffer too short (${buffer.byteLength} bytes); expected at least ${MESH_HEADER_BYTES} bytes.`,
    );
  }

  const view = new DataView(buffer);
  const magic = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3),
  );
  if (magic !== MESH_MAGIC) {
    throw new Error(`Invalid mesh.bin magic ${JSON.stringify(magic)}; expected "${MESH_MAGIC}".`);
  }

  const version = view.getUint32(4, true);
  if (version !== MESH_VERSION) {
    throw new Error(`Unsupported mesh.bin version ${version}; expected ${MESH_VERSION}.`);
  }

  const nLayers = view.getUint32(8, true);
  const nModes = view.getUint32(12, true);

  const expectedFloats = 3 * nLayers + nLayers * nModes;
  const expectedBytes = MESH_HEADER_BYTES + expectedFloats * 4;
  if (buffer.byteLength !== expectedBytes) {
    throw new Error(
      `mesh.bin byte length mismatch: got ${buffer.byteLength}, expected ${expectedBytes} (nLayers=${nLayers}, nModes=${nModes}).`,
    );
  }

  const floats = new Float32Array(expectedFloats);
  for (let i = 0; i < expectedFloats; i += 1) {
    floats[i] = view.getFloat32(MESH_HEADER_BYTES + i * 4, true);
  }

  const msaDistance = floats.slice(0, nLayers);
  const ckaLinear = floats.slice(nLayers, 2 * nLayers);
  const divergenceGap = floats.slice(2 * nLayers, 3 * nLayers);
  const eigvalsGrid = floats.slice(3 * nLayers);

  return {
    version,
    nLayers,
    nModes,
    msaDistance,
    ckaLinear,
    divergenceGap,
    eigvalsGrid,
  };
}

/**
 * Pack layer records into an identical MDIF v1 little-endian binary buffer.
 * Used for unit test round-trips and local dropped reports.
 */
export function buildMeshFromLayers(layers: readonly LayerMetricsRecord[]): UnpackedMesh {
  const ordered = [...layers].sort((a, b) => a.layer_idx - b.layer_idx);
  const nLayers = ordered.length;
  const nModes = ordered.reduce((acc, rec) => Math.max(acc, rec.top_gen_eigvals.length), 0);

  const msaDistance = new Float32Array(nLayers);
  const ckaLinear = new Float32Array(nLayers);
  const divergenceGap = new Float32Array(nLayers);
  const eigvalsGrid = new Float32Array(nLayers * nModes);

  for (let row = 0; row < nLayers; row += 1) {
    const rec = ordered[row]!;
    msaDistance[row] = rec.msa_distance;
    ckaLinear[row] = rec.cka_linear;
    divergenceGap[row] = rec.divergence_gap;

    if (nModes > 0 && rec.top_gen_eigvals.length > 0) {
      let maxEv = 0;
      for (const v of rec.top_gen_eigvals) {
        if (v > maxEv) maxEv = v;
      }
      for (let col = 0; col < rec.top_gen_eigvals.length; col += 1) {
        const val = rec.top_gen_eigvals[col] ?? 0;
        eigvalsGrid[row * nModes + col] = maxEv > 0 ? val / maxEv : 0;
      }
    }
  }

  return {
    version: MESH_VERSION,
    nLayers,
    nModes,
    msaDistance,
    ckaLinear,
    divergenceGap,
    eigvalsGrid,
  };
}

/**
 * Encode an `UnpackedMesh` to a raw MDIF v1 little-endian `ArrayBuffer`.
 */
export function encodeMeshBin(mesh: UnpackedMesh): ArrayBuffer {
  const totalFloats = 3 * mesh.nLayers + mesh.nLayers * mesh.nModes;
  const buf = new ArrayBuffer(MESH_HEADER_BYTES + totalFloats * 4);
  const view = new DataView(buf);

  for (let i = 0; i < 4; i += 1) {
    view.setUint8(i, MESH_MAGIC.charCodeAt(i));
  }
  view.setUint32(4, mesh.version, true);
  view.setUint32(8, mesh.nLayers, true);
  view.setUint32(12, mesh.nModes, true);

  let offset = MESH_HEADER_BYTES;
  const writeArr = (arr: Float32Array) => {
    for (let i = 0; i < arr.length; i += 1) {
      view.setFloat32(offset, arr[i] ?? 0, true);
      offset += 4;
    }
  };
  writeArr(mesh.msaDistance);
  writeArr(mesh.ckaLinear);
  writeArr(mesh.divergenceGap);
  writeArr(mesh.eigvalsGrid);

  return buf;
}
