import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  MESH_HEADER_BYTES,
  MESH_VERSION,
  buildMeshFromLayers,
  encodeMeshBin,
  parseMeshBin,
} from './meshParser';
import type { LayerMetricsRecord } from '../types/atlas';

function makeLayer(idx: number, msaDist: number, cka: number, eigvals: number[]): LayerMetricsRecord {
  return {
    study_id: 'unit-test-study',
    layer_idx: idx,
    layer_name: `layers.${idx}`,
    msa_distance: msaDist,
    msa_similarity: 1 - msaDist,
    msa_ci_low: Math.max(0, msaDist - 0.05),
    msa_ci_high: Math.min(1, msaDist + 0.05),
    hilbert_distance: 1.5,
    cka_linear: cka,
    cka_rbf: cka - 0.02,
    rsa_spearman: 0.8,
    divergence_gap: cka - (1 - msaDist),
    airm_distance: 2.1,
    log_euclid_distance: 2.0,
    bures_w_distance: 0.7,
    cond_a: 120,
    cond_b: 450,
    logdet_a: -10,
    logdet_b: -12,
    eff_rank_a: 8.2,
    eff_rank_b: 5.4,
    top_gen_eigvals: eigvals,
    ad_backend: 'central_fd',
    degenerate_flag: false,
  };
}

describe('parseMeshBin (MDIF v1 binary layout)', () => {
  it('round-trips synthetic layers matching atlas_builder.py layout', () => {
    const layers = [
      makeLayer(0, 0.25, 0.96, [4.0, 2.0, 1.0]),
      makeLayer(1, 0.62, 0.94, [10.0, 5.0, 2.5]),
    ];

    const built = buildMeshFromLayers(layers);
    const encoded = encodeMeshBin(built);
    expect(encoded.byteLength).toBe(MESH_HEADER_BYTES + (3 * 2 + 2 * 3) * 4);

    const parsed = parseMeshBin(encoded);
    expect(parsed.version).toBe(MESH_VERSION);
    expect(parsed.nLayers).toBe(2);
    expect(parsed.nModes).toBe(3);

    expect(parsed.msaDistance[0]).toBeCloseTo(0.25, 5);
    expect(parsed.msaDistance[1]).toBeCloseTo(0.62, 5);
    expect(parsed.ckaLinear[0]).toBeCloseTo(0.96, 5);
    expect(parsed.ckaLinear[1]).toBeCloseTo(0.94, 5);
    expect(parsed.divergenceGap[1]).toBeCloseTo(0.94 - 0.38, 5);
    expect(parsed.eigvalsGrid[0]).toBeCloseTo(1.0, 5);
    expect(parsed.eigvalsGrid[1]).toBeCloseTo(0.5, 5);
    expect(parsed.eigvalsGrid[2]).toBeCloseTo(0.25, 5);
    expect(parsed.eigvalsGrid[3]).toBeCloseTo(1.0, 5);
    expect(parsed.eigvalsGrid[4]).toBeCloseTo(0.5, 5);
    expect(parsed.eigvalsGrid[5]).toBeCloseTo(0.25, 5);
  });

  it('rejects buffers shorter than header, bad magic, bad version, or truncated body', () => {
    expect(() => parseMeshBin(new ArrayBuffer(8))).toThrow(/too short/i);

    const badMagic = new ArrayBuffer(16);
    new Uint8Array(badMagic).set([66, 65, 68, 33]);
    expect(() => parseMeshBin(badMagic)).toThrow(/magic/i);

    const badVersion = new ArrayBuffer(16);
    const view = new DataView(badVersion);
    new Uint8Array(badVersion).set([77, 68, 73, 70]); // MDIF
    view.setUint32(4, 99, true);
    expect(() => parseMeshBin(badVersion)).toThrow(/version/i);

    const truncated = new ArrayBuffer(20);
    const tv = new DataView(truncated);
    new Uint8Array(truncated).set([77, 68, 73, 70]);
    tv.setUint32(4, 1, true);
    tv.setUint32(8, 4, true);
    tv.setUint32(12, 8, true);
    expect(() => parseMeshBin(truncated)).toThrow(/mismatch/i);
  });

  it('parses real Python-generated mesh.bin from ui/public/data/qwen3b-bf16-vs-nf4', () => {
    const meshPath = resolve(process.cwd(), 'public/data/qwen3b-bf16-vs-nf4/mesh.bin');
    const nodeBuf = readFileSync(meshPath);
    const arrayBuf = nodeBuf.buffer.slice(nodeBuf.byteOffset, nodeBuf.byteOffset + nodeBuf.byteLength);

    const parsed = parseMeshBin(arrayBuf);
    expect(parsed.version).toBe(1);
    expect(parsed.nLayers).toBe(8);
    expect(parsed.nModes).toBeGreaterThanOrEqual(8);
    for (let i = 0; i < parsed.nLayers; i += 1) {
      expect(parsed.msaDistance[i]).toBeGreaterThanOrEqual(0);
      expect(parsed.msaDistance[i]).toBeLessThanOrEqual(1);
      expect(parsed.ckaLinear[i]).toBeGreaterThanOrEqual(0);
      expect(parsed.ckaLinear[i]).toBeLessThanOrEqual(1);
    }
  });
});
