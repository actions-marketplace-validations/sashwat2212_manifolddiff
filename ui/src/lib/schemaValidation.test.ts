import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  buildSummaryFromParquetRows,
  validateLocalFileSize,
  validateSummaryJsonText,
} from './schemaValidation';
import {
  MAX_LOCAL_REPORT_BYTES,
  atlasManifestSchema,
  classifyStudyProvenance,
} from '../types/atlas';

describe('schemaValidation (Schema v1.0 strict Drop-Your-Own-Report checks)', () => {
  it('enforces the 50 MiB client RAM file size cap', () => {
    expect(() => validateLocalFileSize({ name: 'empty.json', size: 0 })).toThrow(/empty/i);
    expect(() =>
      validateLocalFileSize({ name: 'huge.parquet', size: MAX_LOCAL_REPORT_BYTES + 1 }),
    ).toThrow(/50 MiB/);
    expect(() => validateLocalFileSize({ name: 'ok.json', size: 1024 })).not.toThrow();
  });

  it('validates real Python-generated summary.json strictly', () => {
    const path = resolve(process.cwd(), 'public/data/qwen3b-bf16-vs-nf4/summary.json');
    const text = readFileSync(path, 'utf-8');
    const summary = validateSummaryJsonText(text);
    expect(summary.schema_version).toBe('1.0.0');
    expect(summary.study_id).toBe('qwen3b-bf16-vs-nf4');
    expect(summary.layers.length).toBe(8);
  });

  it('rejects malformed JSON and wrong schema_version', () => {
    expect(() => validateSummaryJsonText('{bad json')).toThrow(/valid JSON/i);
    expect(() =>
      validateSummaryJsonText(JSON.stringify({ schema_version: '2.0.0', study_id: 'x' })),
    ).toThrow(/Schema v1\.0\.0 validation failed/);
  });

  it('validates and builds StudySummary from DuckDB Parquet rows', () => {
    const summary = buildSummaryFromParquetRows(
      [
        {
          study_id: 'custom-run',
          layer_idx: 0,
          layer_name: 'layers.0',
          msa_distance: 0.41,
          msa_similarity: 0.59,
          msa_ci_low: 0.35,
          msa_ci_high: 0.47,
          hilbert_distance: 1.05,
          cka_linear: 0.96,
          cka_rbf: 0.93,
          rsa_spearman: 0.88,
          divergence_gap: 0.37,
          airm_distance: 1.9,
          log_euclid_distance: 1.8,
          bures_w_distance: 0.6,
          cond_a: 42,
          cond_b: 190,
          logdet_a: -8,
          logdet_b: -11,
          eff_rank_a: 9.1,
          eff_rank_b: 6.2,
          top_gen_eigvals: [3.2, 1.8, 0.9],
          ad_backend: 'central_fd',
          degenerate_flag: false,
        },
      ],
      'layers.parquet',
    );
    expect(summary.study_id).toBe('custom-run');
    expect(summary.metrics_summary.max_divergence_gap).toBeCloseTo(0.37, 5);
  });

  it('classifies honest study provenance tags across manifest studies', () => {
    const manifestPath = resolve(process.cwd(), 'public/data/manifest.json');
    const manifest = atlasManifestSchema.parse(JSON.parse(readFileSync(manifestPath, 'utf-8')));
    expect(manifest.studies.length).toBe(6);

    for (const entry of manifest.studies) {
      const kind = classifyStudyProvenance(entry.study_id, 'atlas', entry.provenance.device);
      if (kind === 'paper-repro') {
        expect(entry.title).toContain('arXiv:2603.28764');
      } else {
        expect(kind).toBe('cuda-verified');
        expect(entry.provenance.device).toMatch(/^cuda/);
      }
    }

    expect(classifyStudyProvenance('custom-cpu', 'atlas', 'cpu')).toBe('local-proxy');
    expect(classifyStudyProvenance('anything', 'local-json')).toBe('local-report');
    expect(classifyStudyProvenance('anything', 'local-parquet')).toBe('local-report');
  });
});
