import {
  MAX_LOCAL_REPORT_BYTES,
  SCHEMA_VERSION,
  layerMetricsSchema,
  studySummarySchema,
  type LayerMetricsRecord,
  type ProvenanceMetadata,
  type StudySummary,
} from '../types/atlas';

export function validateLocalFileSize(file: Pick<File, 'name' | 'size'>): void {
  if (file.size <= 0) {
    throw new Error(`File "${file.name}" is empty.`);
  }
  if (file.size > MAX_LOCAL_REPORT_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(1);
    throw new Error(
      `File "${file.name}" is ${mb} MiB, exceeding the 50 MiB client-side safety limit.`,
    );
  }
}

export function validateSummaryJsonText(jsonText: string): StudySummary {
  let raw: unknown;
  try {
    raw = JSON.parse(jsonText);
  } catch {
    throw new Error('File is not valid JSON. Expected a ManifoldDiff Schema v1.0 summary.json.');
  }

  const parsed = studySummarySchema.safeParse(raw);
  if (!parsed.success) {
    const first = parsed.error.issues[0];
    const path = first ? first.path.join('.') : 'root';
    throw new Error(
      `Schema v${SCHEMA_VERSION} validation failed at "${path}": ${first?.message ?? 'invalid format'}`,
    );
  }

  const summary = parsed.data;
  summary.layers.sort((a, b) => a.layer_idx - b.layer_idx);
  return summary;
}

/**
 * Coerce and strictly validate raw Parquet rows returned by DuckDB-WASM into a
 * Schema v1.0 `StudySummary` (100% in browser RAM, zero network calls).
 */
export function buildSummaryFromParquetRows(
  rows: readonly Record<string, unknown>[],
  fileName: string,
): StudySummary {
  if (rows.length === 0) {
    throw new Error(`Parquet file "${fileName}" contains 0 rows.`);
  }

  const layers: LayerMetricsRecord[] = [];
  for (let i = 0; i < rows.length; i += 1) {
    const r = rows[i]!;
    const rawEigvals = r['top_gen_eigvals'];
    let eigvals: number[] = [];
    if (Array.isArray(rawEigvals)) {
      eigvals = rawEigvals.map((v) => Number(v));
    } else if (rawEigvals && typeof rawEigvals === 'object' && 'toArray' in rawEigvals) {
      const arr = (rawEigvals as { toArray: () => Iterable<unknown> }).toArray();
      eigvals = Array.from(arr, (v) => Number(v));
    }

    const candidate = {
      study_id: String(r['study_id'] ?? fileName.replace(/\.parquet$/i, '')),
      layer_idx: Number(r['layer_idx']),
      layer_name: String(r['layer_name'] ?? `layer.${i}`),
      msa_distance: Number(r['msa_distance']),
      msa_similarity: Number(r['msa_similarity']),
      msa_ci_low: Number(r['msa_ci_low']),
      msa_ci_high: Number(r['msa_ci_high']),
      hilbert_distance: Number(r['hilbert_distance']),
      cka_linear: Number(r['cka_linear']),
      cka_rbf: Number(r['cka_rbf']),
      rsa_spearman: Number(r['rsa_spearman']),
      divergence_gap: Number(r['divergence_gap']),
      airm_distance: Number(r['airm_distance']),
      log_euclid_distance: Number(r['log_euclid_distance']),
      bures_w_distance: Number(r['bures_w_distance']),
      cond_a: Number(r['cond_a']),
      cond_b: Number(r['cond_b']),
      logdet_a: Number(r['logdet_a']),
      logdet_b: Number(r['logdet_b']),
      eff_rank_a: Number(r['eff_rank_a']),
      eff_rank_b: Number(r['eff_rank_b']),
      top_gen_eigvals: eigvals,
      ad_backend: String(r['ad_backend'] ?? 'unknown'),
      degenerate_flag: Boolean(r['degenerate_flag']),
    };

    const parsed = layerMetricsSchema.safeParse(candidate);
    if (!parsed.success) {
      const issue = parsed.error.issues[0];
      throw new Error(
        `Row ${i} failed Schema v${SCHEMA_VERSION} validation at "${issue?.path.join('.') ?? 'row'}": ${issue?.message ?? 'invalid value'}`,
      );
    }
    layers.push(parsed.data);
  }

  layers.sort((a, b) => a.layer_idx - b.layer_idx);
  const studyId = layers[0]!.study_id;
  const maxMsaDist = Math.max(...layers.map((l) => l.msa_distance));
  const meanMsaDist = layers.reduce((s, l) => s + l.msa_distance, 0) / layers.length;
  const meanMsaSim = layers.reduce((s, l) => s + l.msa_similarity, 0) / layers.length;
  const meanCka = layers.reduce((s, l) => s + l.cka_linear, 0) / layers.length;
  const maxGap = Math.max(...layers.map((l) => l.divergence_gap));
  const topDistorted = [...layers]
    .sort((a, b) => b.msa_distance - a.msa_distance)
    .slice(0, 5)
    .map((l) => l.layer_name);

  const provenance: ProvenanceMetadata = {
    schema_version: SCHEMA_VERSION,
    manifolddiff_version: 'local-parquet',
    git_sha: 'local-file',
    pytorch_version: 'local-report',
    triton_version: null,
    device: 'browser-ram',
    dtype: 'float64',
    seed: 0,
    engine: 'auto',
    ad_backend: layers[0]!.ad_backend,
    damping_eps: 1e-5,
    probe_count: Math.max(1, layers[0]!.top_gen_eigvals.length),
    sample_count: 1,
    model_a_id: `${studyId}:model_a`,
    model_a_revision: 'local',
    model_b_id: `${studyId}:model_b`,
    model_b_revision: 'local',
    created_at_utc: new Date().toISOString(),
  };

  return {
    schema_version: SCHEMA_VERSION,
    study_id: studyId,
    title: `Local Report · ${fileName}`,
    description:
      'Loaded 100% locally inside browser RAM via DuckDB-WASM (zero network upload).',
    provenance,
    metrics_summary: {
      layer_count: layers.length,
      sample_count: 0,
      max_msa_distance: maxMsaDist,
      mean_msa_distance: meanMsaDist,
      mean_msa_similarity: meanMsaSim,
      mean_cka_linear: meanCka,
      max_divergence_gap: maxGap,
      top_distorted_layer_names: topDistorted,
    },
    layers,
  };
}
