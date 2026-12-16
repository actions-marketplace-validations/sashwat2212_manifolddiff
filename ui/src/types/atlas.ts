import { z } from 'zod';

export const SCHEMA_VERSION = '1.0.0' as const;
export const MAX_LOCAL_REPORT_BYTES = 50 * 1024 * 1024; // 50 MiB client RAM safety cap

export type ViewMode = 'msa' | 'cka';
export type ColorPalette = 'viridis' | 'cividis';
export type ThemeMode = 'dark' | 'light';

export type StudyProvenanceKind = 'paper-repro' | 'cuda-verified' | 'local-proxy' | 'local-report';

const PAPER_REPRO_IDS = new Set([
  'paper-repro-rich-vs-lazy',
  'paper-repro-rnn-vs-ssm',
]);

export function classifyStudyProvenance(
  studyId: string,
  source: 'atlas' | 'local-json' | 'local-parquet' = 'atlas',
  device?: string,
): StudyProvenanceKind {
  if (source !== 'atlas') return 'local-report';
  if (PAPER_REPRO_IDS.has(studyId)) return 'paper-repro';
  if (device?.toLowerCase().startsWith('cuda')) return 'cuda-verified';
  return 'local-proxy';
}

export const provenanceSchema = z.object({
  schema_version: z.literal(SCHEMA_VERSION),
  manifolddiff_version: z.string().min(1),
  git_sha: z.string().min(1),
  pytorch_version: z.string().min(1),
  triton_version: z.string().nullable().optional(),
  device: z.string().min(1),
  dtype: z.string().min(1),
  seed: z.number().int().min(0),
  engine: z.enum(['auto', 'continuous', 'statistical']),
  ad_backend: z.string().min(1),
  damping_eps: z.number().positive(),
  probe_count: z.number().int().min(1),
  sample_count: z.number().int().min(1),
  model_a_id: z.string().min(1),
  model_a_revision: z.string().min(1),
  model_b_id: z.string().min(1),
  model_b_revision: z.string().min(1),
  model_a_sha256: z.string().nullable().optional(),
  model_b_sha256: z.string().nullable().optional(),
  created_at_utc: z.string().min(1),
});

export type ProvenanceMetadata = z.infer<typeof provenanceSchema>;

export const layerMetricsSchema = z.object({
  study_id: z.string().min(1),
  layer_idx: z.number().int().min(0),
  layer_name: z.string().min(1),
  msa_distance: z.number().finite().min(0).max(1),
  msa_similarity: z.number().finite().min(0).max(1),
  msa_ci_low: z.number().finite().min(0).max(1),
  msa_ci_high: z.number().finite().min(0).max(1),
  hilbert_distance: z.number().finite().min(0),
  cka_linear: z.number().finite().min(0).max(1),
  cka_rbf: z.number().finite().min(0).max(1),
  rsa_spearman: z.number().finite().min(-1).max(1),
  divergence_gap: z.number().finite().min(-1).max(1),
  airm_distance: z.number().finite().min(0),
  log_euclid_distance: z.number().finite().min(0),
  bures_w_distance: z.number().finite().min(0),
  cond_a: z.number().finite().min(0),
  cond_b: z.number().finite().min(0),
  logdet_a: z.number().finite(),
  logdet_b: z.number().finite(),
  eff_rank_a: z.number().finite().min(0),
  eff_rank_b: z.number().finite().min(0),
  top_gen_eigvals: z.array(z.number().finite().min(0)),
  ad_backend: z.string().min(1),
  degenerate_flag: z.boolean(),
});

export type LayerMetricsRecord = z.infer<typeof layerMetricsSchema>;

export const metricsSummarySchema = z.object({
  layer_count: z.number().int().min(1),
  sample_count: z.number().int().min(0),
  max_msa_distance: z.number().finite().min(0).max(1),
  mean_msa_distance: z.number().finite().min(0).max(1),
  mean_msa_similarity: z.number().finite().min(0).max(1),
  mean_cka_linear: z.number().finite().min(0).max(1),
  max_divergence_gap: z.number().finite().min(-1).max(1),
  top_distorted_layer_names: z.array(z.string()),
});

export const studySummarySchema = z.object({
  schema_version: z.literal(SCHEMA_VERSION),
  study_id: z.string().min(1),
  title: z.string().min(1),
  description: z.string(),
  provenance: provenanceSchema,
  metrics_summary: metricsSummarySchema,
  layers: z.array(layerMetricsSchema).min(1),
});

export type StudySummary = z.infer<typeof studySummarySchema>;

export const atlasStudyEntrySchema = z.object({
  study_id: z.string().min(1),
  title: z.string().min(1),
  description: z.string(),
  layer_count: z.number().int().min(1),
  sample_count: z.number().int().min(0),
  max_msa_distance: z.number().finite().min(0).max(1),
  mean_msa_distance: z.number().finite().min(0).max(1),
  max_divergence_gap: z.number().finite().min(-1).max(1),
  summary_path: z.string().min(1),
  mesh_path: z.string().min(1),
  layers_parquet_path: z.string().min(1),
  samples_parquet_path: z.string().min(1),
  checksums_path: z.string().min(1),
  provenance: provenanceSchema,
});

export type AtlasStudyEntry = z.infer<typeof atlasStudyEntrySchema>;

export const atlasManifestSchema = z.object({
  schema_version: z.literal(SCHEMA_VERSION),
  generated_at_utc: z.string().min(1),
  study_count: z.number().int().min(0),
  studies: z.array(atlasStudyEntrySchema),
});

export type AtlasManifest = z.infer<typeof atlasManifestSchema>;

export interface UnpackedMesh {
  version: number;
  nLayers: number;
  nModes: number;
  msaDistance: Float32Array;
  ckaLinear: Float32Array;
  divergenceGap: Float32Array;
  /** Row-major Float32Array of shape [nLayers, nModes] normalized in [0, 1]. */
  eigvalsGrid: Float32Array;
}

export interface LoadedStudyData {
  source: 'atlas' | 'local-json' | 'local-parquet';
  summary: StudySummary;
  mesh: UnpackedMesh;
  layersParquetUrl?: string;
  samplesParquetUrl?: string;
  localParquetFile?: File;
}
