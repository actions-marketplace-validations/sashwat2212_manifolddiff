import { useEffect, useState } from 'react';
import { ChevronDown, ChevronUp, Cpu, Database, Download, Play } from 'lucide-react';
import { duckDbClient, type DuckDbQueryResult } from '../lib/duckdbClient';
import { downloadCsvRows } from '../lib/urlState';
import type { LoadedStudyData } from '../types/atlas';

interface SqlExplorerDrawerProps {
  study: LoadedStudyData;
}

interface PresetQuery {
  id: string;
  label: string;
  sql: string;
}

const PRESET_QUERIES: readonly PresetQuery[] = [
  {
    id: 'blind-spots',
    label: 'Top-5 CKA Blind-Spot Layers',
    sql: `SELECT layer_idx, layer_name,
  ROUND(cka_linear, 4) AS cka_linear,
  ROUND(msa_similarity, 4) AS msa_similarity,
  ROUND(msa_distance, 4) AS msa_distance,
  ROUND(divergence_gap, 4) AS divergence_gap
FROM layers
ORDER BY divergence_gap DESC
LIMIT 5;`,
  },
  {
    id: 'rank-collapse',
    label: 'Effective Rank Collapse & Conditioning',
    sql: `SELECT layer_idx, layer_name,
  ROUND(eff_rank_a, 2) AS eff_rank_a,
  ROUND(eff_rank_b, 2) AS eff_rank_b,
  ROUND(eff_rank_b - eff_rank_a, 2) AS rank_delta,
  ROUND(hilbert_distance, 3) AS hilbert_dH
FROM layers
ORDER BY ABS(eff_rank_b - eff_rank_a) DESC;`,
  },
  {
    id: 'high-cond-samples',
    label: 'High Condition-Number Samples',
    sql: `SELECT sample_idx, layer_idx, layer_name,
  ROUND(msa_distance, 4) AS msa_distance,
  ROUND(hilbert_distance, 3) AS hilbert_dH,
  ROUND(cond_a, 1) AS cond_a,
  ROUND(cond_b, 1) AS cond_b
FROM samples
ORDER BY GREATEST(cond_a, cond_b) DESC
LIMIT 15;`,
  },
  {
    id: 'spd-baselines',
    label: 'SPD Metric Baselines (MSA vs AIRM vs Bures-W)',
    sql: `SELECT layer_idx, layer_name,
  ROUND(msa_distance, 4) AS msa_dist,
  ROUND(airm_distance, 3) AS airm_dist,
  ROUND(log_euclid_distance, 3) AS log_euclid,
  ROUND(bures_w_distance, 3) AS bures_w,
  ad_backend
FROM layers
ORDER BY layer_idx ASC;`,
  },
];

export function SqlExplorerDrawer({ study }: SqlExplorerDrawerProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [sql, setSql] = useState<string>(PRESET_QUERIES[0]!.sql);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DuckDbQueryResult | null>(null);
  const [runtimeInfo, setRuntimeInfo] = useState(() => duckDbClient.getRuntimeInfo());

  const runQuery = async (queryText: string) => {
    setLoading(true);
    setError(null);
    try {
      if (study.source === 'atlas' && study.layersParquetUrl) {
        await duckDbClient.mountAtlasParquet(
          study.summary.study_id,
          study.layersParquetUrl,
          study.samplesParquetUrl,
        );
      } else if (study.source === 'local-parquet' && study.localParquetFile) {
        await duckDbClient.readLocalParquetFile(study.localParquetFile);
      } else {
        throw new Error(
          'Local JSON summary loaded without Parquet shards. Drop a layers.parquet file or select an Atlas study to query via DuckDB-WASM.',
        );
      }
      const res = await duckDbClient.runReadOnlyQuery(queryText);
      setResult(res);
      setRuntimeInfo(duckDbClient.getRuntimeInfo());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  // Only load DuckDB-WASM once the user explicitly opens the SQL Explorer drawer!
  useEffect(() => {
    if (!isOpen) return;
    if (study.source === 'local-json') {
      setResult(null);
      setError(
        'Local summary.json is rendered in zero-WASM Tier-0 mode. Drop a layers.parquet file to run SQL queries.',
      );
      return;
    }
    void runQuery(sql);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, study.summary.study_id, study.source]);

  return (
    <section
      aria-label="Tier-1 Lazy DuckDB-WASM SQL Explorer"
      className="overflow-hidden rounded-2xl border border-slate-800/90 bg-[#090f1d] shadow-xl shadow-black/30"
    >
      <button
        type="button"
        onClick={() => setIsOpen((v) => !v)}
        aria-expanded={isOpen}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition hover:bg-slate-900/70 focus-visible:outline-2 focus-visible:outline-cyan-400"
      >
        <div className="flex flex-wrap items-center gap-2.5">
          <Database className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          <span className="text-sm font-semibold text-slate-100">
            Tier-1 Deep Slice &amp; SQL Explorer (Lazy DuckDB-WASM)
          </span>
          {runtimeInfo.initialized ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[10px] text-emerald-200">
              <Cpu className="h-3 w-3" aria-hidden="true" />
              Active · {runtimeInfo.bundleType?.toUpperCase()} single-thread · memory_limit=
              {runtimeInfo.memoryLimit}
            </span>
          ) : (
            <span className="rounded-full border border-slate-700 bg-slate-900 px-2.5 py-0.5 font-mono text-[10px] text-slate-300">
              Standby · 0 bytes WASM loaded until expanded
            </span>
          )}
        </div>
        <span className="inline-flex items-center gap-1 text-xs text-cyan-300">
          {isOpen ? 'Collapse' : 'Expand SQL Engine'}
          {isOpen ? (
            <ChevronUp className="h-4 w-4" aria-hidden="true" />
          ) : (
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          )}
        </span>
      </button>

      {isOpen && (
        <div className="border-t border-slate-800/80 p-4">
          {/* Preset Query Pills */}
          <div className="mb-3 flex flex-wrap items-center gap-2">
            {PRESET_QUERIES.map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => {
                  setSql(preset.sql);
                  void runQuery(preset.sql);
                }}
                className="rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-400/60 hover:text-cyan-100"
              >
                {preset.label}
              </button>
            ))}
          </div>

          {/* Read-Only SQL Editor */}
          <div className="flex flex-col gap-2">
            <label htmlFor="duckdb-sql-input" className="sr-only">
              Read-only DuckDB SQL query
            </label>
            <textarea
              id="duckdb-sql-input"
              value={sql}
              onChange={(e) => setSql(e.target.value)}
              rows={4}
              spellCheck={false}
              className="w-full rounded-xl border border-slate-700/80 bg-[#050912] p-3 font-mono text-xs text-cyan-100 focus:border-cyan-400 focus:outline-none"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-mono text-[11px] text-slate-400">
                Available views: <code className="text-slate-200">layers</code>,{' '}
                <code className="text-slate-200">samples</code> (read-only sandbox · no COOP/COEP)
              </div>
              <div className="flex items-center gap-2">
                {result && result.rows.length > 0 && (
                  <button
                    type="button"
                    onClick={() =>
                      downloadCsvRows(
                        result.columns,
                        result.rows,
                        `manifolddiff-${study.summary.study_id}-query.csv`,
                      )
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-cyan-400/60"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    Export CSV
                  </button>
                )}
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void runQuery(sql)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-500/20 px-3.5 py-1.5 text-xs font-semibold text-cyan-50 transition hover:bg-cyan-500/30 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  {loading ? 'Running in Browser WASM…' : 'Run Read-Only SQL'}
                </button>
              </div>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="mt-3 rounded-lg border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-xs text-amber-200"
            >
              {error}
            </div>
          )}

          {result && (
            <div className="mt-3">
              <div className="mb-1.5 flex items-center justify-between font-mono text-[11px] text-slate-400">
                <span>
                  {result.rows.length} row{result.rows.length === 1 ? '' : 's'} ·{' '}
                  {result.elapsedMs.toFixed(1)} ms
                </span>
                <span>DuckDB-WASM RAM cap: {result.memoryLimit}</span>
              </div>
              <div className="max-h-72 overflow-auto rounded-xl border border-slate-800 bg-[#050912]">
                <table className="w-full border-collapse text-left font-mono text-[11px]">
                  <thead className="sticky top-0 bg-slate-900/95 text-slate-300">
                    <tr>
                      {result.columns.map((col) => (
                        <th
                          key={col}
                          className="border-b border-slate-800 px-3 py-2 font-semibold whitespace-nowrap"
                        >
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 text-slate-200">
                    {result.rows.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-slate-800/40">
                        {result.columns.map((col) => {
                          const val = row[col];
                          const display =
                            val === null || val === undefined
                              ? '—'
                              : typeof val === 'object'
                                ? JSON.stringify(val)
                                : String(val);
                          return (
                            <td key={col} className="px-3 py-1.5 whitespace-nowrap">
                              {display}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
