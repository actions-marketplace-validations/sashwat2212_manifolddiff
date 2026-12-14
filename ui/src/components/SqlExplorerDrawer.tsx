import { useEffect, useState } from 'react';
import { ChevronDown, ChevronUp, Cpu, Database, Download, Play } from 'lucide-react';
import { duckDbClient, type DuckDbQueryResult } from '../lib/duckdbClient';
import { downloadCsvRows } from '../lib/urlState';
import type { LoadedStudyData } from '../types/atlas';
import { Badge } from './ui/Badge';
import { Button } from './ui/Button';
import { Panel } from './ui/Panel';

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
    <Panel as="section" aria-label="Tier-1 Lazy DuckDB-WASM SQL Explorer">
      <button
        type="button"
        onClick={() => setIsOpen((v) => !v)}
        aria-expanded={isOpen}
        className="flex w-full cursor-pointer items-center justify-between gap-3 bg-[var(--bg-subtle)] px-3.5 py-2.5 text-left transition-colors hover:bg-[var(--bg-hover)] focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[var(--accent)]"
      >
        <div className="flex flex-wrap items-center gap-2">
          <Database className="h-3.5 w-3.5 text-[var(--text-secondary)]" aria-hidden="true" />
          <span className="text-xs font-semibold text-[var(--text-primary)]">
            Tier-1 SQL Explorer (Lazy DuckDB-WASM)
          </span>
          {runtimeInfo.initialized ? (
            <Badge tone="success">
              <Cpu className="h-2.5 w-2.5" aria-hidden="true" />
              Active · {runtimeInfo.bundleType?.toUpperCase()} · cap={runtimeInfo.memoryLimit}
            </Badge>
          ) : (
            <Badge tone="neutral">Standby · 0 bytes WASM loaded until expanded</Badge>
          )}
        </div>
        <span className="inline-flex items-center gap-1 font-mono text-[11px] text-[var(--text-secondary)]">
          {isOpen ? 'Collapse' : 'Expand'}
          {isOpen ? (
            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
          )}
        </span>
      </button>

      {isOpen && (
        <div className="border-t border-[var(--border-subtle)] p-3.5">
          {/* Preset Query Buttons */}
          <div className="mb-3 flex flex-wrap items-center gap-1.5">
            {PRESET_QUERIES.map((preset) => (
              <Button
                key={preset.id}
                variant="secondary"
                size="sm"
                active={sql.trim() === preset.sql.trim()}
                onClick={() => {
                  setSql(preset.sql);
                  void runQuery(preset.sql);
                }}
              >
                {preset.label}
              </Button>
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
              className="w-full rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-viewport)] p-3 font-mono text-xs text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="font-mono text-[11px] text-[var(--text-muted)]">
                Views: <code className="text-[var(--text-secondary)]">layers</code>,{' '}
                <code className="text-[var(--text-secondary)]">samples</code> · read-only browser
                sandbox (no COOP/COEP)
              </div>
              <div className="flex items-center gap-2">
                {result && result.rows.length > 0 && (
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() =>
                      downloadCsvRows(
                        result.columns,
                        result.rows,
                        `manifolddiff-${study.summary.study_id}-query.csv`,
                      )
                    }
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    Export CSV
                  </Button>
                )}
                <Button
                  variant="primary"
                  size="sm"
                  disabled={loading}
                  onClick={() => void runQuery(sql)}
                >
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  {loading ? 'Executing…' : 'Run SQL'}
                </Button>
              </div>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="mt-3 rounded-[5px] border border-[var(--signal-warn-border)] bg-[var(--signal-warn-bg)] px-3 py-2 text-xs text-[var(--signal-warn-text)]"
            >
              {error}
            </div>
          )}

          {result && (
            <div className="mt-3">
              <div className="mb-1.5 flex items-center justify-between font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                <span>
                  {result.rows.length} row{result.rows.length === 1 ? '' : 's'} ·{' '}
                  {result.elapsedMs.toFixed(1)} ms
                </span>
                <span>RAM cap: {result.memoryLimit}</span>
              </div>
              <div className="max-h-72 overflow-auto rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-viewport)]">
                <table className="w-full border-collapse text-left font-mono text-[11px] tabular-nums">
                  <thead className="sticky top-0 bg-[var(--bg-subtle)] text-[var(--text-secondary)]">
                    <tr>
                      {result.columns.map((col) => (
                        <th
                          key={col}
                          className="border-b border-[var(--border-subtle)] px-3 py-2 font-semibold whitespace-nowrap"
                        >
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)] text-[var(--text-primary)]">
                    {result.rows.map((row, rIdx) => (
                      <tr key={rIdx} className="hover:bg-[var(--bg-hover)]">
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
    </Panel>
  );
}
