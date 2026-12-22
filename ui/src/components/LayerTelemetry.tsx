import { useState, type RefObject } from 'react';
import { samplePaletteCss } from '../lib/colorScales';
import type { ColorPalette, StudySummary, ThemeMode } from '../types/atlas';
import { Badge } from './ui/Badge';
import { Panel } from './ui/Panel';
import { Tabs } from './ui/Tabs';

type InspectorTab = 'divergence' | 'spectrum' | 'provenance';

interface LayerTelemetryProps {
  summary: StudySummary;
  selectedLayerIdx: number;
  palette: ColorPalette;
  theme: ThemeMode;
  dualChartRef: RefObject<SVGSVGElement | null>;
  onSelectLayer: (layerIdx: number) => void;
}

const INSPECTOR_TABS = [
  { id: 'divergence' as const, label: 'Divergence' },
  { id: 'spectrum' as const, label: 'Eigen-Spectrum' },
  { id: 'provenance' as const, label: 'Provenance' },
];

export function LayerTelemetry({
  summary,
  selectedLayerIdx,
  palette,
  theme,
  dualChartRef,
  onSelectLayer,
}: LayerTelemetryProps) {
  const [activeTab, setActiveTab] = useState<InspectorTab>('divergence');

  const layers = summary.layers;
  const activeLayer = layers[selectedLayerIdx] ?? layers[0]!;
  const n = layers.length;

  // Dual-curve SVG geometry
  const w = 520;
  const h = 216;
  const padL = 42;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const xFor = (idx: number) =>
    n <= 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW;
  const yFor = (val: number) => padT + (1 - Math.min(Math.max(val, 0), 1)) * plotH;

  const ckaPath = layers
    .map((l, i) => `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(l.cka_linear).toFixed(1)}`)
    .join(' ');

  const msaSimPath = layers
    .map(
      (l, i) =>
        `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(l.msa_similarity).toFixed(1)}`,
    )
    .join(' ');

  // 95% CI ribbon around msa_similarity (= 1 - msa_distance -> [1 - ci_high, 1 - ci_low])
  const ciTop = layers.map(
    (l, i) => `${xFor(i).toFixed(1)},${yFor(1 - l.msa_ci_low).toFixed(1)}`,
  );
  const ciBot = [...layers]
    .reverse()
    .map(
      (l, revI) =>
        `${xFor(n - 1 - revI).toFixed(1)},${yFor(1 - l.msa_ci_high).toFixed(1)}`,
    );
  const ciPolygonPoints = [...ciTop, ...ciBot].join(' ');

  // Theme-resolved literal colors for standalone SVG export fidelity
  const isDark = theme === 'dark';
  const svgBg = isDark ? '#0c0c0f' : '#ffffff';
  const gridStroke = isDark ? '#232329' : '#e4e4e7';
  const axisText = isDark ? '#71717a' : '#71717a';
  const axisActiveText = isDark ? '#fafafa' : '#09090b';
  const ckaStroke = '#71717a';
  const msaStroke = isDark ? '#3b82f6' : '#2563eb';
  const pinRing = isDark ? '#fafafa' : '#09090b';

  // Eigenvalue spectrum (log10 normalized bars)
  const eigvals = activeLayer.top_gen_eigvals.slice(0, 16);
  const maxEig = Math.max(...eigvals, 1e-12);
  const minEig = Math.max(Math.min(...eigvals.filter((v) => v > 0), maxEig), 1e-12);
  const logMax = Math.log10(maxEig + 1e-12);
  const logMin = Math.log10(minEig + 1e-12);
  const logSpan = Math.max(logMax - logMin, 0.5);

  const spdRows: ReadonlyArray<{ label: string; value: string; note?: string }> = [
    {
      label: 'MSA Distance (d_SR)',
      value: activeLayer.msa_distance.toFixed(4),
      note: 'Normalized intrinsic',
    },
    {
      label: 'MSA Similarity (95% CI)',
      value: `${activeLayer.msa_similarity.toFixed(4)} [${(1 - activeLayer.msa_ci_high).toFixed(3)}, ${(1 - activeLayer.msa_ci_low).toFixed(3)}]`,
    },
    { label: 'Hilbert Distance (d_H)', value: activeLayer.hilbert_distance.toFixed(4) },
    { label: 'AIRM Distance', value: activeLayer.airm_distance.toFixed(4) },
    { label: 'Log-Euclidean Distance', value: activeLayer.log_euclid_distance.toFixed(4) },
    { label: 'Bures-Wasserstein', value: activeLayer.bures_w_distance.toFixed(4) },
    {
      label: 'Linear / RBF CKA',
      value: `${activeLayer.cka_linear.toFixed(4)} / ${activeLayer.cka_rbf.toFixed(4)}`,
    },
    { label: 'RSA Spearman ρ', value: activeLayer.rsa_spearman.toFixed(4) },
    {
      label: 'Condition κ (A / B)',
      value: `${activeLayer.cond_a.toExponential(2)} / ${activeLayer.cond_b.toExponential(2)}`,
    },
    {
      label: 'Log-Det (A / B)',
      value: `${activeLayer.logdet_a.toFixed(2)} / ${activeLayer.logdet_b.toFixed(2)}`,
    },
    {
      label: 'Effective Rank (A → B)',
      value: `${activeLayer.eff_rank_a.toFixed(2)} → ${activeLayer.eff_rank_b.toFixed(2)}`,
    },
    { label: 'AD Backend', value: activeLayer.ad_backend },
    {
      label: 'SPD Regularity',
      value: activeLayer.degenerate_flag ? 'Regularized (degenerate)' : 'Well-conditioned',
    },
  ];

  const provenanceRows: ReadonlyArray<{ key: string; value: string }> = [
    { key: 'schema_version', value: summary.provenance.schema_version },
    { key: 'manifolddiff_version', value: summary.provenance.manifolddiff_version },
    { key: 'git_sha', value: summary.provenance.git_sha },
    { key: 'pytorch_version', value: summary.provenance.pytorch_version },
    { key: 'triton_version', value: summary.provenance.triton_version ?? 'not-installed' },
    { key: 'device', value: summary.provenance.device },
    { key: 'dtype', value: summary.provenance.dtype },
    { key: 'seed', value: String(summary.provenance.seed) },
    { key: 'damping_eps', value: String(summary.provenance.damping_eps) },
    { key: 'probe_count', value: String(summary.provenance.probe_count) },
    { key: 'sample_count', value: String(summary.provenance.sample_count) },
    { key: 'engine', value: summary.provenance.engine },
    { key: 'ad_backend', value: summary.provenance.ad_backend },
    { key: 'model_a_id', value: summary.provenance.model_a_id },
    { key: 'model_b_id', value: summary.provenance.model_b_id },
    { key: 'created_at_utc', value: summary.provenance.created_at_utc },
  ];

  return (
    <Panel as="aside" aria-label="Synchronized Layer Telemetry Inspector" className="h-full">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-subtle)] pr-3">
        <Tabs
          items={INSPECTOR_TABS}
          value={activeTab}
          onChange={setActiveTab}
          ariaLabel="Telemetry inspector sections"
          className="border-b-0"
        />
        <span className="hidden font-mono text-[10px] tabular-nums text-[var(--text-muted)] sm:inline">
          {activeLayer.layer_name}
        </span>
      </div>

      {/* TAB 1: Divergence (kept mounted with hidden class so Export SVG always works) */}
      <div
        role="tabpanel"
        aria-label="Divergence telemetry"
        className={activeTab === 'divergence' ? 'flex flex-1 flex-col divide-y divide-[var(--border-subtle)]' : 'hidden'}
      >
        {/* Dual-Curve CKA vs MSA Similarity SVG */}
        <div className="p-3.5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-[var(--text-primary)]">
              Linear CKA vs. MSA Similarity (95% CI)
            </span>
            <div className="flex items-center gap-3 font-mono text-[10px] text-[var(--text-secondary)]">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-[2px] w-3 bg-[var(--signal-cka)]" />
                Linear CKA
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-[2px] w-3 bg-[var(--signal-msa)]" />
                MSA Sim (1−d_SR)
              </span>
            </div>
          </div>

          <div className="overflow-hidden rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-viewport)]">
            <svg
              ref={dualChartRef}
              viewBox={`0 0 ${w} ${h}`}
              className="h-[200px] w-full"
              role="img"
              aria-label="Dual-curve chart comparing Linear CKA and MSA similarity across network layers"
            >
              <rect x={0} y={0} width={w} height={h} fill={svgBg} />

              {/* Horizontal gridlines */}
              {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
                const y = yFor(tick);
                return (
                  <g key={`grid-${tick}`}>
                    <line
                      x1={padL}
                      y1={y}
                      x2={w - padR}
                      y2={y}
                      stroke={gridStroke}
                      strokeWidth={1}
                      strokeDasharray={tick === 0 || tick === 1 ? undefined : '2 3'}
                    />
                    <text
                      x={padL - 8}
                      y={y + 3.5}
                      textAnchor="end"
                      fill={axisText}
                      fontSize="10"
                      fontFamily="monospace"
                    >
                      {tick.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {/* Active layer vertical guideline */}
              <line
                x1={xFor(selectedLayerIdx)}
                y1={padT}
                x2={xFor(selectedLayerIdx)}
                y2={padT + plotH}
                stroke={msaStroke}
                strokeWidth={1}
                strokeDasharray="3 3"
                opacity={0.75}
              />

              {/* 95% Bootstrap CI ribbon */}
              {layers.length > 1 && (
                <polygon points={ciPolygonPoints} fill={msaStroke} opacity={isDark ? 0.16 : 0.12} />
              )}

              {/* Linear CKA line (muted slate extrinsic baseline) */}
              <path
                d={ckaPath}
                fill="none"
                stroke={ckaStroke}
                strokeWidth={1.75}
                strokeDasharray="4 3"
                strokeLinejoin="round"
              />

              {/* MSA Similarity line (intrinsic primary signal) */}
              <path
                d={msaSimPath}
                fill="none"
                stroke={msaStroke}
                strokeWidth={2.2}
                strokeLinejoin="round"
              />

              {/* Interactive clickable layer pins */}
              {layers.map((layer, idx) => {
                const cx = xFor(idx);
                const isSelected = idx === selectedLayerIdx;
                return (
                  <g
                    key={`${layer.layer_idx}-${layer.layer_name}`}
                    className="cursor-pointer"
                    onClick={() => onSelectLayer(idx)}
                  >
                    <rect
                      x={cx - 14}
                      y={padT}
                      width={28}
                      height={plotH + 22}
                      fill="transparent"
                    />
                    <circle
                      cx={cx}
                      cy={yFor(layer.cka_linear)}
                      r={isSelected ? 4 : 2.6}
                      fill={ckaStroke}
                      stroke={svgBg}
                      strokeWidth={1.2}
                    >
                      <title>{`${layer.layer_name}: Linear CKA = ${layer.cka_linear.toFixed(4)}`}</title>
                    </circle>
                    <circle
                      cx={cx}
                      cy={yFor(layer.msa_similarity)}
                      r={isSelected ? 4.8 : 3}
                      fill={msaStroke}
                      stroke={isSelected ? pinRing : svgBg}
                      strokeWidth={isSelected ? 1.5 : 1.2}
                    >
                      <title>{`${layer.layer_name}: MSA Sim = ${layer.msa_similarity.toFixed(4)} (d_SR = ${layer.msa_distance.toFixed(4)})`}</title>
                    </circle>
                    <text
                      x={cx}
                      y={h - 9}
                      textAnchor="middle"
                      fill={isSelected ? axisActiveText : axisText}
                      fontSize="10"
                      fontFamily="monospace"
                      fontWeight={isSelected ? '700' : '400'}
                    >
                      L{layer.layer_idx}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Layerwise Divergence Gap Table */}
        <div className="flex flex-1 flex-col p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-medium text-[var(--text-primary)]">
              Layerwise Blind-Spot Gap (CKA − MSA Sim)
            </span>
            <span className="font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
              Max {summary.metrics_summary.max_divergence_gap >= 0 ? '+' : ''}
              {summary.metrics_summary.max_divergence_gap.toFixed(3)}
            </span>
          </div>

          <div className="overflow-hidden rounded-[5px] border border-[var(--border-subtle)]">
            <div className="grid grid-cols-[84px_1fr_52px_52px_58px] items-center gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-2.5 py-1.5 font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
              <span>Layer</span>
              <span>Distortion</span>
              <span className="text-right">CKA</span>
              <span className="text-right">MSA</span>
              <span className="text-right">Gap</span>
            </div>

            <div className="max-h-[250px] divide-y divide-[var(--border-subtle)] overflow-y-auto">
              {layers.map((layer, idx) => {
                const isSelected = idx === selectedLayerIdx;
                const widthPct = Math.min(100, Math.max(3, Math.abs(layer.divergence_gap) * 100));
                const barColor = samplePaletteCss(
                  Math.min(1, Math.max(0, layer.msa_distance)),
                  palette,
                );
                return (
                  <button
                    key={`gap-${layer.layer_idx}-${layer.layer_name}`}
                    type="button"
                    onClick={() => onSelectLayer(idx)}
                    className={`grid w-full cursor-pointer grid-cols-[84px_1fr_52px_52px_58px] items-center gap-2 border-l-2 px-2.5 py-1.5 text-left font-mono text-[11px] tabular-nums transition-colors ${
                      isSelected
                        ? 'border-l-[var(--accent)] bg-[var(--bg-elevated)] text-[var(--text-primary)]'
                        : 'border-l-transparent bg-transparent text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <span className="truncate font-medium">{layer.layer_name}</span>
                    <div className="h-1.5 w-full overflow-hidden rounded-[2px] bg-[var(--bg-subtle)]">
                      <div
                        className="h-full transition-all"
                        style={{ width: `${widthPct}%`, backgroundColor: barColor }}
                      />
                    </div>
                    <span className="text-right text-[var(--text-muted)]">
                      {layer.cka_linear.toFixed(3)}
                    </span>
                    <span className="text-right text-[var(--text-secondary)]">
                      {layer.msa_similarity.toFixed(3)}
                    </span>
                    <span className="text-right font-medium text-[var(--text-primary)]">
                      {layer.divergence_gap >= 0 ? '+' : ''}
                      {layer.divergence_gap.toFixed(3)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* TAB 2: Eigen-Spectrum & Complete SPD Metrics Table */}
      {activeTab === 'spectrum' && (
        <div
          role="tabpanel"
          aria-label="Generalized eigenvalue spectrum and SPD metrics"
          className="flex flex-1 flex-col divide-y divide-[var(--border-subtle)]"
        >
          <div className="p-3.5">
            <div className="mb-2 flex items-center justify-between gap-2">
              <div>
                <div className="text-xs font-medium text-[var(--text-primary)]">
                  Generalized Eigenvalues (λ₁..λ{eigvals.length})
                </div>
                <div className="font-mono text-[10px] text-[var(--text-muted)]">
                  Active slice: {activeLayer.layer_name} · log₁₀ scale
                </div>
              </div>
              <Badge tone="neutral">d_H = {activeLayer.hilbert_distance.toFixed(3)}</Badge>
            </div>

            <div className="rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-viewport)] p-3">
              <div
                className="flex h-24 items-end gap-1"
                role="img"
                aria-label="Generalized eigenvalue log-scale bar spectrum"
              >
                {eigvals.map((val, idx) => {
                  const norm =
                    eigvals.length === 1
                      ? 0.85
                      : Math.min(1, Math.max(0.08, (Math.log10(val + 1e-12) - logMin) / logSpan));
                  return (
                    <div
                      key={`ev-${idx}`}
                      className="flex h-full flex-1 flex-col items-center justify-end"
                    >
                      <div
                        className="w-full rounded-t-[2px] transition-all"
                        style={{
                          height: `${Math.round(norm * 100)}%`,
                          backgroundColor: samplePaletteCss(norm, palette),
                        }}
                        title={`λ${idx + 1} = ${val.toExponential(3)}`}
                      />
                    </div>
                  );
                })}
              </div>
              <div className="mt-1.5 flex items-center justify-between font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                <span>λ₁ = {(eigvals[0] ?? 0).toExponential(2)}</span>
                <span>
                  λ{eigvals.length} = {(eigvals[eigvals.length - 1] ?? 0).toExponential(2)}
                </span>
              </div>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-3.5">
            <div className="mb-2 text-xs font-medium text-[var(--text-primary)]">
              SPD Pullback Geometry Metrics ({activeLayer.layer_name})
            </div>
            <div className="overflow-hidden rounded-[5px] border border-[var(--border-subtle)]">
              <table className="w-full border-collapse text-left font-mono text-[11px] tabular-nums">
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {spdRows.map((row) => (
                    <tr key={row.label} className="hover:bg-[var(--bg-hover)]">
                      <td className="px-2.5 py-1.5 text-[var(--text-muted)]">{row.label}</td>
                      <td className="px-2.5 py-1.5 text-right font-medium text-[var(--text-primary)]">
                        {row.value}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: Cryptographic Schema v1.0 Provenance Table */}
      {activeTab === 'provenance' && (
        <div
          role="tabpanel"
          aria-label="Artifact provenance metadata"
          className="flex flex-1 flex-col justify-between p-3.5"
        >
          <div>
            <div className="mb-2.5 flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-[var(--text-primary)]">
                Artifact Schema v{summary.provenance.schema_version} Provenance
              </span>
              <Badge tone="neutral">git:{summary.provenance.git_sha}</Badge>
            </div>

            <div className="overflow-hidden rounded-[5px] border border-[var(--border-subtle)]">
              <table className="w-full border-collapse text-left font-mono text-[11px] tabular-nums">
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {provenanceRows.map((row) => (
                    <tr key={row.key} className="hover:bg-[var(--bg-hover)]">
                      <td className="w-[44%] px-2.5 py-1.5 text-[var(--text-muted)]">{row.key}</td>
                      <td className="max-w-0 truncate px-2.5 py-1.5 text-right text-[var(--text-primary)]" title={row.value}>
                        {row.value}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <p className="mt-3 border-t border-[var(--border-subtle)] pt-2.5 font-mono text-[10px] text-[var(--text-muted)]">
            Float64 SPD eigensolver · SHA256SUMS verified at build time · Zero server invocations on read path.
          </p>
        </div>
      )}
    </Panel>
  );
}
