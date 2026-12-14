import { useRef, useState } from 'react';
import { Check, Copy, Download, Info, Layers, Shield } from 'lucide-react';
import { samplePaletteCss } from '../lib/colorScales';
import { downloadSvgElement } from '../lib/urlState';
import type { ColorPalette, StudySummary } from '../types/atlas';

interface LayerTelemetryProps {
  summary: StudySummary;
  selectedLayerIdx: number;
  palette: ColorPalette;
  permalink: string;
  onSelectLayer: (layerIdx: number) => void;
}

export function LayerTelemetry({
  summary,
  selectedLayerIdx,
  palette,
  permalink,
  onSelectLayer,
}: LayerTelemetryProps) {
  const dualChartRef = useRef<SVGSVGElement | null>(null);
  const [copied, setCopied] = useState(false);

  const layers = summary.layers;
  const activeLayer = layers[selectedLayerIdx] ?? layers[0]!;
  const n = layers.length;

  // Dual-curve SVG dimensions
  const w = 520;
  const h = 210;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 30;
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

  const handleCopyPermalink = async () => {
    try {
      await navigator.clipboard.writeText(permalink);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback prompt if clipboard API blocked
      window.prompt('Copy Atlas permalink:', permalink);
    }
  };

  const handleDownloadSvg = () => {
    if (!dualChartRef.current) return;
    downloadSvgElement(
      dualChartRef.current,
      `manifolddiff-${summary.study_id}-cka-vs-msa.svg`,
    );
  };

  // Eigenvalue spectrum (log10 normalized bars)
  const eigvals = activeLayer.top_gen_eigvals.slice(0, 16);
  const maxEig = Math.max(...eigvals, 1e-12);
  const minEig = Math.max(Math.min(...eigvals.filter((v) => v > 0), maxEig), 1e-12);
  const logMax = Math.log10(maxEig + 1e-12);
  const logMin = Math.log10(minEig + 1e-12);
  const logSpan = Math.max(logMax - logMin, 0.5);

  return (
    <aside
      aria-label="Synchronized Layerwise Telemetry"
      className="flex flex-col gap-3 rounded-2xl border border-slate-800/90 bg-[#090f1d] p-4 shadow-2xl shadow-black/40"
    >
      {/* Top Action Row */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">{summary.title}</h2>
          <p className="mt-0.5 text-xs leading-relaxed text-slate-400">
            {summary.description}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={handleCopyPermalink}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-100"
          >
            {copied ? (
              <Check className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
            ) : (
              <Copy className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            {copied ? 'Copied' : 'Copy Permalink'}
          </button>
          <button
            type="button"
            onClick={handleDownloadSvg}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-900 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition hover:border-cyan-500/50 hover:text-cyan-100"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Download SVG
          </button>
        </div>
      </div>

      {/* Dual-Curve CKA vs MSA Similarity SVG Chart */}
      <div className="rounded-xl border border-slate-800/80 bg-[#050912] p-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="font-medium text-slate-200">
            Layerwise CKA vs. MSA Similarity (95% Bootstrap CI)
          </span>
          <div className="flex items-center gap-3 font-mono text-[10px]">
            <span className="inline-flex items-center gap-1 text-emerald-300">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              Linear CKA
            </span>
            <span className="inline-flex items-center gap-1 text-cyan-300">
              <span className="h-2 w-2 rounded-full bg-cyan-400" />
              MSA Sim (1−d_SR)
            </span>
          </div>
        </div>

        <svg
          ref={dualChartRef}
          viewBox={`0 0 ${w} ${h}`}
          className="h-[195px] w-full"
          role="img"
          aria-label="Dual-curve chart comparing Linear CKA and MSA similarity across network layers"
        >
          <rect x={0} y={0} width={w} height={h} fill="#050912" rx={6} />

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
                  stroke="#1e293b"
                  strokeWidth={1}
                  strokeDasharray={tick === 0 || tick === 1 ? undefined : '3 3'}
                />
                <text
                  x={padL - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fill="#94a3b8"
                  fontSize="10"
                  fontFamily="monospace"
                >
                  {tick.toFixed(2)}
                </text>
              </g>
            );
          })}

          {/* Selected layer vertical highlight */}
          <line
            x1={xFor(selectedLayerIdx)}
            y1={padT}
            x2={xFor(selectedLayerIdx)}
            y2={padT + plotH}
            stroke="#22d3ee"
            strokeWidth={1.5}
            strokeDasharray="4 3"
            opacity={0.75}
          />

          {/* 95% Bootstrap CI ribbon */}
          {layers.length > 1 && (
            <polygon points={ciPolygonPoints} fill="#22d3ee" opacity={0.16} />
          )}

          {/* Linear CKA line (extrinsic) */}
          <path
            d={ckaPath}
            fill="none"
            stroke="#34d399"
            strokeWidth={2.2}
            strokeLinejoin="round"
          />

          {/* MSA Similarity line (intrinsic) */}
          <path
            d={msaSimPath}
            fill="none"
            stroke="#22d3ee"
            strokeWidth={2.4}
            strokeLinejoin="round"
          />

          {/* Interactive clickable layer pins */}
          {layers.map((layer, idx) => {
            const cx = xFor(idx);
            const isSelected = idx === selectedLayerIdx;
            return (
              <g
                key={layer.layer_name}
                className="cursor-pointer"
                onClick={() => onSelectLayer(idx)}
              >
                {/* Invisible wider hit column */}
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
                  r={isSelected ? 5 : 3.2}
                  fill="#34d399"
                  stroke="#050912"
                  strokeWidth={1.2}
                >
                  <title>{`${layer.layer_name}: Linear CKA = ${layer.cka_linear.toFixed(4)}`}</title>
                </circle>
                <circle
                  cx={cx}
                  cy={yFor(layer.msa_similarity)}
                  r={isSelected ? 5.5 : 3.5}
                  fill="#22d3ee"
                  stroke={isSelected ? '#f8fafc' : '#050912'}
                  strokeWidth={isSelected ? 1.8 : 1.2}
                >
                  <title>{`${layer.layer_name}: MSA Similarity = ${layer.msa_similarity.toFixed(4)} (d_SR = ${layer.msa_distance.toFixed(4)})`}</title>
                </circle>
                <text
                  x={cx}
                  y={h - 9}
                  textAnchor="middle"
                  fill={isSelected ? '#38bdf8' : '#94a3b8'}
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

      {/* Divergence Gap Bars (CKA Blind-Spot Signal) */}
      <div className="rounded-xl border border-slate-800/80 bg-[#050912] p-3">
        <div className="mb-2 flex items-center justify-between text-[11px]">
          <span className="font-medium text-slate-200">
            CKA-vs-MSA Divergence Gap (CKA − MSA Sim)
          </span>
          <span className="font-mono text-[10px] text-amber-300">
            Max Gap: {summary.metrics_summary.max_divergence_gap >= 0 ? '+' : ''}
            {summary.metrics_summary.max_divergence_gap.toFixed(3)}
          </span>
        </div>
        <div className="grid grid-cols-1 gap-1.5">
          {layers.map((layer, idx) => {
            const isSelected = idx === selectedLayerIdx;
            const widthPct = Math.min(100, Math.max(2, Math.abs(layer.divergence_gap) * 100));
            const barColor = samplePaletteCss(
              Math.min(1, Math.max(0, layer.msa_distance)),
              palette,
            );
            return (
              <button
                key={`gap-${layer.layer_name}`}
                type="button"
                onClick={() => onSelectLayer(idx)}
                className={`flex items-center gap-2 rounded-md px-2 py-1 text-left font-mono text-[11px] transition ${
                  isSelected
                    ? 'bg-cyan-500/15 ring-1 ring-cyan-400/50'
                    : 'hover:bg-slate-800/60'
                }`}
              >
                <span className="w-16 shrink-0 truncate text-slate-300">
                  {layer.layer_name}
                </span>
                <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-800/90">
                  <div
                    className="h-full rounded-full transition-all"
                    style={{ width: `${widthPct}%`, backgroundColor: barColor }}
                  />
                </div>
                <span className="w-14 shrink-0 text-right text-slate-200">
                  {layer.divergence_gap >= 0 ? '+' : ''}
                  {layer.divergence_gap.toFixed(3)}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Top-16 Generalized Eigenvalue Spectrum (Selected Layer) */}
      <div className="rounded-xl border border-slate-800/80 bg-[#050912] p-3">
        <div className="mb-2 flex items-center justify-between text-[11px]">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
            <Layers className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
            Generalized Eigenvalue Spectrum (λ₁..λ{eigvals.length}) ·{' '}
            <code className="text-cyan-300">{activeLayer.layer_name}</code>
          </span>
          <span className="font-mono text-[10px] text-slate-400">
            d_H = {activeLayer.hilbert_distance.toFixed(2)}
          </span>
        </div>

        <div className="flex h-20 items-end gap-1 pt-2" role="img" aria-label="Generalized eigenvalue log-scale bar spectrum">
          {eigvals.map((val, idx) => {
            const norm =
              eigvals.length === 1
                ? 0.85
                : Math.min(1, Math.max(0.08, (Math.log10(val + 1e-12) - logMin) / logSpan));
            return (
              <div
                key={`ev-${idx}`}
                className="group relative flex flex-1 flex-col items-center justify-end"
                style={{ height: '100%' }}
              >
                <div
                  className="w-full rounded-t-sm transition-all"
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

        {/* Compact Selected-Layer Geometry Readout */}
        <div className="mt-2.5 grid grid-cols-3 gap-2 border-t border-slate-800/80 pt-2.5 font-mono text-[10px]">
          <div>
            <div className="text-slate-400">AIRM / Bures-W</div>
            <div className="text-slate-100">
              {activeLayer.airm_distance.toFixed(2)} / {activeLayer.bures_w_distance.toFixed(2)}
            </div>
          </div>
          <div>
            <div className="text-slate-400">Eff. Rank (A→B)</div>
            <div className="text-slate-100">
              {activeLayer.eff_rank_a.toFixed(1)} → {activeLayer.eff_rank_b.toFixed(1)}
            </div>
          </div>
          <div>
            <div className="text-slate-400">Cond κ (A→B)</div>
            <div className="text-slate-100">
              {activeLayer.cond_a.toExponential(1)} → {activeLayer.cond_b.toExponential(1)}
            </div>
          </div>
        </div>
      </div>

      {/* Immutable Artifact Provenance Badge */}
      <div className="rounded-xl border border-slate-800/90 bg-slate-950/75 p-3 text-[11px]">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 font-semibold text-slate-200">
            <Shield className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
            Provenance · Schema v{summary.provenance.schema_version}
          </span>
          <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200">
            git:{summary.provenance.git_sha}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-[10px] text-slate-400">
          <div>
            Engine:{' '}
            <span className="text-slate-200">
              {summary.provenance.engine} ({summary.provenance.ad_backend})
            </span>
          </div>
          <div>
            Damping ε: <span className="text-slate-200">{summary.provenance.damping_eps}</span>
          </div>
          <div>
            Seed / Probes:{' '}
            <span className="text-slate-200">
              {summary.provenance.seed} / k={summary.provenance.probe_count}
            </span>
          </div>
          <div>
            Samples: <span className="text-slate-200">N={summary.provenance.sample_count}</span>
          </div>
          <div className="col-span-2 truncate">
            Models:{' '}
            <span className="text-slate-200">
              {summary.provenance.model_a_id} vs. {summary.provenance.model_b_id}
            </span>
          </div>
        </div>
        <div className="mt-1.5 flex items-center gap-1 text-[10px] text-slate-500">
          <Info className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span>Float64 SPD eigensolver · Zero server invocations on read path</span>
        </div>
      </div>
    </aside>
  );
}
