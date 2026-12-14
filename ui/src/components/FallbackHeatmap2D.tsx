import { useState } from 'react';
import { AlertCircle, Layers } from 'lucide-react';
import { paletteGradientCss, samplePaletteCss } from '../lib/colorScales';
import type { ColorPalette, LayerMetricsRecord, UnpackedMesh, ViewMode } from '../types/atlas';

interface FallbackHeatmap2DProps {
  mesh: UnpackedMesh;
  layers: readonly LayerMetricsRecord[];
  selectedLayerIdx: number;
  viewMode: ViewMode;
  palette: ColorPalette;
  webglUnavailable: boolean;
  onSelectLayer: (layerIdx: number) => void;
}

export function FallbackHeatmap2D({
  mesh,
  layers,
  selectedLayerIdx,
  viewMode,
  palette,
  webglUnavailable,
  onSelectLayer,
}: FallbackHeatmap2DProps) {
  const [hoveredCell, setHoveredCell] = useState<{
    layerIdx: number;
    modeIdx: number;
    value: number;
  } | null>(null);

  const nLayers = Math.max(mesh.nLayers, 1);
  const nModes = Math.max(mesh.nModes, 1);

  const cellW = 54;
  const cellH = 22;
  const padLeft = 86;
  const padTop = 34;
  const padRight = 24;
  const padBottom = 42;

  const svgWidth = Math.max(540, padLeft + nLayers * cellW + padRight);
  const svgHeight = Math.max(300, padTop + nModes * cellH + padBottom);

  const getCellIntensity = (layerRow: number, modeCol: number): number => {
    const msa = mesh.msaDistance[layerRow] ?? 0;
    const ckaDist = Math.max(0, 1 - (mesh.ckaLinear[layerRow] ?? 1));
    const eigNorm =
      mesh.nModes > 0 ? (mesh.eigvalsGrid[layerRow * mesh.nModes + modeCol] ?? 0) : 1;

    if (viewMode === 'cka') {
      // Extrinsic CKA sees almost flat uniform distance across tangent eigen-modes
      return Math.min(1, ckaDist * (0.85 + 0.15 * eigNorm));
    }
    return Math.min(1, msa * (0.38 + 0.62 * eigNorm));
  };

  return (
    <div className="flex h-full flex-col justify-between gap-3 p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-700/80 bg-slate-900/90 px-3 py-2 text-xs text-slate-300">
        <div className="flex items-center gap-2">
          {webglUnavailable ? (
            <AlertCircle className="h-4 w-4 shrink-0 text-amber-300" aria-hidden="true" />
          ) : (
            <Layers className="h-4 w-4 shrink-0 text-cyan-300" aria-hidden="true" />
          )}
          <span>
            {webglUnavailable
              ? 'WebGL2 unavailable — rendering accessible 2D SVG Layer × Eigen-Mode Divergence Heatmap.'
              : '2D SVG Fallback Mode — Layer × Generalized Eigen-Mode Divergence Heatmap.'}
          </span>
        </div>
        {hoveredCell ? (
          <span className="font-mono text-[11px] text-cyan-200">
            L{hoveredCell.layerIdx} · λ{hoveredCell.modeIdx + 1} · intensity=
            {hoveredCell.value.toFixed(3)}
          </span>
        ) : (
          <span className="font-mono text-[11px] text-slate-400">
            Click any column to inspect layer
          </span>
        )}
      </div>

      <div className="relative flex-1 overflow-auto rounded-lg border border-slate-800/80 bg-[#050912] p-2">
        <svg
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
          className="h-full min-h-[300px] w-full"
          role="img"
          aria-label={`2D Layer by Eigen-Mode ${viewMode.toUpperCase()} divergence heatmap`}
        >
          {/* Column headers (Layers) */}
          {Array.from({ length: nLayers }, (_, lIdx) => {
            const x = padLeft + lIdx * cellW + cellW / 2;
            const layerRec = layers[lIdx];
            const isSelected = lIdx === selectedLayerIdx;
            return (
              <g key={`col-${lIdx}`}>
                <text
                  x={x}
                  y={20}
                  textAnchor="middle"
                  className={`cursor-pointer font-mono text-[10px] ${
                    isSelected ? 'fill-cyan-300 font-bold' : 'fill-slate-400'
                  }`}
                  onClick={() => onSelectLayer(lIdx)}
                >
                  {layerRec ? `L${layerRec.layer_idx}` : `L${lIdx}`}
                </text>
              </g>
            );
          })}

          {/* Row labels (Eigen modes) */}
          {Array.from({ length: nModes }, (_, mIdx) => {
            const y = padTop + mIdx * cellH + cellH / 2 + 4;
            return (
              <text
                key={`row-${mIdx}`}
                x={padLeft - 10}
                y={y}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[10px]"
              >
                Mode λ{mIdx + 1}
              </text>
            );
          })}

          {/* Heatmap Cells */}
          {Array.from({ length: nLayers }, (_, lIdx) =>
            Array.from({ length: nModes }, (_, mIdx) => {
              const intensity = getCellIntensity(lIdx, mIdx);
              const fill = samplePaletteCss(intensity, palette);
              const x = padLeft + lIdx * cellW;
              const y = padTop + mIdx * cellH;
              const isSelectedCol = lIdx === selectedLayerIdx;

              return (
                <rect
                  key={`cell-${lIdx}-${mIdx}`}
                  x={x + 1.5}
                  y={y + 1.5}
                  width={cellW - 3}
                  height={cellH - 3}
                  rx={3}
                  fill={fill}
                  stroke={isSelectedCol ? '#38bdf8' : 'rgba(15,23,42,0.75)'}
                  strokeWidth={isSelectedCol ? 1.5 : 0.75}
                  className="cursor-pointer transition-opacity hover:opacity-90"
                  onClick={() => onSelectLayer(lIdx)}
                  onMouseEnter={() =>
                    setHoveredCell({ layerIdx: lIdx, modeIdx: mIdx, value: intensity })
                  }
                  onMouseLeave={() => setHoveredCell(null)}
                >
                  <title>
                    {`${layers[lIdx]?.layer_name ?? `L${lIdx}`} · Mode λ${mIdx + 1} · ${
                      viewMode === 'msa' ? 'MSA Warp' : 'CKA Residual'
                    }: ${intensity.toFixed(4)}`}
                  </title>
                </rect>
              );
            }),
          )}

          {/* Selected column focus frame */}
          <rect
            x={padLeft + selectedLayerIdx * cellW}
            y={padTop - 2}
            width={cellW}
            height={nModes * cellH + 4}
            rx={4}
            fill="none"
            stroke="#22d3ee"
            strokeWidth={2}
            pointerEvents="none"
          />

          {/* Axis footer caption */}
          <text
            x={padLeft + (nLayers * cellW) / 2}
            y={svgHeight - 12}
            textAnchor="middle"
            className="fill-slate-400 text-[11px]"
          >
            Network Depth (Layer Index) · Highlighted: {layers[selectedLayerIdx]?.layer_name ?? `L${selectedLayerIdx}`}
          </text>
        </svg>
      </div>

      {/* Color Scale Legend */}
      <div className="flex items-center justify-between gap-4 text-[11px] text-slate-400">
        <span>0.00 (Isometric / Flat)</span>
        <div
          className="h-2.5 flex-1 rounded-full border border-slate-700"
          style={{ background: paletteGradientCss(palette) }}
          aria-hidden="true"
        />
        <span>1.00 (High Distortion)</span>
      </div>
    </div>
  );
}
