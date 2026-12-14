import { useState } from 'react';
import { AlertCircle, Layers } from 'lucide-react';
import { paletteGradientCss, samplePaletteCss } from '../lib/colorScales';
import type {
  ColorPalette,
  LayerMetricsRecord,
  ThemeMode,
  UnpackedMesh,
  ViewMode,
} from '../types/atlas';

interface FallbackHeatmap2DProps {
  mesh: UnpackedMesh;
  layers: readonly LayerMetricsRecord[];
  selectedLayerIdx: number;
  viewMode: ViewMode;
  palette: ColorPalette;
  theme: ThemeMode;
  webglUnavailable: boolean;
  onSelectLayer: (layerIdx: number) => void;
}

export function FallbackHeatmap2D({
  mesh,
  layers,
  selectedLayerIdx,
  viewMode,
  palette,
  theme,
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
  const padLeft = 82;
  const padTop = 32;
  const padRight = 24;
  const padBottom = 38;

  const svgWidth = Math.max(540, padLeft + nLayers * cellW + padRight);
  const svgHeight = Math.max(300, padTop + nModes * cellH + padBottom);

  const accentHex = theme === 'dark' ? '#3b82f6' : '#2563eb';
  const cellBorderHex = theme === 'dark' ? 'rgba(9,9,11,0.75)' : 'rgba(255,255,255,0.75)';
  const labelMutedHex = theme === 'dark' ? '#a1a1aa' : '#52525b';
  const labelActiveHex = theme === 'dark' ? '#fafafa' : '#09090b';

  const getCellIntensity = (layerRow: number, modeCol: number): number => {
    const msa = mesh.msaDistance[layerRow] ?? 0;
    const ckaDist = Math.max(0, 1 - (mesh.ckaLinear[layerRow] ?? 1));
    const eigNorm =
      mesh.nModes > 0 ? (mesh.eigvalsGrid[layerRow * mesh.nModes + modeCol] ?? 0) : 1;

    if (viewMode === 'cka') {
      return Math.min(1, ckaDist * (0.85 + 0.15 * eigNorm));
    }
    return Math.min(1, msa * (0.38 + 0.62 * eigNorm));
  };

  return (
    <div className="flex h-full flex-col justify-between gap-3 bg-[var(--bg-viewport)] p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2 text-xs text-[var(--text-secondary)]">
        <div className="flex items-center gap-2">
          {webglUnavailable ? (
            <AlertCircle className="h-3.5 w-3.5 shrink-0 text-[var(--signal-warn)]" aria-hidden="true" />
          ) : (
            <Layers className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" aria-hidden="true" />
          )}
          <span>
            {webglUnavailable
              ? 'WebGL2 unavailable — accessible 2D SVG Layer × Eigen-Mode Heatmap.'
              : '2D Matrix View — Layer × Generalized Eigen-Mode Divergence.'}
          </span>
        </div>
        {hoveredCell ? (
          <span className="font-mono text-[11px] tabular-nums text-[var(--text-primary)]">
            L{hoveredCell.layerIdx} · λ{hoveredCell.modeIdx + 1} · {hoveredCell.value.toFixed(3)}
          </span>
        ) : (
          <span className="font-mono text-[11px] text-[var(--text-muted)]">
            Click column to inspect layer
          </span>
        )}
      </div>

      <div className="relative flex-1 overflow-auto rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2">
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
                  y={19}
                  textAnchor="middle"
                  fill={isSelected ? labelActiveHex : labelMutedHex}
                  fontSize="10"
                  fontFamily="monospace"
                  fontWeight={isSelected ? '700' : '400'}
                  className="cursor-pointer"
                  onClick={() => onSelectLayer(lIdx)}
                >
                  {layerRec ? `L${layerRec.layer_idx}` : `L${lIdx}`}
                </text>
              </g>
            );
          })}

          {/* Row labels (Eigen modes) */}
          {Array.from({ length: nModes }, (_, mIdx) => {
            const y = padTop + mIdx * cellH + cellH / 2 + 3.5;
            return (
              <text
                key={`row-${mIdx}`}
                x={padLeft - 10}
                y={y}
                textAnchor="end"
                fill={labelMutedHex}
                fontSize="10"
                fontFamily="monospace"
              >
                λ{mIdx + 1}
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
                  rx={2}
                  fill={fill}
                  stroke={isSelectedCol ? accentHex : cellBorderHex}
                  strokeWidth={isSelectedCol ? 1.25 : 0.75}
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
            rx={3}
            fill="none"
            stroke={accentHex}
            strokeWidth={1.75}
            pointerEvents="none"
          />

          {/* Axis footer caption */}
          <text
            x={padLeft + (nLayers * cellW) / 2}
            y={svgHeight - 10}
            textAnchor="middle"
            fill={labelMutedHex}
            fontSize="10.5"
            fontFamily="monospace"
          >
            Layer Depth · Active: {layers[selectedLayerIdx]?.layer_name ?? `L${selectedLayerIdx}`}
          </text>
        </svg>
      </div>

      {/* Color Scale Legend */}
      <div className="flex items-center justify-between gap-3 font-mono text-[10px] text-[var(--text-muted)]">
        <span>0.00 (Isometric)</span>
        <div
          className="h-2 flex-1 rounded-[2px] border border-[var(--border-subtle)]"
          style={{ background: paletteGradientCss(palette) }}
          aria-hidden="true"
        />
        <span>1.00 (High Distortion)</span>
      </div>
    </div>
  );
}
