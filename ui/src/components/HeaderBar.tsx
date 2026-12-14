import { Compass, Send, ShieldCheck, Upload } from 'lucide-react';
import type { AtlasStudyEntry, ColorPalette } from '../types/atlas';

interface HeaderBarProps {
  studies: readonly AtlasStudyEntry[];
  activeStudyId: string;
  localStudyTitle: string | null;
  palette: ColorPalette;
  onSelectStudy: (studyId: string) => void;
  onPaletteChange: (palette: ColorPalette) => void;
  onOpenDropZone: () => void;
  onOpenSubmitModal: () => void;
}

const SHORT_LABELS: Record<string, string> = {
  'qwen3b-bf16-vs-nf4': 'BF16 vs NF4 (CKA Mirage)',
  'qwen3b-lora-rank-sweep': 'Base vs LoRA r=16',
  'vision-vit-vs-convnext': 'ViT vs ConvNeXt',
  'paper-repro-rich-vs-lazy': 'Rich vs Lazy MLP',
  'paper-repro-rnn-vs-ssm': 'GRU vs Linear SSM',
};

export function HeaderBar({
  studies,
  activeStudyId,
  localStudyTitle,
  palette,
  onSelectStudy,
  onPaletteChange,
  onOpenDropZone,
  onOpenSubmitModal,
}: HeaderBarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070b14]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1600px] flex-col gap-3 px-4 py-3 lg:px-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          {/* Brand & explicit Python/PyTorch/Triton disambiguation */}
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-cyan-500/30 bg-gradient-to-br from-cyan-500/20 to-indigo-500/20 text-cyan-300 shadow-lg shadow-cyan-950/40">
              <Compass className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-lg font-semibold tracking-tight text-slate-50">
                  ManifoldDiff
                </h1>
                <span className="rounded-full border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-0.5 font-mono text-[11px] font-medium text-cyan-200">
                  Python / PyTorch / Triton
                </span>
                <span className="hidden rounded-full border border-indigo-400/30 bg-indigo-500/10 px-2.5 py-0.5 text-[11px] font-medium text-indigo-200 sm:inline-flex">
                  NeurIPS 2026 Best Paper · MSA (arXiv:2603.28764)
                </span>
              </div>
              <p className="text-xs text-slate-400">
                3D Model Geometry Atlas — Intrinsic Riemannian pullback distortion vs. extrinsic CKA
              </p>
            </div>
          </div>

          {/* Right Action Controls */}
          <div className="flex flex-wrap items-center gap-2">
            <div
              className="inline-flex items-center rounded-lg border border-slate-700/80 bg-slate-900/90 p-0.5 text-xs"
              role="group"
              aria-label="Colorblind-safe heatmap palette"
            >
              <button
                type="button"
                onClick={() => onPaletteChange('viridis')}
                aria-pressed={palette === 'viridis'}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  palette === 'viridis'
                    ? 'bg-slate-700 text-slate-50 shadow-xs'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Viridis
              </button>
              <button
                type="button"
                onClick={() => onPaletteChange('cividis')}
                aria-pressed={palette === 'cividis'}
                className={`rounded-md px-2.5 py-1 font-medium transition ${
                  palette === 'cividis'
                    ? 'bg-slate-700 text-slate-50 shadow-xs'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Cividis
              </button>
            </div>

            <button
              type="button"
              onClick={onOpenDropZone}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-medium text-cyan-100 transition hover:bg-cyan-500/25 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              Drop Your Own Report
            </button>

            <button
              type="button"
              onClick={onOpenSubmitModal}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-slate-500 hover:bg-slate-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400"
            >
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
              Submit Manifest
            </button>
          </div>
        </div>

        {/* Flagship Study Selector Pills */}
        <nav aria-label="Precomputed Flagship Studies" className="flex flex-wrap items-center gap-1.5">
          {studies.map((study) => {
            const isActive = localStudyTitle === null && study.study_id === activeStudyId;
            const label = SHORT_LABELS[study.study_id] ?? study.title;
            return (
              <button
                key={study.study_id}
                type="button"
                onClick={() => onSelectStudy(study.study_id)}
                aria-current={isActive ? 'page' : undefined}
                className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-cyan-400 ${
                  isActive
                    ? 'border-cyan-400/70 bg-cyan-500/15 text-cyan-50 shadow-sm shadow-cyan-950/50'
                    : 'border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-600 hover:text-slate-100'
                }`}
              >
                <span>{label}</span>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                    isActive
                      ? 'bg-cyan-400/20 text-cyan-200'
                      : 'bg-slate-800 text-slate-400'
                  }`}
                >
                  d={study.max_msa_distance.toFixed(2)}
                </span>
              </button>
            );
          })}

          {localStudyTitle !== null && (
            <span className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200">
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
              {localStudyTitle} (Local RAM)
            </span>
          )}
        </nav>
      </div>
    </header>
  );
}
