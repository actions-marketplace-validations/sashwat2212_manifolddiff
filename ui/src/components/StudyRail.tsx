import { HardDrive, Upload } from 'lucide-react';
import {
  classifyStudyProvenance,
  type AtlasStudyEntry,
  type LoadedStudyData,
} from '../types/atlas';
import { Badge } from './ui/Badge';
import { Button } from './ui/Button';

interface StudyRailProps {
  studies: readonly AtlasStudyEntry[];
  activeStudyId: string;
  loadedStudy: LoadedStudyData | null;
  onSelectStudy: (studyId: string) => void;
  onOpenDropZone: () => void;
}

const SHORT_NAMES: Record<string, string> = {
  'qwen3b-bf16-vs-nf4': 'BF16 vs NF4 (CKA Mirage)',
  'qwen3b-base-vs-instruct': 'Base vs Instruct',
  'qwen3b-lora-rank-sweep': 'Base vs LoRA r=16',
  'vision-vit-vs-convnext': 'DINOv2 vs ConvNeXt',
  'paper-repro-rich-vs-lazy': 'Rich vs Lazy MLP',
  'paper-repro-rnn-vs-ssm': 'GRU vs Linear SSM',
};

export function StudyRail({
  studies,
  activeStudyId,
  loadedStudy,
  onSelectStudy,
  onOpenDropZone,
}: StudyRailProps) {
  const isLocalActive = loadedStudy !== null && loadedStudy.source !== 'atlas';

  return (
    <>
      {/* Mobile & Tablet Compact Study Selector Strip */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-2.5 lg:hidden">
        <div className="flex min-w-0 flex-1 items-center gap-2">
          <label
            htmlFor="mobile-study-select"
            className="shrink-0 font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]"
          >
            Study
          </label>
          <select
            id="mobile-study-select"
            value={isLocalActive ? '__local__' : activeStudyId}
            onChange={(e) => {
              if (e.target.value !== '__local__') {
                onSelectStudy(e.target.value);
              }
            }}
            className="h-7 min-w-0 flex-1 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-2 text-xs font-medium text-[var(--text-primary)] focus:border-[var(--accent)] focus:outline-none"
          >
            {isLocalActive && loadedStudy && (
              <option value="__local__">{loadedStudy.summary.title} (Local RAM)</option>
            )}
            {studies.map((s) => {
              const kind = classifyStudyProvenance(s.study_id, 'atlas', s.provenance.device);
              const tag =
                kind === 'paper-repro'
                  ? 'Paper Repro'
                  : kind === 'cuda-verified'
                    ? 'CUDA GPU'
                    : 'Local Proxy';
              return (
                <option key={s.study_id} value={s.study_id}>
                  {SHORT_NAMES[s.study_id] ?? s.title} [{tag}] · d={s.max_msa_distance.toFixed(3)}
                </option>
              );
            })}
          </select>
        </div>
      </div>

      {/* Desktop Persistent Left Study Rail (264px) */}
      <aside
        aria-label="Benchmark Studies"
        className="hidden w-[264px] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] lg:flex"
      >
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-3.5 py-2.5">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            Benchmark Studies ({studies.length})
          </span>
          <span className="font-mono text-[10px] text-[var(--text-muted)]">d_SR</span>
        </div>

        <nav aria-label="Precomputed Benchmark Studies" className="flex-1 overflow-y-auto">
          {isLocalActive && loadedStudy && (
            <div className="border-b border-[var(--border-subtle)] border-l-2 border-l-[var(--signal-ok)] bg-[var(--bg-elevated)] px-3.5 py-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="truncate text-xs font-medium text-[var(--text-primary)]">
                  {loadedStudy.summary.title}
                </span>
                <span className="font-mono text-xs font-semibold tabular-nums text-[var(--text-primary)]">
                  {loadedStudy.summary.metrics_summary.max_msa_distance.toFixed(3)}
                </span>
              </div>
              <div className="mt-1.5 flex items-center justify-between gap-2">
                <Badge tone="success">Local RAM</Badge>
                <span className="font-mono text-[10px] text-[var(--text-muted)]">
                  {loadedStudy.summary.layers.length}L · {loadedStudy.source}
                </span>
              </div>
            </div>
          )}

          <ul className="divide-y divide-[var(--border-subtle)]">
            {studies.map((study) => {
              const isActive = !isLocalActive && study.study_id === activeStudyId;
              const kind = classifyStudyProvenance(study.study_id, 'atlas', study.provenance.device);
              const shortName = SHORT_NAMES[study.study_id] ?? study.title;
              const severityPct = Math.min(100, Math.max(4, Math.round(study.max_msa_distance * 100)));

              return (
                <li key={study.study_id}>
                  <button
                    type="button"
                    onClick={() => onSelectStudy(study.study_id)}
                    aria-current={isActive ? 'page' : undefined}
                    className={`group flex w-full cursor-pointer flex-col gap-1.5 border-l-2 px-3.5 py-2.5 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-[var(--accent)] ${
                      isActive
                        ? 'border-l-[var(--accent)] bg-[var(--bg-elevated)]'
                        : 'border-l-transparent bg-transparent hover:bg-[var(--bg-hover)]'
                    }`}
                  >
                    <div className="flex items-baseline justify-between gap-2">
                      <span
                        className={`truncate text-xs font-medium ${
                          isActive
                            ? 'text-[var(--text-primary)]'
                            : 'text-[var(--text-secondary)] group-hover:text-[var(--text-primary)]'
                        }`}
                      >
                        {shortName}
                      </span>
                      <span className="shrink-0 font-mono text-xs font-semibold tabular-nums text-[var(--text-primary)]">
                        {study.max_msa_distance.toFixed(3)}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <Badge
                        tone={
                          kind === 'paper-repro'
                            ? 'accent'
                            : kind === 'cuda-verified'
                              ? 'success'
                              : 'warning'
                        }
                      >
                        {kind === 'paper-repro'
                          ? 'Paper Repro'
                          : kind === 'cuda-verified'
                            ? 'CUDA GPU'
                            : 'Local Proxy'}
                      </Badge>
                      <span className="truncate font-mono text-[10px] text-[var(--text-muted)]">
                        {study.layer_count}L · {study.provenance.engine}
                      </span>
                    </div>

                    {/* 2px architectural severity meter */}
                    <div
                      className="mt-0.5 h-[2px] w-full overflow-hidden rounded-[1px] bg-[var(--border-subtle)]"
                      aria-hidden="true"
                    >
                      <div
                        className="h-full transition-all"
                        style={{
                          width: `${severityPct}%`,
                          backgroundColor: isActive ? 'var(--accent)' : 'var(--text-muted)',
                        }}
                      />
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>

        {/* Bottom Architecture Guarantee Card & Local Report Trigger */}
        <div className="mt-auto space-y-2.5 border-t border-[var(--border-subtle)] bg-[var(--bg-subtle)] p-3">
          <div className="rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-2.5">
            <div className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              <HardDrive className="h-3 w-3 text-[var(--text-secondary)]" aria-hidden="true" />
              <span>Tier-0 Read Path</span>
            </div>
            <div className="mt-1.5 space-y-1 font-mono text-[10px] text-[var(--text-secondary)]">
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)]">Delivery</span>
                <span>Static Assets</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)]">Server / Edge</span>
                <span>0 Worker Calls</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--text-muted)]">Initial WASM</span>
                <span>0 B Loaded</span>
              </div>
            </div>
          </div>

          <Button
            variant="secondary"
            size="sm"
            onClick={onOpenDropZone}
            className="w-full justify-center"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Open Local .parquet / .json</span>
          </Button>
        </div>
      </aside>
    </>
  );
}
