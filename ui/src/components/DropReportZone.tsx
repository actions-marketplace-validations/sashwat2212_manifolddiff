import { useRef, useState } from 'react';
import { FileJson, FileSpreadsheet, ShieldCheck, Upload, X } from 'lucide-react';
import { duckDbClient } from '../lib/duckdbClient';
import { buildMeshFromLayers } from '../lib/meshParser';
import {
  buildSummaryFromParquetRows,
  validateLocalFileSize,
  validateSummaryJsonText,
} from '../lib/schemaValidation';
import type { LoadedStudyData } from '../types/atlas';
import { Button } from './ui/Button';

interface DropReportZoneProps {
  isOpen: boolean;
  onClose: () => void;
  onReportLoaded: (study: LoadedStudyData) => void;
}

export function DropReportZone({ isOpen, onClose, onReportLoaded }: DropReportZoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  const processFile = async (file: File) => {
    setBusy(true);
    setError(null);
    try {
      validateLocalFileSize(file);
      const lower = file.name.toLowerCase();

      if (lower.endsWith('.json')) {
        // Zero WASM path: pure browser JSON parse + strict Schema v1.0 Zod validation
        const text = await file.text();
        const summary = validateSummaryJsonText(text);
        const mesh = buildMeshFromLayers(summary.layers);
        onReportLoaded({
          source: 'local-json',
          summary,
          mesh,
        });
        onClose();
        return;
      }

      if (lower.endsWith('.parquet')) {
        // Lazy DuckDB-WASM path: parsed 100% in browser RAM, zero bytes uploaded
        const rows = await duckDbClient.readLocalParquetFile(file);
        const summary = buildSummaryFromParquetRows(rows, file.name);
        const mesh = buildMeshFromLayers(summary.layers);
        onReportLoaded({
          source: 'local-parquet',
          summary,
          mesh,
          localParquetFile: file,
        });
        onClose();
        return;
      }

      throw new Error(
        `Unsupported file extension for "${file.name}". Drop a ManifoldDiff .json (summary.json) or .parquet (layers.parquet) file.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--backdrop)] p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="drop-zone-title"
    >
      <div className="w-full max-w-lg rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)]">
        <div className="flex items-start justify-between gap-3 border-b border-[var(--border-subtle)] px-4 py-3">
          <div>
            <h2 id="drop-zone-title" className="text-sm font-semibold text-[var(--text-primary)]">
              Open Local ManifoldDiff Report
            </h2>
            <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
              Inspect <code className="text-[var(--text-primary)]">manifolddiff diff</code> output
              locally in the 3D Atlas — works 100% offline.
            </p>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              setError(null);
              onClose();
            }}
            aria-label="Close local report inspector"
            className="h-7 w-7 px-0"
          >
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="p-4">
          {/* Privacy Guarantee Banner */}
          <div className="flex items-center gap-2 rounded-[5px] border border-[var(--signal-ok-border)] bg-[var(--signal-ok-bg)] px-3 py-2 text-xs font-medium text-[var(--signal-ok-text)]">
            <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>100% Local Browser RAM — Zero Upload · Strict Schema v1.0 Validation</span>
          </div>

          {/* Drag and Drop Surface */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const file = e.dataTransfer.files[0];
              if (file) void processFile(file);
            }}
            className={`mt-3.5 flex flex-col items-center justify-center rounded-[5px] border border-dashed px-6 py-8 text-center transition-colors ${
              dragging
                ? 'border-[var(--accent)] bg-[var(--accent-muted)]'
                : 'border-[var(--border-strong)] bg-[var(--bg-subtle)] hover:border-[var(--text-muted)]'
            }`}
          >
            <Upload className="h-6 w-6 text-[var(--text-secondary)]" aria-hidden="true" />
            <p className="mt-2.5 text-xs font-medium text-[var(--text-primary)]">
              {busy
                ? 'Validating & loading report in browser RAM…'
                : 'Drag and drop summary.json or layers.parquet'}
            </p>
            <p className="mt-1 font-mono text-[11px] text-[var(--text-muted)]">
              Max 50 MiB · JSON uses 0 B WASM · Parquet uses lazy DuckDB-WASM
            </p>

            <input
              ref={inputRef}
              type="file"
              accept=".json,.parquet"
              className="hidden"
              onChange={(e) => {
                const file = e.currentTarget.files?.[0];
                e.currentTarget.value = '';
                if (file) void processFile(file);
              }}
            />

            <Button
              variant="primary"
              size="md"
              disabled={busy}
              onClick={() => inputRef.current?.click()}
              className="mt-4"
            >
              Choose Local File
            </Button>
          </div>

          <div className="mt-3 grid grid-cols-2 gap-2 text-[11px] text-[var(--text-secondary)]">
            <div className="flex items-center gap-2 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-2.5 py-2">
              <FileJson className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
              <span>
                <strong className="font-mono text-[var(--text-primary)]">summary.json</strong>{' '}
                (Instant · 0 WASM)
              </span>
            </div>
            <div className="flex items-center gap-2 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-2.5 py-2">
              <FileSpreadsheet
                className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]"
                aria-hidden="true"
              />
              <span>
                <strong className="font-mono text-[var(--text-primary)]">layers.parquet</strong>{' '}
                (Local RAM)
              </span>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="mt-3 rounded-[5px] border border-[var(--signal-danger-border)] bg-[var(--signal-danger-bg)] px-3 py-2 text-xs text-[var(--signal-danger-text)]"
            >
              {error}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
